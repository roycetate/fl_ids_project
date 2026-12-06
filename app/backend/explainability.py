"""
Explainable AI (SHAP) Module for Federated GAT Intrusion Detection.
Computes Shapley feature attributions via shap.GradientExplainer over the
behavioral k-NN GAT model and returns analyst-ready explanations with raw units.
"""

from typing import Dict, List, Any
import numpy as np
import shap
import torch
import torch.nn.functional as F
from torch import nn

from app.backend.inference_engine import GATInferenceEngine


class _NodeSHAPWrapper(nn.Module):
    """
    Differentiable wrapper allowing shap.GradientExplainer to attribute
    GAT Softmax class probabilities back to the 70 input flow features.
    """

    def __init__(self, gat_model: nn.Module, bg_tensor: torch.Tensor, k: int = 10):
        super().__init__()
        self.gat = gat_model
        self.bg = bg_tensor
        self.k = k

    def forward(self, x_query: torch.Tensor) -> torch.Tensor:
        outs = []
        for idx in range(x_query.shape[0]):
            xq = x_query[idx : idx + 1]
            all_x = torch.cat([xq, self.bg], dim=0)
            with torch.no_grad():
                d_all = torch.cdist(all_x, all_x, p=2.0)
                k_nb = min(self.k + 1, all_x.shape[0])
                _, topk_all = torch.topk(d_all, k=k_nb, largest=False, dim=1)
                src, dst = [], []
                for i in range(all_x.shape[0]):
                    for j in topk_all[i]:
                        ji = int(j.item())
                        if i != ji:
                            src.append(i)
                            dst.append(ji)
                edge_index = torch.tensor([src, dst], dtype=torch.long, device=x_query.device)

            logits = self.gat(all_x, edge_index)
            outs.append(F.softmax(logits[0:1], dim=-1))
        return torch.cat(outs, dim=0)


class SHAPExplainerEngine:
    """
    Generates local Shapley feature attributions (SHAP) for predicted network flows.
    """

    def __init__(self, inference_engine: GATInferenceEngine, n_bg: int = 16, nsamples: int = 20):
        self.engine = inference_engine
        self.n_bg = n_bg
        self.nsamples = nsamples
        self._cached_model_id: int = -1
        self._explainer = None

    def _get_explainer(self):
        model_id = id(self.engine.model)
        if self._explainer is not None and self._cached_model_id == model_id:
            return self._explainer

        bg_context = torch.tensor(
            self.engine.bg_features[: min(40, len(self.engine.bg_features))],
            dtype=torch.float32,
            device=self.engine.device,
        )
        wrapper = _NodeSHAPWrapper(self.engine.model, bg_context, k=self.engine.k)
        bg_sample = bg_context[: min(self.n_bg, len(bg_context))]
        self._explainer = shap.GradientExplainer(wrapper, bg_sample)
        self._cached_model_id = model_id
        return self._explainer

    def explain_flow(
        self,
        scaled_vec: np.ndarray,
        target_class_idx: int,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """
        Computes SHAP feature attributions for target_class_idx on scaled_vec [70].
        Returns top-k positive/negative drivers along with raw and standardized feature values.
        """
        self.engine.model.eval()
        explainer = self._get_explainer()
        x_in = torch.tensor(scaled_vec.reshape(1, -1), dtype=torch.float32, device=self.engine.device)

        raw_values = self.engine.inverse_scale_vector(scaled_vec)
        method_used = "SHAP GradientExplainer"

        try:
            shap_vals = explainer.shap_values(x_in, nsamples=self.nsamples)
            sv_arr = np.asarray(shap_vals)
            if sv_arr.ndim == 3:
                # Shape: (N, F, C)
                class_shap = sv_arr[0, :, target_class_idx]
            elif isinstance(shap_vals, list):
                class_shap = np.asarray(shap_vals[target_class_idx])[0]
            else:
                class_shap = sv_arr.reshape(-1)
        except Exception:
            # Deterministic input-gradient x input fallback if SHAP sampling fails
            method_used = "Gradient x Input Attribution"
            x_grad = x_in.clone().detach().requires_grad_(True)
            bg_context = torch.tensor(
                self.engine.bg_features[: min(40, len(self.engine.bg_features))],
                dtype=torch.float32,
                device=self.engine.device,
            )
            all_x = torch.cat([x_grad, bg_context], dim=0)
            edge_index, _ = self.engine.build_knn_edges(all_x.detach())
            logits = self.engine.model(all_x, edge_index)
            prob = F.softmax(logits[0], dim=-1)[target_class_idx]
            prob.backward()
            class_shap = (x_grad.grad * x_grad).detach().cpu().numpy()[0]

        abs_vals = np.abs(class_shap)
        total_abs = float(np.sum(abs_vals)) + 1e-8
        top_indices = np.argsort(abs_vals)[::-1][:top_k]

        top_features: List[Dict[str, Any]] = []
        for idx in top_indices:
            idx_int = int(idx)
            s_val = float(class_shap[idx_int])
            f_name = (
                self.engine.feature_names[idx_int]
                if idx_int < len(self.engine.feature_names)
                else f"Feature_{idx_int}"
            )
            raw_v = float(raw_values[idx_int]) if idx_int < len(raw_values) else 0.0
            z_v = float(scaled_vec[idx_int]) if idx_int < len(scaled_vec) else 0.0
            top_features.append({
                "feature": f_name,
                "shap_value": round(s_val, 5),
                "impact_pct": round((abs(s_val) / total_abs) * 100, 1),
                "direction": "increases_risk" if s_val >= 0 else "decreases_risk",
                "raw_value": round(raw_v, 3),
                "standardized_z": round(z_v, 2),
            })

        # Concise natural-language summary for SOC analysts
        pos_names = [f["feature"] for f in top_features if f["shap_value"] > 0][:3]
        target_name = (
            self.engine.attack_classes[target_class_idx]
            if target_class_idx < len(self.engine.attack_classes)
            else f"Class_{target_class_idx}"
        )
        if pos_names:
            summary = (
                f"Prediction '{target_name}' is primarily driven by "
                + ", ".join(pos_names)
                + f" ({top_features[0]['impact_pct']}% attribution on top feature)."
            )
        else:
            summary = f"Prediction '{target_name}' exhibits distributed behavioral feature attribution."

        return {
            "method": method_used,
            "target_class": target_name,
            "top_features": top_features,
            "summary": summary,
            "attribution_concentration": round(
                float(np.sum(abs_vals[top_indices[:3]]) / total_abs) * 100, 1
            ),
        }
