"""
Inference Engine for Federated GAT Threat Detector.
Loads real trained PyTorch GAT checkpoints, scaler, label encoder,
feature names, and CICIDS2017 background context for k-NN graph construction,
Softmax multi-class prediction, and GAT attention extraction.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import joblib
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GATConv

# Ensure root directory is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Default fallback 13 CICIDS2017 multi-class attack categories (matching LabelEncoder alphabetical order)
DEFAULT_ATTACK_CLASSES = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "Web Attack – Brute Force",
    "Web Attack – Sql Injection",
    "Web Attack – XSS",
]

CHECKPOINT_PATHS = {
    "federated_non_iid": ROOT_DIR / "results/full/federated_non_iid_ce_d03_lr001/federated_non_iid_model.pt",
    "federated_iid": ROOT_DIR / "results/full/federated_iid_ce_d03_lr001/federated_iid_model.pt",
    "centralized": ROOT_DIR / "results/full/tune_weighted_h128_d01_lr005_e15/centralized_model.pt",
}


def clean_class_label(label: str) -> str:
    """Normalizes encoding artifacts from CICIDS2017 CSV labels."""
    return label.replace("\ufffd", "–").replace("  ", " ").strip()


class CheckpointCompatibleGAT(nn.Module):
    """
    Residual GATClassifier supporting both conv2_heads=1 (saved full-run checkpoints)
    and conv2_heads=2, plus optional GAT attention weight extraction.
    """

    def __init__(
        self,
        in_channels: int = 70,
        hidden_channels: int = 128,
        num_classes: int = 13,
        num_heads: int = 4,
        conv2_heads: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout
        self.conv1 = GATConv(
            in_channels, hidden_channels, heads=num_heads, dropout=dropout, concat=True
        )
        self.bn1 = nn.BatchNorm1d(hidden_channels * num_heads)
        self.conv2 = GATConv(
            hidden_channels * num_heads,
            hidden_channels,
            heads=conv2_heads,
            concat=True,
            dropout=dropout,
        )
        self.bn2 = nn.BatchNorm1d(hidden_channels * conv2_heads)
        self.skip = nn.Linear(in_channels, hidden_channels * conv2_heads)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_channels * conv2_heads, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ):
        h_skip = self.skip(x)
        h = F.dropout(x, p=self.dropout, training=self.training)
        h, att1 = self.conv1(h, edge_index, return_attention_weights=True)
        h = self.bn1(h)
        h = F.gelu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h, att2 = self.conv2(h, edge_index, return_attention_weights=True)
        h = self.bn2(h)
        h = F.gelu(h + h_skip)
        logits = self.classifier(h)
        if return_attention:
            return logits, att1, att2
        return logits


class GATInferenceEngine:
    def __init__(
        self,
        in_channels: int = 70,
        num_classes: int = 13,
        k: int = 10,
        model_key: str = "federated_non_iid",
    ):
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.k = k
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.feature_names: List[str] = self._load_feature_names()
        self.attack_classes: List[str] = self._load_attack_classes()
        self.scaler = self._load_scaler()

        # Load real CICIDS2017 background reference nodes + per-class samples
        self.bg_features, self.bg_labels, self.sample_bank = self._load_reference_data()

        self.active_model_key: str = model_key
        self.checkpoint_loaded: bool = False
        self.model = self._load_model(model_key)

    def _load_feature_names(self) -> List[str]:
        path = ROOT_DIR / "data/processed/artifacts/feature_names.txt"
        if path.exists():
            names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(names) == self.in_channels:
                return names
        return [f"Feature_{i}" for i in range(self.in_channels)]

    def _load_attack_classes(self) -> List[str]:
        enc_path = ROOT_DIR / "data/processed/artifacts/label_encoder.pkl"
        if enc_path.exists():
            try:
                encoder = joblib.load(enc_path)
                return [clean_class_label(c) for c in encoder.classes_]
            except Exception:
                pass
        return DEFAULT_ATTACK_CLASSES

    def _load_scaler(self):
        scaler_path = ROOT_DIR / "data/processed/artifacts/scaler.pkl"
        if scaler_path.exists():
            try:
                return joblib.load(scaler_path)
            except Exception:
                pass
        return None

    def _load_reference_data(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[Dict[str, Any]]]]:
        """
        Loads a stratified reference graph context (up to 65 real CICIDS2017 flows)
        and curated real examples per attack class for live dashboard inspection.
        """
        test_path = ROOT_DIR / "data/processed/artifacts/test_set.npz"
        sample_bank: Dict[str, List[Dict[str, Any]]] = {}
        if not test_path.exists():
            rng = np.random.default_rng(42)
            bg_x = rng.normal(0.0, 0.5, size=(39, self.in_channels)).astype(np.float32)
            bg_y = np.repeat(np.arange(self.num_classes), 3)
            return bg_x, bg_y, sample_bank

        try:
            data = np.load(test_path)
            X_test = data["X"]
            y_test = data["y"]
            bg_indices = []

            for c_idx, cls_name in enumerate(self.attack_classes):
                matches = np.where(y_test == c_idx)[0]
                if len(matches) == 0:
                    continue
                selected = matches[: min(5, len(matches))].tolist()
                bg_indices.extend(selected)

                sample_bank[cls_name] = []
                for ex_i, row_idx in enumerate(selected[:2]):
                    scaled_vec = X_test[row_idx].astype(np.float32)
                    raw_summary = self.get_key_raw_metrics(scaled_vec)
                    sample_bank[cls_name].append({
                        "sample_id": f"{cls_name} #{ex_i + 1}",
                        "ground_truth": cls_name,
                        "features_70d": scaled_vec.tolist(),
                        "raw_summary": raw_summary,
                    })

            bg_x = X_test[bg_indices].astype(np.float32)
            bg_y = y_test[bg_indices].astype(np.int64)
            return bg_x, bg_y, sample_bank
        except Exception:
            rng = np.random.default_rng(42)
            bg_x = rng.normal(0.0, 0.5, size=(39, self.in_channels)).astype(np.float32)
            bg_y = np.repeat(np.arange(self.num_classes), 3)
            return bg_x, bg_y, sample_bank

    def _load_model(self, model_key: str) -> CheckpointCompatibleGAT:
        ckpt_path = CHECKPOINT_PATHS.get(model_key)
        if ckpt_path and ckpt_path.exists():
            try:
                state_dict = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                conv1_heads = int(state_dict["conv1.att_src"].shape[1])
                hidden_ch = int(state_dict["conv1.att_src"].shape[2])
                conv2_heads = int(state_dict["conv2.att_src"].shape[1])
                n_classes = int(state_dict["classifier.4.weight"].shape[0])
                model = CheckpointCompatibleGAT(
                    in_channels=self.in_channels,
                    hidden_channels=hidden_ch,
                    num_classes=n_classes,
                    num_heads=conv1_heads,
                    conv2_heads=conv2_heads,
                    dropout=0.1,
                ).to(self.device)
                model.load_state_dict(state_dict)
                model.eval()
                self.active_model_key = model_key
                self.checkpoint_loaded = True
                return model
            except Exception:
                pass

        model = CheckpointCompatibleGAT(
            in_channels=self.in_channels,
            hidden_channels=128,
            num_classes=self.num_classes,
            num_heads=4,
            conv2_heads=1,
            dropout=0.1,
        ).to(self.device)
        model.eval()
        self.active_model_key = model_key
        self.checkpoint_loaded = False
        return model

    def switch_model(self, model_key: str) -> Dict[str, Any]:
        if model_key not in CHECKPOINT_PATHS:
            raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(CHECKPOINT_PATHS.keys())}")
        self.model = self._load_model(model_key)
        return {
            "active_model": self.active_model_key,
            "checkpoint_loaded": self.checkpoint_loaded,
            "checkpoint_path": str(CHECKPOINT_PATHS[model_key]),
        }

    def inverse_scale_vector(self, scaled_vec: np.ndarray) -> np.ndarray:
        """Converts standardized 70-D vector back to raw traffic units when scaler is available."""
        if self.scaler is not None and hasattr(self.scaler, "mean_") and hasattr(self.scaler, "scale_"):
            return scaled_vec * self.scaler.scale_ + self.scaler.mean_
        return scaled_vec

    def scale_raw_vector(self, raw_vec: np.ndarray) -> np.ndarray:
        """Applies training StandardScaler to raw 70-D vector."""
        if self.scaler is not None:
            return self.scaler.transform(raw_vec.reshape(1, -1))[0].astype(np.float32)
        return raw_vec.astype(np.float32)

    def build_scaled_vector_from_sliders(
        self,
        duration: float,
        packet_count: int,
        packet_len_mean: float,
        iat_mean: float,
    ) -> np.ndarray:
        """
        Builds a realistic 70-D standardized vector anchored to the mean traffic baseline
        while modifying key flow timing/volume dimensions using the fitted StandardScaler.
        """
        if self.scaler is not None and hasattr(self.scaler, "mean_"):
            raw = self.scaler.mean_.copy().astype(np.float64)
        else:
            raw = np.zeros(self.in_channels, dtype=np.float64)

        name_to_idx = {name: i for i, name in enumerate(self.feature_names)}
        mapping = {
            "Flow Duration": duration,
            "Total Fwd Packets": packet_count,
            "Subflow Fwd Packets": packet_count,
            "Packet Length Mean": packet_len_mean,
            "Average Packet Size": packet_len_mean,
            "Avg Fwd Segment Size": packet_len_mean,
            "Fwd Packet Length Mean": packet_len_mean,
            "Flow IAT Mean": iat_mean,
            "Fwd IAT Mean": iat_mean,
        }
        for feat_name, val in mapping.items():
            if feat_name in name_to_idx:
                raw[name_to_idx[feat_name]] = val

        if "Flow Packets/s" in name_to_idx and duration > 0:
            raw[name_to_idx["Flow Packets/s"]] = (packet_count / max(duration, 1.0)) * 1e6
        if "Flow Bytes/s" in name_to_idx and duration > 0:
            raw[name_to_idx["Flow Bytes/s"]] = ((packet_count * packet_len_mean) / max(duration, 1.0)) * 1e6

        return self.scale_raw_vector(raw)

    def get_key_raw_metrics(self, scaled_vec: np.ndarray) -> Dict[str, float]:
        """Extracts human-readable traffic metrics (raw units) from a 70-D scaled flow."""
        raw = self.inverse_scale_vector(scaled_vec)
        name_to_idx = {name: i for i, name in enumerate(self.feature_names)}

        def _val(key: str, default: float = 0.0) -> float:
            idx = name_to_idx.get(key)
            return round(float(raw[idx]), 2) if idx is not None and idx < len(raw) else default

        return {
            "duration": max(0.0, _val("Flow Duration")),
            "packet_count": max(1, int(round(_val("Total Fwd Packets", 1.0)))),
            "packet_len_mean": max(0.0, _val("Packet Length Mean")),
            "iat_mean": max(0.0, _val("Flow IAT Mean")),
            "flow_bytes_s": max(0.0, _val("Flow Bytes/s")),
            "syn_flags": max(0, int(round(_val("SYN Flag Count")))),
        }

    def build_knn_edges(self, x_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Constructs k-NN similarity graph from feature matrix X (N x F).
        Returns edge_index [2, E] and edge_weight [E] where s_ij = 1 / (1 + d_ij).
        """
        N = x_tensor.shape[0]
        if N <= 1:
            edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=self.device)
            edge_weight = torch.tensor([1.0], dtype=torch.float, device=self.device)
            return edge_index, edge_weight

        dist_matrix = torch.cdist(x_tensor, x_tensor, p=2.0)
        k_neighbors = min(self.k, N - 1)
        _, topk_indices = torch.topk(dist_matrix, k=k_neighbors + 1, largest=False, dim=1)

        src_nodes: List[int] = []
        dst_nodes: List[int] = []
        edge_weights: List[float] = []

        for i in range(N):
            for neighbor_idx in topk_indices[i]:
                j = int(neighbor_idx.item())
                if i != j:
                    d_ij = float(dist_matrix[i, j].item())
                    s_ij = 1.0 / (1.0 + d_ij)
                    src_nodes.append(i)
                    dst_nodes.append(j)
                    edge_weights.append(s_ij)

        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long, device=self.device)
        edge_weight = torch.tensor(edge_weights, dtype=torch.float, device=self.device)
        return edge_index, edge_weight

    def _pad_or_trim(self, features_array: np.ndarray) -> torch.Tensor:
        x_tensor = torch.tensor(features_array, dtype=torch.float32, device=self.device)
        N, F_in = x_tensor.shape
        if F_in < self.in_channels:
            padding = torch.zeros((N, self.in_channels - F_in), device=self.device)
            x_tensor = torch.cat([x_tensor, padding], dim=1)
        elif F_in > self.in_channels:
            x_tensor = x_tensor[:, : self.in_channels]
        return x_tensor

    def predict_single_with_context(self, feat_vec: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates a single 70-D standardized flow vector inside a k-NN graph
        formed with real reference CICIDS2017 flows, returning prediction,
        top-3 classes, and real k-NN neighbor + GAT attention details.
        """
        x_query = self._pad_or_trim(feat_vec.reshape(1, -1))
        bg_tensor = torch.tensor(self.bg_features, dtype=torch.float32, device=self.device)
        all_x = torch.cat([x_query, bg_tensor], dim=0)

        edge_index, edge_weight = self.build_knn_edges(all_x)

        self.model.eval()
        with torch.no_grad():
            logits, att1, att2 = self.model(all_x, edge_index, return_attention=True)
            probs = F.softmax(logits[0], dim=-1).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_name = self.attack_classes[pred_idx] if pred_idx < len(self.attack_classes) else f"Class_{pred_idx}"
        conf = float(probs[pred_idx])

        top_3_idx = np.argsort(probs)[::-1][:3]
        top_3 = [
            {
                "class": self.attack_classes[c_i] if c_i < len(self.attack_classes) else f"Class_{c_i}",
                "probability": round(float(probs[c_i]) * 100, 2),
            }
            for c_i in top_3_idx
        ]

        att_edges, att_alphas = att2
        att_edges_np = att_edges.cpu().numpy()
        att_alphas_np = att_alphas.squeeze(-1).cpu().numpy()

        ew_map = {}
        ei_np = edge_index.cpu().numpy()
        ew_np = edge_weight.cpu().numpy()
        for e_i in range(ei_np.shape[1]):
            ew_map[(int(ei_np[0, e_i]), int(ei_np[1, e_i]))] = float(ew_np[e_i])

        neighbors = []
        malicious_neighbors = 0
        for e_i in range(att_edges_np.shape[1]):
            src = int(att_edges_np[0, e_i])
            dst = int(att_edges_np[1, e_i])
            if dst == 0 and src != 0:
                bg_idx = src - 1
                lbl_idx = int(self.bg_labels[bg_idx]) if bg_idx < len(self.bg_labels) else 0
                lbl_name = self.attack_classes[lbl_idx] if lbl_idx < len(self.attack_classes) else "Unknown"
                if lbl_name != "BENIGN":
                    malicious_neighbors += 1
                sim_w = ew_map.get((src, dst), ew_map.get((dst, src), 0.5))
                neighbors.append({
                    "node_id": src,
                    "label": lbl_name,
                    "is_malicious": lbl_name != "BENIGN",
                    "similarity": round(sim_w, 3),
                    "attention_weight": round(float(att_alphas_np[e_i]), 4),
                })

        neighbors.sort(key=lambda item: item["attention_weight"], reverse=True)
        neighbors = neighbors[: self.k]
        malicious_ratio = round(malicious_neighbors / max(len(neighbors), 1), 3)
        mean_attention = round(
            float(np.mean([n["attention_weight"] for n in neighbors])) if neighbors else 1.0,
            4,
        )

        return {
            "prediction": {
                "node_id": 0,
                "predicted_class": pred_name,
                "predicted_class_idx": pred_idx,
                "confidence": round(conf * 100, 2),
                "is_malicious": pred_name != "BENIGN",
                "top_3_predictions": top_3,
            },
            "graph_topology": {
                "num_nodes": int(all_x.shape[0]),
                "num_edges": int(edge_index.shape[1]),
                "k_neighbors": len(neighbors),
                "mean_attention_weight": mean_attention,
                "malicious_neighbor_ratio": malicious_ratio,
                "neighbors": neighbors,
            },
            "scaled_features": feat_vec.tolist(),
        }

    def predict_flow_batch(self, features_array: np.ndarray):
        """
        Predicts threat classes for numpy array of flow features (N x 70).
        If N == 1, connects to background reference nodes so GAT BatchNorm/attention run properly.
        """
        self.model.eval()
        N = features_array.shape[0]
        if N == 1:
            ctx = self.predict_single_with_context(features_array[0])
            neighbors = ctx["graph_topology"]["neighbors"]
            edge_idx = [[n["node_id"] for n in neighbors], [0] * len(neighbors)]
            edge_w = [n["similarity"] for n in neighbors]
            return [ctx["prediction"]], edge_idx, edge_w

        with torch.no_grad():
            x_tensor = self._pad_or_trim(features_array)
            edge_index, edge_weight = self.build_knn_edges(x_tensor)

            logits = self.model(x_tensor, edge_index)
            probabilities = F.softmax(logits, dim=-1).cpu().numpy()
            predicted_indices = np.argmax(probabilities, axis=-1)

            results = []
            for idx in range(N):
                pred_class_idx = int(predicted_indices[idx])
                pred_class_name = (
                    self.attack_classes[pred_class_idx]
                    if pred_class_idx < len(self.attack_classes)
                    else f"Class_{pred_class_idx}"
                )
                conf = float(probabilities[idx, pred_class_idx])

                top_3_idx = np.argsort(probabilities[idx])[::-1][:3]
                top_3 = [
                    {
                        "class": (
                            self.attack_classes[c_i]
                            if c_i < len(self.attack_classes)
                            else f"Class_{c_i}"
                        ),
                        "probability": round(float(probabilities[idx, c_i]) * 100, 2),
                    }
                    for c_i in top_3_idx
                ]

                results.append({
                    "node_id": idx,
                    "predicted_class": pred_class_name,
                    "predicted_class_idx": pred_class_idx,
                    "confidence": round(conf * 100, 2),
                    "is_malicious": pred_class_name != "BENIGN",
                    "top_3_predictions": top_3,
                })

            return results, edge_index.cpu().numpy().tolist(), edge_weight.cpu().numpy().tolist()


ATTACK_CLASSES = DEFAULT_ATTACK_CLASSES
