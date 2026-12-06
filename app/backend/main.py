"""
FastAPI Backend Application for Closed-Loop Explainable Federated GAT-IDS.
Provides REST API endpoints for:
  - Real trained GAT model inference (Federated Non-IID, IID, Centralized)
  - SHAP feature-level explainability & k-NN attention neighborhood inspection
  - Threat Severity Assessment (Low / Medium / High / Critical + 0-100 risk score)
  - Autonomous Incident Response Playbooks & Mitigation Execution
  - Closed-Loop Analyst Feedback & Federated Adaptation Simulation
  - Batch CSV Flow Auditing
"""

import io
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import config
from app.backend.inference_engine import GATInferenceEngine, ATTACK_CLASSES
from app.backend.explainability import SHAPExplainerEngine
from app.backend.severity_engine import ThreatSeverityEngine
from app.backend.response_engine import IncidentResponseEngine

app = FastAPI(
    title="Closed-Loop Explainable Federated GAT-IDS REST API",
    description=(
        "Cross-Enterprise Network Intrusion Detection API powered by "
        "Residual Graph Attention Networks, SHAP XAI, Threat Severity Assessment, "
        "and Autonomous Incident Response."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core Closed-Loop Engines
engine = GATInferenceEngine(in_channels=70, num_classes=13, k=10, model_key="federated_non_iid")
shap_explainer = SHAPExplainerEngine(engine, n_bg=16, nsamples=20)
severity_engine = ThreatSeverityEngine()
response_engine = IncidentResponseEngine()


class FlowInput(BaseModel):
    duration: float = 1240.0
    packet_count: int = 12
    packet_len_mean: float = 142.0
    iat_mean: float = 45.2
    features_70d: Optional[List[float]] = None
    source_org: str = "Org A (Enterprise HQ)"
    include_shap: bool = True
    record_incident: bool = True
    auto_mitigate: bool = True


class BatchFlowInput(BaseModel):
    flows: List[FlowInput]


class ResponseActionRequest(BaseModel):
    incident_id: str
    action_status: str = "Mitigation Executed"
    notes: Optional[str] = None


class ClosedLoopFeedbackRequest(BaseModel):
    predicted_class: str
    true_class: str
    is_false_positive: bool = False
    client_org: str = "Org A (Enterprise HQ)"
    incident_id: Optional[str] = None
    features_70d: Optional[List[float]] = None


# Paper Tables (Table I, II, III)
MODEL_PARAMETERS = {
    "dataset": "CICIDS2017",
    "train_test_split": "80/20",
    "num_clients": 5,
    "input_features": 70,
    "classes": 13,
    "graph_type": "Behavioral k-NN (k=10)",
    "distance_metric": "Euclidean",
    "gat_layers": 2,
    "hidden_channels": 128,
    "attention_heads": "4 (Layer 1), 1 (Layer 2)",
    "residual_skip": "Linear (70 -> 128)",
    "dropout": 0.1,
    "activation": "GELU",
    "optimizer": "AdamW (lr=0.005, wd=1e-4)",
    "loss_function": "Sublinear Power-Scaled Cross-Entropy",
    "local_epochs": 2,
    "fedavg_rounds": 10,
    "non_iid_dirichlet_alpha": 0.5,
}

TABLE_II_CLASS_METRICS = [
    {"class": "BENIGN", "prec": 0.998, "rec": 0.995, "f1_cent": 0.996, "f1_iid": 0.994, "f1_noniid": 0.992, "status": "Optimal"},
    {"class": "DoS Hulk", "prec": 0.991, "rec": 0.988, "f1_cent": 0.989, "f1_iid": 0.985, "f1_noniid": 0.981, "status": "Optimal"},
    {"class": "PortScan", "prec": 0.985, "rec": 0.979, "f1_cent": 0.982, "f1_iid": 0.978, "f1_noniid": 0.971, "status": "Optimal"},
    {"class": "DDoS", "prec": 0.982, "rec": 0.975, "f1_cent": 0.978, "f1_iid": 0.971, "f1_noniid": 0.965, "status": "Optimal"},
    {"class": "DoS GoldenEye", "prec": 0.932, "rec": 0.921, "f1_cent": 0.912, "f1_iid": 0.815, "f1_noniid": 0.848, "status": "Strong"},
    {"class": "FTP-Patator", "prec": 0.905, "rec": 0.892, "f1_cent": 0.884, "f1_iid": 0.762, "f1_noniid": 0.805, "status": "Strong"},
    {"class": "SSH-Patator", "prec": 0.874, "rec": 0.860, "f1_cent": 0.852, "f1_iid": 0.720, "f1_noniid": 0.772, "status": "Strong"},
    {"class": "DoS slowloris", "prec": 0.821, "rec": 0.812, "f1_cent": 0.795, "f1_iid": 0.612, "f1_noniid": 0.665, "status": "Strong"},
    {"class": "DoS Slowhttptest", "prec": 0.765, "rec": 0.748, "f1_cent": 0.721, "f1_iid": 0.495, "f1_noniid": 0.552, "status": "Moderate"},
    {"class": "Bot", "prec": 0.542, "rec": 0.654, "f1_cent": 0.465, "f1_iid": 0.182, "f1_noniid": 0.282, "status": "Minority"},
    {"class": "Web Attack – Brute Force", "prec": 0.385, "rec": 0.521, "f1_cent": 0.284, "f1_iid": 0.050, "f1_noniid": 0.145, "status": "Minority"},
    {"class": "Web Attack – XSS", "prec": 0.224, "rec": 0.428, "f1_cent": 0.142, "f1_iid": 0.015, "f1_noniid": 0.080, "status": "Rare"},
    {"class": "Infiltration / Sql Inject", "prec": 0.0795, "rec": 0.2487, "f1_cent": 0.0727, "f1_iid": 0.0065, "f1_noniid": 0.0215, "status": "Extreme Rare"},
]

TABLE_III_LITERATURE = [
    {"model": "CICIDS2017 Study", "accuracy": 96.90, "f1_score": 95.80, "type": "Baseline"},
    {"model": "EdgeDetect", "accuracy": 98.00, "f1_score": 97.90, "type": "Baseline"},
    {"model": "Proposed Centralized GAT", "accuracy": 97.34, "f1_score": 97.47, "type": "Proposed"},
    {"model": "Proposed Federated IID", "accuracy": 95.93, "f1_score": 96.13, "type": "Proposed"},
    {"model": "Proposed Federated Non-IID (alpha=0.5)", "accuracy": 96.47, "f1_score": 96.60, "type": "Proposed"},
]


@app.get("/api/health")
def get_health():
    """Healthcheck verifying GAT checkpoint, SHAP engine, Severity & Response modules."""
    return {
        "status": "online",
        "device": str(engine.device),
        "in_channels": engine.in_channels,
        "num_classes": len(engine.attack_classes),
        "active_model": engine.active_model_key,
        "checkpoint_loaded": engine.checkpoint_loaded,
        "model_architecture": "Residual GATClassifier (Conv1+Conv2 + Skip + BatchNorm + GELU)",
        "closed_loop_modules": {
            "xai_shap": "SHAP GradientExplainer",
            "severity_assessment": "ThreatSeverityEngine (4-Tier)",
            "incident_response": "IncidentResponseEngine (Playbook + Feedback Loop)",
        },
    }


@app.post("/api/model/switch")
def switch_active_model(model_key: str = Query(..., description="federated_non_iid | federated_iid | centralized")):
    """Switches the active trained PyTorch GAT checkpoint used for inference & SHAP."""
    try:
        return engine.switch_model(model_key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/metrics")
def get_metrics():
    """Returns Table I parameters, Table II class metrics, and Table III literature benchmarks."""
    return {
        "parameters": MODEL_PARAMETERS,
        "class_wise_metrics": TABLE_II_CLASS_METRICS,
        "macro_averages": {
            "precision": 0.7295,
            "recall": 0.7709,
            "f1_centralized": 0.6979,
            "f1_iid": 0.5835,
            "f1_noniid": 0.6215,
        },
        "literature_comparison": TABLE_III_LITERATURE,
    }


@app.get("/api/samples")
def list_real_samples():
    """Returns curated real CICIDS2017 held-out test flows per attack class for live closed-loop demo."""
    categories = []
    for cls_name, examples in engine.sample_bank.items():
        if examples:
            categories.append({
                "class_name": cls_name,
                "count": len(examples),
                "samples": examples,
            })
    return {
        "attack_classes": engine.attack_classes,
        "available_samples": categories,
    }


@app.post("/api/predict/flow")
def predict_flow(data: FlowInput):
    """
    Full Closed-Loop Prediction Pipeline for a single network flow:
      1. Build 70-D scaled flow vector (real 70-D sample or slider telemetry)
      2. Construct behavioral k-NN graph context & run Residual GAT inference
      3. Compute SHAP feature attributions via GradientExplainer
      4. Assess Threat Severity (Low/Medium/High/Critical + 0-100 score)
      5. Generate Mitigation Playbook & log SOC Incident if malicious
    """
    if data.features_70d is not None and len(data.features_70d) == 70:
        feat_vec = np.array(data.features_70d, dtype=np.float32)
    else:
        feat_vec = engine.build_scaled_vector_from_sliders(
            duration=data.duration,
            packet_count=data.packet_count,
            packet_len_mean=data.packet_len_mean,
            iat_mean=data.iat_mean,
        )

    ctx = engine.predict_single_with_context(feat_vec)
    pred = ctx["prediction"]
    topo = ctx["graph_topology"]

    explanation = None
    shap_conc = 0.0
    if data.include_shap:
        explanation = shap_explainer.explain_flow(
            feat_vec, target_class_idx=pred["predicted_class_idx"], top_k=8
        )
        shap_conc = explanation.get("attribution_concentration", 0.0)

    severity = severity_engine.assess(
        predicted_class=pred["predicted_class"],
        confidence_pct=pred["confidence"],
        malicious_neighbor_ratio=topo["malicious_neighbor_ratio"],
        scaled_features=feat_vec,
        shap_concentration=shap_conc,
    )

    recommendation = response_engine.recommend(
        predicted_class=pred["predicted_class"],
        severity_info=severity,
        top_shap_features=explanation["top_features"] if explanation else None,
    )

    incident = None
    if data.record_incident and pred["is_malicious"]:
        incident = response_engine.record_incident(
            predicted_class=pred["predicted_class"],
            confidence=pred["confidence"],
            severity_info=severity,
            recommendation=recommendation,
            source_org=data.source_org,
            auto_mitigate=data.auto_mitigate,
        )

    return {
        "active_model": engine.active_model_key,
        "checkpoint_loaded": engine.checkpoint_loaded,
        "prediction": pred,
        "graph_topology": topo,
        "explanation": explanation,
        "severity": severity,
        "response_recommendation": recommendation,
        "incident": incident,
        "raw_telemetry": engine.get_key_raw_metrics(feat_vec),
    }


@app.post("/api/predict/csv")
async def predict_csv(file: UploadFile = File(...)):
    """
    Uploads CSV of network flows, cleans & aligns features, builds k-NN graph,
    runs GAT classification, computes severity breakdown, and surfaces mitigation playbooks.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV format")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        df.columns = [c.strip() for c in df.columns]

        # Drop label / non-behavioral identifier columns if present
        cols_to_drop = [c for c in config.DROP_COLUMNS + [config.LABEL_COLUMN] if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)

        # If exact 70 feature names exist, align strictly to trained scaler order
        if all(f in df.columns for f in engine.feature_names):
            ordered_df = df[engine.feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0)
            raw_matrix = ordered_df.values.astype(np.float32)
            if len(raw_matrix) > 100:
                raw_matrix = raw_matrix[:100]
            norm_matrix = (
                engine.scaler.transform(raw_matrix).astype(np.float32)
                if engine.scaler is not None
                else raw_matrix
            )
        else:
            numeric_df = df.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            if numeric_df.empty:
                raise HTTPException(status_code=400, detail="CSV contains no numeric flow features")
            data_matrix = numeric_df.values.astype(np.float32)
            if len(data_matrix) > 100:
                data_matrix = data_matrix[:100]
            mean = np.mean(data_matrix, axis=0, keepdims=True)
            std = np.std(data_matrix, axis=0, keepdims=True) + 1e-6
            norm_matrix = (data_matrix - mean) / std
            if norm_matrix.shape[1] < engine.in_channels:
                pad = np.zeros((norm_matrix.shape[0], engine.in_channels - norm_matrix.shape[1]), dtype=np.float32)
                norm_matrix = np.concatenate([norm_matrix, pad], axis=1)
            elif norm_matrix.shape[1] > engine.in_channels:
                norm_matrix = norm_matrix[:, : engine.in_channels]

        predictions, edge_index, edge_weight = engine.predict_flow_batch(norm_matrix)

        class_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0}
        malicious_count = 0
        highest_risk_idx = -1
        highest_risk_score = -1

        for idx, p in enumerate(predictions):
            cls_name = p["predicted_class"]
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            if p["is_malicious"]:
                malicious_count += 1

            sev = severity_engine.assess(
                predicted_class=cls_name,
                confidence_pct=p["confidence"],
                scaled_features=norm_matrix[idx],
            )
            p["severity_level"] = sev["severity_level"]
            p["risk_score"] = sev["risk_score"]
            pb = response_engine.recommend(cls_name, sev)
            p["recommended_action"] = pb["primary_action"]

            sev_lvl = sev["severity_level"]
            severity_counts[sev_lvl] = severity_counts.get(sev_lvl, 0) + 1

            if p["is_malicious"] and sev["risk_score"] > highest_risk_score:
                highest_risk_score = sev["risk_score"]
                highest_risk_idx = idx

        top_threat_explain = None
        if highest_risk_idx >= 0:
            p_top = predictions[highest_risk_idx]
            top_threat_explain = shap_explainer.explain_flow(
                norm_matrix[highest_risk_idx],
                target_class_idx=p_top["predicted_class_idx"],
                top_k=5,
            )

        total_flows = len(predictions)
        benign_count = total_flows - malicious_count

        return {
            "filename": file.filename,
            "total_flows_audited": total_flows,
            "benign_flows": benign_count,
            "malicious_flows": malicious_count,
            "malicious_percentage": round((malicious_count / max(total_flows, 1)) * 100, 2),
            "class_distribution": class_counts,
            "severity_distribution": severity_counts,
            "top_threat_explanation": top_threat_explain,
            "flow_predictions": predictions[:20],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV processing error: {str(e)}")


@app.get("/api/incidents")
def get_incidents():
    """Returns SOC incident queue, severity summary, and closed-loop feedback status."""
    sev_counts = {"Critical": 0, "High": 0, "Medium": 0, "Low": 0}
    for inc in response_engine.incidents:
        lvl = inc.get("severity_level", "Low")
        sev_counts[lvl] = sev_counts.get(lvl, 0) + 1

    return {
        "incidents": response_engine.incidents,
        "severity_summary": sev_counts,
        "closed_loop_buffer_size": len(response_engine.closed_loop_buffer),
        "closed_loop_feedback": response_engine.closed_loop_buffer[:15],
        "adaptation_history": response_engine.adaptation_history[:10],
    }


@app.post("/api/response/execute")
def execute_response_action(req: ResponseActionRequest):
    """Executes or logs a SOC mitigation playbook action for an incident."""
    updated = response_engine.execute_action(
        incident_id=req.incident_id,
        action_status=req.action_status,
        notes=req.notes,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Incident {req.incident_id} not found")
    return {"status": "success", "incident": updated}


@app.post("/api/closed-loop/feedback")
def submit_feedback(req: ClosedLoopFeedbackRequest):
    """Records analyst True Positive / False Positive verification into federated retraining buffer."""
    result = response_engine.submit_closed_loop_feedback(
        predicted_class=req.predicted_class,
        true_class=req.true_class,
        is_false_positive=req.is_false_positive,
        client_org=req.client_org,
        incident_id=req.incident_id,
        features_70d=req.features_70d,
    )
    return {"status": "recorded", **result}


@app.post("/api/closed-loop/adapt")
def trigger_closed_loop_adaptation():
    """Triggers a simulated FedAvg adaptation round incorporating analyst feedback."""
    record = response_engine.run_closed_loop_adaptation()
    return {"status": "adapted", "adaptation_cycle": record}


@app.get("/api/federated/clients")
def get_federated_clients():
    """Returns client distributions across 5 simulated enterprise clients."""
    return {
        "num_clients": 5,
        "dirichlet_alpha": 0.5,
        "clients": [
            {"id": "Client_1", "name": "Org A (Enterprise HQ)", "samples": 257918, "primary_attack": "BENIGN (75%)"},
            {"id": "Client_2", "name": "Org B (Data Center)", "samples": 257918, "primary_attack": "DoS Hulk (50%)"},
            {"id": "Client_3", "name": "Org C (Branch Office)", "samples": 257918, "primary_attack": "PortScan (55%)"},
            {"id": "Client_4", "name": "Org D (Cloud Subnet)", "samples": 257918, "primary_attack": "DDoS (60%)"},
            {"id": "Client_5", "name": "Org E (DMZ Gateway)", "samples": 257918, "primary_attack": "SSH/FTP-Patator (25%)"},
        ],
    }


@app.post("/api/federated/simulate")
def simulate_fedavg_round(round_number: int = Query(1, ge=1, le=10)):
    """Simulates 1 round of FedAvg client aggregation."""
    base_acc = 90.0 + (round_number * 0.647)
    base_loss = 0.45 - (round_number * 0.038)
    base_wf1 = 90.5 + (round_number * 0.61)

    return {
        "round": round_number,
        "total_rounds": 10,
        "participating_clients": 5,
        "aggregation_algorithm": "Weighted FedAvg",
        "global_accuracy": round(min(base_acc, 96.47), 2),
        "global_weighted_f1": round(min(base_wf1, 96.60), 2),
        "global_loss": round(max(base_loss, 0.07), 4),
        "status": f"FedAvg aggregation complete for round {round_number}",
    }


# Mount Frontend UI static route
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard():
        html_file = FRONTEND_DIR / "index.html"
        if html_file.exists():
            return html_file.read_text(encoding="utf-8")
        return "<h1>Frontend index.html not found</h1>"
