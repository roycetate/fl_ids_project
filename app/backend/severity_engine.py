"""
Threat Severity Assessment Engine for Federated GAT Intrusion Detection.
Scores detected flows into Low / Medium / High / Critical risk levels using:
  1. Attack Category Base Impact
  2. Model Softmax Confidence
  3. Behavioral Anomaly Intensity (z-score / SHAP concentration)
  4. k-NN Graph Malicious Neighborhood Density
"""

from typing import Dict, Any, Optional
import numpy as np


# Base impact (0-65 points) by CICIDS2017 threat severity
ATTACK_BASE_IMPACT: Dict[str, Dict[str, Any]] = {
    "BENIGN": {"base": 0, "category": "Normal Traffic", "cwe": "None"},
    "PortScan": {"base": 34, "category": "Reconnaissance", "cwe": "CWE-200"},
    "FTP-Patator": {"base": 42, "category": "Credential Brute Force", "cwe": "CWE-307"},
    "SSH-Patator": {"base": 44, "category": "Credential Brute Force", "cwe": "CWE-307"},
    "DoS slowloris": {"base": 48, "category": "Application-Layer DoS", "cwe": "CWE-400"},
    "DoS Slowhttptest": {"base": 48, "category": "Application-Layer DoS", "cwe": "CWE-400"},
    "DoS GoldenEye": {"base": 52, "category": "Volumetric HTTP DoS", "cwe": "CWE-400"},
    "DoS Hulk": {"base": 54, "category": "High-Rate HTTP Flood", "cwe": "CWE-400"},
    "DDoS": {"base": 58, "category": "Distributed Denial of Service", "cwe": "CWE-400"},
    "Web Attack – Brute Force": {"base": 46, "category": "Web Auth Attack", "cwe": "CWE-307"},
    "Web Attack – XSS": {"base": 53, "category": "Client-Side Code Injection", "cwe": "CWE-79"},
    "Web Attack – Sql Injection": {"base": 62, "category": "Database Exploitation", "cwe": "CWE-89"},
    "Bot": {"base": 60, "category": "Command & Control / Malware", "cwe": "CWE-506"},
    "Heartbleed": {"base": 64, "category": "Memory Disclosure Exploit", "cwe": "CWE-126"},
    "Infiltration": {"base": 65, "category": "Lateral Movement / Intrusion", "cwe": "CWE-284"},
}


class ThreatSeverityEngine:
    """
    Evaluates threat severity level and computes a 0-100 risk score for each prediction.
    """

    def assess(
        self,
        predicted_class: str,
        confidence_pct: float,
        malicious_neighbor_ratio: float = 0.0,
        scaled_features: Optional[np.ndarray] = None,
        shap_concentration: Optional[float] = None,
    ) -> Dict[str, Any]:
        clean_name = predicted_class.strip()
        meta = ATTACK_BASE_IMPACT.get(
            clean_name,
            {"base": 50 if clean_name != "BENIGN" else 0, "category": "Network Anomaly", "cwe": "CWE-693"},
        )

        # Compute behavioral z-score anomaly factor (capped at 15 pts)
        if scaled_features is not None and len(scaled_features) > 0:
            max_abs_z = float(np.percentile(np.abs(scaled_features), 95))
            behavior_pts = min(15.0, max_abs_z * 3.0)
        else:
            behavior_pts = 5.0

        conf_norm = max(0.0, min(1.0, confidence_pct / 100.0))

        if clean_name == "BENIGN":
            # High-confidence BENIGN stays Low; low-confidence benign with malicious neighbors gets elevated slightly
            uncertainty_pts = (1.0 - conf_norm) * 20.0
            graph_pts = malicious_neighbor_ratio * 15.0
            risk_score = int(round(min(30.0, uncertainty_pts + graph_pts)))
            severity_level = "Low"
            sla = "Routine Monitoring"
            auto_eligible = False
        else:
            base_pts = float(meta["base"])  # 34-65
            conf_pts = conf_norm * 15.0     # up to 15
            graph_pts = malicious_neighbor_ratio * 10.0  # up to 10
            total = base_pts + conf_pts + behavior_pts + graph_pts
            risk_score = int(max(25, min(100, round(total))))

            if risk_score >= 82:
                severity_level = "Critical"
                sla = "< 1 min (Autonomous Block)"
                auto_eligible = conf_norm >= 0.75
            elif risk_score >= 65:
                severity_level = "High"
                sla = "< 5 min (Priority Containment)"
                auto_eligible = conf_norm >= 0.85
            elif risk_score >= 40:
                severity_level = "Medium"
                sla = "< 30 min (Analyst Triage)"
                auto_eligible = False
            else:
                severity_level = "Low"
                sla = "Log & Observe"
                auto_eligible = False

        return {
            "severity_level": severity_level,
            "risk_score": risk_score,
            "threat_category": meta["category"],
            "cwe_reference": meta["cwe"],
            "sla_target": sla,
            "autonomous_mitigation_eligible": auto_eligible,
            "factors": {
                "base_attack_impact": meta["base"],
                "confidence_contribution": round(conf_norm * 15.0, 1) if clean_name != "BENIGN" else 0.0,
                "behavioral_anomaly_score": round(behavior_pts, 1),
                "knn_malicious_neighbor_density": round(malicious_neighbor_ratio * 100, 1),
                "shap_concentration_pct": shap_concentration if shap_concentration is not None else 0.0,
            },
        }
