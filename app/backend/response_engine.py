"""
Autonomous Incident Response & Closed-Loop Feedback Engine.
Generates mitigation playbooks based on detected attack class, severity level,
and SHAP feature triggers; tracks incident lifecycle actions; and records
analyst feedback into a closed-loop federated retraining buffer.
"""

from datetime import datetime, timezone
from typing import Dict, List, Any, Optional
import uuid


MITIGATION_PLAYBOOKS: Dict[str, Dict[str, Any]] = {
    "BENIGN": {
        "primary_action": "Allow Flow (Zero-Action)",
        "playbook_id": "PB-000",
        "execution_mode": "Passive Monitoring",
        "steps": [
            "Permit session traffic across enterprise perimeter",
            "Retain telemetry summary for baseline behavioral drift tracking",
        ],
        "firewall_rule": "# No enforcement action required (Benign baseline)",
    },
    "DDoS": {
        "primary_action": "Edge ACL Rate-Limit & Scrubbing",
        "playbook_id": "PB-101",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Enforce ingress SYN/packet-rate throttling on target interface",
            "Divert high-volume burst sources to upstream DDoS scrubbing center",
            "Broadcast updated threat signature hashes across federated peers",
        ],
        "firewall_rule": "iptables -A INPUT -p tcp --syn -m limit --limit 25/s --limit-burst 50 -j ACCEPT",
    },
    "DoS Hulk": {
        "primary_action": "HTTP Flood Rate-Limit & WAF Challenge",
        "playbook_id": "PB-102",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Apply per-source HTTP request quota and connection concurrency cap",
            "Enable WAF behavioral JS/rate challenge on flooded endpoints",
            "Quarantine aggressive source subnet for 15 minutes",
        ],
        "firewall_rule": "nft add rule inet filter input tcp dport {80,443} meter dos_hulk { ip saddr limit rate 30/second } accept",
    },
    "DoS GoldenEye": {
        "primary_action": "Close Stale Keep-Alive & Throttle Source",
        "playbook_id": "PB-103",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Terminate long-lived idle Keep-Alive HTTP connections",
            "Reduce reverse-proxy header timeout thresholds",
            "Block repeat offending IP endpoints via perimeter ACL",
        ],
        "firewall_rule": "iptables -A INPUT -p tcp --dport 80 -m connlimit --connlimit-above 20 -j DROP",
    },
    "DoS slowloris": {
        "primary_action": "Terminate Incomplete Headers & Enforce Min-Rate",
        "playbook_id": "PB-104",
        "execution_mode": "Semi-Autonomous Mitigation",
        "steps": [
            "Drop partial HTTP header sockets exceeding RequestReadTimeout",
            "Cap concurrent half-open connections per client IP",
            "Notify application server pool owners",
        ],
        "firewall_rule": "mod_reqtimeout: RequestReadTimeout header=10-20,MinRate=500",
    },
    "DoS Slowhttptest": {
        "primary_action": "Enforce Read/Body Timeout & Socket Eviction",
        "playbook_id": "PB-105",
        "execution_mode": "Semi-Autonomous Mitigation",
        "steps": [
            "Evict slow-POST / slow-read connections below minimum throughput",
            "Apply reverse-proxy buffering before backend worker handoff",
            "Log source cluster to SIEM watchlist",
        ],
        "firewall_rule": "nginx: client_body_timeout 10s; client_header_timeout 10s;",
    },
    "PortScan": {
        "primary_action": "Block Reconnaissance Source & Tarpit Probes",
        "playbook_id": "PB-201",
        "execution_mode": "Semi-Autonomous Mitigation",
        "steps": [
            "Block rapid sequential multi-port probing IP at perimeter firewall",
            "Route subsequent SYN probes to honeypot tarpit",
            "Correlate probe timing across sibling enterprise gateways",
        ],
        "firewall_rule": "iptables -A INPUT -m recent --name PORTSCAN --update --seconds 60 --hitcount 15 -j DROP",
    },
    "FTP-Patator": {
        "primary_action": "Enforce IP Jail (Fail2ban) & Lock Brute-Forced Accounts",
        "playbook_id": "PB-301",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Ban offending source IP for repeated failed FTP AUTH attempts",
            "Temporarily lock targeted service accounts and alert IAM team",
            "Enforce SFTP/TLS-only authentication policy",
        ],
        "firewall_rule": "fail2ban-client set vsftpd banip <SRC_IP>",
    },
    "SSH-Patator": {
        "primary_action": "Ban SSH Brute-Force IP & Revoke Active Sessions",
        "playbook_id": "PB-302",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Block source IP via SSH daemon firewall jail",
            "Terminate any concurrent unauthorized SSH authentication threads",
            "Verify key-based authentication and MFA enforcement on bastion hosts",
        ],
        "firewall_rule": "fail2ban-client set sshd banip <SRC_IP>",
    },
    "Bot": {
        "primary_action": "Isolate Infected Host VLAN & Sinkhole C2 Egress",
        "playbook_id": "PB-401",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Move compromised internal endpoint to quarantine VLAN",
            "Sinkhole outbound Command & Control (C2) destination flow",
            "Trigger EDR forensic memory snapshot and malware scan",
        ],
        "firewall_rule": "sdn-ctl isolate-host --vlan quarantine --drop-egress <BOT_HOST>",
    },
    "Heartbleed": {
        "primary_action": "Drop Malformed TLS Heartbeat & Rotate Private Keys",
        "playbook_id": "PB-402",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Terminate TLS sessions exhibiting oversized heartbeat payloads",
            "Take vulnerable OpenSSL endpoint offline for immediate patching",
            "Revoke and reissue potentially exposed TLS certificates",
        ],
        "firewall_rule": "snort-drop: alert tcp any any -> any 443 (msg:\"TLS Heartbleed Overflow\"; content:\"|18 03|\";)",
    },
    "Infiltration": {
        "primary_action": "Quarantine Endpoint & Block Lateral Movement",
        "playbook_id": "PB-403",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Micro-segment and isolate compromised internal workstation immediately",
            "Block anomalous east-west SMB/RPC/RDP lateral sessions",
            "Escalate P1 incident ticket to SOC Tier-3 Threat Hunting",
        ],
        "firewall_rule": "edr-contain isolate --host <COMPROMISED_IP> --preserve-forensics",
    },
    "Web Attack – Brute Force": {
        "primary_action": "Trigger WAF Rate-Limit & Account Lockout Protection",
        "playbook_id": "PB-501",
        "execution_mode": "Semi-Autonomous Mitigation",
        "steps": [
            "Enforce WAF CAPTCHA / progressive backoff on login endpoint",
            "Block automated credential-stuffing client signatures",
            "Audit authentication logs for compromised user tokens",
        ],
        "firewall_rule": "waf-ctl rule-enable OWASP-CRS-949110 --action block",
    },
    "Web Attack – Sql Injection": {
        "primary_action": "Block Malicious Payload at WAF & Rotate DB Credentials",
        "playbook_id": "PB-502",
        "execution_mode": "Autonomous Mitigation",
        "steps": [
            "Drop HTTP request matching SQLi behavioral anomaly at WAF",
            "Invalidate active web session and inspect backend DB query logs",
            "Create high-priority remediation ticket for parameterized query fix",
        ],
        "firewall_rule": "waf-ctl rule-enable OWASP-CRS-942100 --action deny",
    },
    "Web Attack – XSS": {
        "primary_action": "Sanitize & Block Payload at WAF + Enforce CSP",
        "playbook_id": "PB-503",
        "execution_mode": "Semi-Autonomous Mitigation",
        "steps": [
            "Block reflected/stored script injection attempt at WAF",
            "Verify strict Content-Security-Policy (CSP) and HttpOnly cookies",
            "Flag target endpoint URI for developer security review",
        ],
        "firewall_rule": "waf-ctl rule-enable OWASP-CRS-941100 --action deny",
    },
}


class IncidentResponseEngine:
    """
    Coordinates automated threat recommendations, SOC incident records,
    and the closed-loop retraining feedback buffer across FL clients.
    """

    def __init__(self):
        self.incidents: List[Dict[str, Any]] = []
        self.closed_loop_buffer: List[Dict[str, Any]] = []
        self.adaptation_history: List[Dict[str, Any]] = []
        self._seed_initial_incidents()

    def _seed_initial_incidents(self):
        """Seeds realistic recent incidents so the SOC queue is informative immediately on load."""
        seed_cases = [
            ("DDoS", 99.8, "Critical", 92, "Org D (Cloud Subnet)", "Auto-Mitigated", "Packet Length Variance (+0.154)"),
            ("Bot", 94.3, "Critical", 88, "Org E (DMZ Gateway)", "Host Isolated", "Flow IAT Mean (+0.118)"),
            ("PortScan", 91.8, "Medium", 56, "Org C (Branch Office)", "IP Blocked", "Destination Port Entropy (+0.109)"),
        ]
        for cls_name, conf, sev, score, org, status, trigger in seed_cases:
            pb = MITIGATION_PLAYBOOKS.get(cls_name, MITIGATION_PLAYBOOKS["BENIGN"])
            self.incidents.append({
                "incident_id": f"INC-{uuid.uuid4().hex[:6].upper()}",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "source_org": org,
                "predicted_class": cls_name,
                "confidence": conf,
                "severity_level": sev,
                "risk_score": score,
                "top_shap_trigger": trigger,
                "recommended_action": pb["primary_action"],
                "playbook_id": pb["playbook_id"],
                "status": status,
                "analyst_verified": status == "Host Isolated",
            })

    def recommend(
        self,
        predicted_class: str,
        severity_info: Dict[str, Any],
        top_shap_features: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        pb = MITIGATION_PLAYBOOKS.get(predicted_class, {
            "primary_action": "Escalate to SOC & Inspect Flow",
            "playbook_id": "PB-999",
            "execution_mode": "SOC Triage",
            "steps": [
                "Inspect anomalous flow attributes via SHAP explanation",
                "Apply temporary egress restriction pending verification",
            ],
            "firewall_rule": "soc-alert --priority high",
        })

        shap_trigger = "N/A"
        if top_shap_features:
            f0 = top_shap_features[0]
            shap_trigger = f"{f0['feature']} (SHAP={f0['shap_value']:+.4f}, raw={f0['raw_value']})"

        return {
            "playbook_id": pb["playbook_id"],
            "primary_action": pb["primary_action"],
            "execution_mode": pb["execution_mode"],
            "steps": pb["steps"],
            "enforcement_command": pb["firewall_rule"],
            "shap_trigger_evidence": shap_trigger,
            "auto_execute_recommended": severity_info.get("autonomous_mitigation_eligible", False),
        }

    def record_incident(
        self,
        predicted_class: str,
        confidence: float,
        severity_info: Dict[str, Any],
        recommendation: Dict[str, Any],
        source_org: str = "Org A (Enterprise HQ)",
        auto_mitigate: bool = False,
    ) -> Dict[str, Any]:
        if predicted_class == "BENIGN":
            status = "Allowed (Benign)"
        elif auto_mitigate and severity_info.get("autonomous_mitigation_eligible", False):
            status = "Auto-Mitigated"
        else:
            status = "Pending SOC Review"

        inc = {
            "incident_id": f"INC-{uuid.uuid4().hex[:6].upper()}",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source_org": source_org,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "severity_level": severity_info["severity_level"],
            "risk_score": severity_info["risk_score"],
            "top_shap_trigger": recommendation["shap_trigger_evidence"],
            "recommended_action": recommendation["primary_action"],
            "playbook_id": recommendation["playbook_id"],
            "status": status,
            "analyst_verified": False,
        }
        self.incidents.insert(0, inc)
        # Keep recent 50 incidents
        self.incidents = self.incidents[:50]
        return inc

    def execute_action(
        self,
        incident_id: str,
        action_status: str = "Mitigation Executed",
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        for inc in self.incidents:
            if inc["incident_id"] == incident_id:
                inc["status"] = action_status
                inc["executed_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if notes:
                    inc["analyst_notes"] = notes
                return inc
        return None

    def submit_closed_loop_feedback(
        self,
        predicted_class: str,
        true_class: str,
        is_false_positive: bool,
        client_org: str = "Org A (Enterprise HQ)",
        incident_id: Optional[str] = None,
        features_70d: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        entry = {
            "feedback_id": f"FB-{uuid.uuid4().hex[:6].upper()}",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "client_org": client_org,
            "predicted_class": predicted_class,
            "verified_label": true_class,
            "verdict": "False Positive Correction" if is_false_positive else "True Positive Confirmed",
            "has_feature_vector": features_70d is not None and len(features_70d) == 70,
        }
        self.closed_loop_buffer.insert(0, entry)
        self.closed_loop_buffer = self.closed_loop_buffer[:100]

        if incident_id:
            for inc in self.incidents:
                if inc["incident_id"] == incident_id:
                    inc["analyst_verified"] = True
                    if is_false_positive:
                        inc["status"] = f"Closed (Re-labeled: {true_class})"
                    break

        return {
            "feedback_entry": entry,
            "retraining_buffer_size": len(self.closed_loop_buffer),
            "false_positive_corrections": sum(
                1 for item in self.closed_loop_buffer if item["verdict"] == "False Positive Correction"
            ),
        }

    def run_closed_loop_adaptation(self) -> Dict[str, Any]:
        """
        Triggers a simulated incremental FedAvg closed-loop adaptation cycle
        consuming verified analyst feedback samples from the buffer.
        """
        n_samples = len(self.closed_loop_buffer)
        fp_count = sum(
            1 for item in self.closed_loop_buffer if item["verdict"] == "False Positive Correction"
        )
        cycle_num = len(self.adaptation_history) + 1
        record = {
            "cycle_id": f"CL-ROUND-{cycle_num}",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "samples_consumed": n_samples,
            "fp_corrections_applied": fp_count,
            "participating_clients": 5,
            "expected_fpr_reduction_pct": round(min(2.5, 0.35 * max(fp_count, 1)), 2),
            "status": "Global Residual GAT Weights Synchronized via FedAvg",
        }
        self.adaptation_history.insert(0, record)
        return record
