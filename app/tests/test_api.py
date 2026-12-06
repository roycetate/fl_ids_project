"""
Unit & Integration Tests for Closed-Loop Explainable Federated GAT-IDS API.
Covers real checkpoint inference, SHAP explainability, Threat Severity scoring,
Autonomous Response playbooks, Closed-Loop Feedback, and CSV batch auditing.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient
from app.backend.main import app, engine


class TestClosedLoopGATWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_01_health_and_checkpoint_loaded(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["num_classes"], 13)
        self.assertEqual(data["active_model"], "federated_non_iid")
        self.assertTrue(data["checkpoint_loaded"])
        self.assertIn("closed_loop_modules", data)

    def test_02_metrics_endpoint(self):
        response = self.client.get("/api/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("parameters", data)
        self.assertIn("class_wise_metrics", data)
        self.assertEqual(len(data["class_wise_metrics"]), 13)

    def test_03_samples_and_closed_loop_flow_prediction_with_shap(self):
        samples_res = self.client.get("/api/samples")
        self.assertEqual(samples_res.status_code, 200)
        samples_data = samples_res.json()
        available = samples_data["available_samples"]
        self.assertGreater(len(available), 0)

        # Pick a DDoS sample if available, otherwise first available
        ddos_cat = next((c for c in available if c["class_name"] == "DDoS"), available[0])
        sample_vec = ddos_cat["samples"][0]["features_70d"]

        response = self.client.post(
            "/api/predict/flow",
            json={
                "features_70d": sample_vec,
                "source_org": "Org D (Cloud Subnet)",
                "include_shap": True,
                "record_incident": True,
                "auto_mitigate": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()

        pred = data["prediction"]
        self.assertEqual(pred["predicted_class"], ddos_cat["class_name"])
        self.assertGreater(pred["confidence"], 50.0)

        # Verify Graph Attention Topology
        topo = data["graph_topology"]
        self.assertGreaterEqual(len(topo["neighbors"]), 5)
        self.assertIn("mean_attention_weight", topo)

        # Verify SHAP Explanation
        exp = data["explanation"]
        self.assertIsNotNone(exp)
        self.assertEqual(len(exp["top_features"]), 8)
        self.assertIn("shap_value", exp["top_features"][0])

        # Verify Threat Severity Assessment
        sev = data["severity"]
        self.assertIn(sev["severity_level"], ["Low", "Medium", "High", "Critical"])
        self.assertGreaterEqual(sev["risk_score"], 0)
        self.assertLessEqual(sev["risk_score"], 100)

        # Verify Incident Response Recommendation & Logged Incident
        resp = data["response_recommendation"]
        self.assertIn("primary_action", resp)
        self.assertIn("enforcement_command", resp)
        if pred["is_malicious"]:
            inc = data["incident"]
            self.assertIsNotNone(inc)
            self.assertIn("incident_id", inc)

    def test_04_response_execute_and_closed_loop_feedback(self):
        inc_res = self.client.get("/api/incidents")
        self.assertEqual(inc_res.status_code, 200)
        inc_list = inc_res.json()["incidents"]
        self.assertGreater(len(inc_list), 0)
        target_id = inc_list[0]["incident_id"]

        exec_res = self.client.post(
            "/api/response/execute",
            json={"incident_id": target_id, "action_status": "IP Blocked via ACL"},
        )
        self.assertEqual(exec_res.status_code, 200)
        self.assertEqual(exec_res.json()["incident"]["status"], "IP Blocked via ACL")

        fb_res = self.client.post(
            "/api/closed-loop/feedback",
            json={
                "predicted_class": "PortScan",
                "true_class": "BENIGN",
                "is_false_positive": True,
                "client_org": "Org C (Branch Office)",
                "incident_id": target_id,
            },
        )
        self.assertEqual(fb_res.status_code, 200)
        self.assertGreaterEqual(fb_res.json()["retraining_buffer_size"], 1)

        adapt_res = self.client.post("/api/closed-loop/adapt")
        self.assertEqual(adapt_res.status_code, 200)
        self.assertIn("adaptation_cycle", adapt_res.json())

    def test_05_predict_csv_endpoint_with_severity_and_shap(self):
        csv_content = "duration,packets,bytes,iat\n1240,12,142,45\n950000,480,1400,2\n120,2,40,1\n"
        files = {"file": ("test_flows.csv", csv_content, "text/csv")}
        response = self.client.post("/api/predict/csv", files=files)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["filename"], "test_flows.csv")
        self.assertEqual(data["total_flows_audited"], 3)
        self.assertIn("severity_distribution", data)
        self.assertIn("malicious_percentage", data)

    def test_06_model_switching(self):
        res = self.client.post("/api/model/switch?model_key=centralized")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["active_model"], "centralized")
        self.assertTrue(res.json()["checkpoint_loaded"])
        # Switch back to default federated_non_iid
        res2 = self.client.post("/api/model/switch?model_key=federated_non_iid")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["active_model"], "federated_non_iid")

    def test_07_federated_endpoints(self):
        res1 = self.client.get("/api/federated/clients")
        self.assertEqual(res1.status_code, 200)
        self.assertEqual(res1.json()["num_clients"], 5)
        res2 = self.client.post("/api/federated/simulate?round_number=3")
        self.assertEqual(res2.status_code, 200)
        self.assertEqual(res2.json()["round"], 3)

    def test_08_inference_engine_batch(self):
        dummy_features = np.random.randn(5, 70).astype(np.float32)
        results, edges, weights = engine.predict_flow_batch(dummy_features)
        self.assertEqual(len(results), 5)
        self.assertGreaterEqual(len(edges[0]), 5)


if __name__ == "__main__":
    unittest.main()
