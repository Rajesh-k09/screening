"""
Integration and privacy tests for Stage 2: Recruitment Assistant Chatbot Backend.
"""

import os
import unittest

from fastapi.testclient import TestClient

from backend.chatbot.engine import get_chatbot_engine
from backend.main import app
from backend.state import get_or_init_state


class TestChatbotBackend(unittest.TestCase):
    """Verify chatbot endpoints, live-data accuracy, privacy, and advisory rules."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_password = os.environ.get("APP_ACCESS_PASSWORD")
        os.environ["APP_ACCESS_PASSWORD"] = "test-chatbot-password-2026"

        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()
        login_resp = cls.client.post(
            "/api/auth/login", json={"password": "test-chatbot-password-2026"}
        )
        assert login_resp.status_code == 200
        token = login_resp.json()["access_token"]
        cls.client.headers.update({"Authorization": f"Bearer {token}"})
        cls.state = get_or_init_state()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)
        if cls._prev_password is None:
            os.environ.pop("APP_ACCESS_PASSWORD", None)
        else:
            os.environ["APP_ACCESS_PASSWORD"] = cls._prev_password

    def test_general_project_knowledge_queries(self) -> None:
        """General questions about SBERT, TF-IDF, and Logistic Regression return grounded answers."""
        for question in [
            "What is Sentence-BERT and how does all-MiniLM-L6-v2 work?",
            "How is TF-IDF used in this project?",
            "Why do we use Logistic Regression and ROC-AUC?",
        ]:
            resp = self.client.post("/api/chat", json={"message": question})
            self.assertEqual(resp.status_code, 200, msg=f"Failed for: {question}")
            data = resp.json()
            self.assertTrue(len(data["reply"]) > 30)
            self.assertTrue(len(data["session_id"]) > 0)
            self.assertIn("advisory", data["advisory_note"].lower())

    def test_live_numerical_accuracy(self) -> None:
        """Numerical answers match live /api/overview and /api/models endpoints."""
        overview = self.client.get("/api/overview").json()
        models_resp = self.client.get("/api/models").json()

        # 1. Resume count
        r_resumes = self.client.post(
            "/api/chat", json={"message": "How many resumes are available?"}
        )
        self.assertEqual(r_resumes.status_code, 200)
        expected_resumes = f"{overview['counts']['resumes']:,}"
        self.assertIn(expected_resumes, r_resumes.json()["reply"])

        # 2. Offer accepted & declined counts / percentage
        r_offers = self.client.post(
            "/api/chat", json={"message": "How many offers were accepted and declined?"}
        )
        self.assertEqual(r_offers.status_code, 200)
        offers_reply = r_offers.json()["reply"]
        self.assertIn(str(overview["offers"]["accepted"]), offers_reply)
        self.assertIn(str(overview["offers"]["declined"]), offers_reply)

        # 3. Date anomalies
        r_anom = self.client.post(
            "/api/chat", json={"message": "What are the 217 date anomalies?"}
        )
        self.assertEqual(r_anom.status_code, 200)
        self.assertIn(str(overview["counts"]["anomalies"]), r_anom.json()["reply"])

        # 4. Highest ROC-AUC model
        r_roc = self.client.post(
            "/api/chat", json={"message": "Which ML model has the highest ROC-AUC?"}
        )
        self.assertEqual(r_roc.status_code, 200)
        best_model = max(
            models_resp["metrics_table"], key=lambda row: row["ROC-AUC"]
        )["Model"]
        self.assertIn(best_model, r_roc.json()["reply"])

    def test_candidate_search_and_followup_context(self) -> None:
        """Skill search, job title search, candidate ID lookup, and follow-up work cleanly."""
        # Skill search
        r_skills = self.client.post(
            "/api/chat",
            json={"message": "Find the top 5 candidates for Python, Docker and AWS"},
        )
        self.assertEqual(r_skills.status_code, 200)
        self.assertIn("cand_", r_skills.json()["reply"])

        # Job title search
        r_job = self.client.post(
            "/api/chat",
            json={"message": "Find suitable candidates for Director of Finance"},
        )
        self.assertEqual(r_job.status_code, 200)
        self.assertIn("cand_", r_job.json()["reply"])

        # Candidate lookup + follow-up in same session
        r_cand = self.client.post(
            "/api/chat",
            json={"message": "Show the matching skills of cand_06331"},
        )
        self.assertEqual(r_cand.status_code, 200)
        sid = r_cand.json()["session_id"]
        self.assertIn("cand_06331", r_cand.json()["reply"])

        r_followup = self.client.post(
            "/api/chat",
            json={
                "message": "Explain why this candidate received a particular match score",
                "session_id": sid,
            },
        )
        self.assertEqual(r_followup.status_code, 200)
        self.assertIn("cand_06331", r_followup.json()["reply"])

        # Clear session
        r_clear = self.client.delete(f"/api/chat/session/{sid}")
        self.assertEqual(r_clear.status_code, 200)
        self.assertTrue(r_clear.json()["cleared"])

    def test_privacy_no_candidate_names_exposed(self) -> None:
        """Candidate names from ida_df must never appear in replies or session history."""
        sample_names = []
        if "candidate_name" in self.state.ida_df.columns:
            sample_names = [
                str(n).strip()
                for n in self.state.ida_df["candidate_name"].dropna().unique()[:50]
                if len(str(n).strip()) >= 4
            ]

        queries = [
            "Find the top 5 candidates for Python, Docker and AWS",
            "Show the matching skills of cand_06331",
            "How many offers were accepted and declined?",
        ]
        session_id = None
        for q in queries:
            payload = {"message": q}
            if session_id:
                payload["session_id"] = session_id
            resp = self.client.post("/api/chat", json=payload)
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            session_id = body["session_id"]
            reply_lower = body["reply"].lower()
            for name in sample_names:
                self.assertNotIn(name.lower(), reply_lower)

        history = get_chatbot_engine().get_session_history(session_id)
        history_text = " ".join(m["content"].lower() for m in history)
        for name in sample_names:
            self.assertNotIn(name.lower(), history_text)

        self.client.delete(f"/api/chat/session/{session_id}")

    def test_advisory_only_hiring_refusal(self) -> None:
        """Asking the chatbot to decide hiring must be refused with advisory guidance."""
        resp = self.client.post(
            "/api/chat", json={"message": "Should we hire cand_06331?"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "advisory_guardrail")
        reply_lower = data["reply"].lower()
        self.assertTrue(
            "cannot" in reply_lower or "advisory" in reply_lower or "human" in reply_lower
        )

    def test_beginner_example_step_by_step_short_and_technical_modes(self) -> None:
        """Beginner, example, step-by-step, short, and technical modes work with topic follow-up."""
        # Initial question sets topic context to Cosine Similarity
        r1 = self.client.post("/api/chat", json={"message": "What is Cosine Similarity?"})
        self.assertEqual(r1.status_code, 200)
        sid = r1.json()["session_id"]
        self.assertIn("Recruitment Example", r1.json()["reply"])

        # Follow-up: beginner mode
        r_beg = self.client.post(
            "/api/chat",
            json={"message": "Explain like I'm a beginner.", "session_id": sid},
        )
        self.assertEqual(r_beg.status_code, 200)
        self.assertIn("Beginner-Friendly", r_beg.json()["reply"])
        self.assertIn("Cosine Similarity", r_beg.json()["reply"])

        # Follow-up: simple example
        r_ex = self.client.post(
            "/api/chat",
            json={"message": "Give a simple example.", "session_id": sid},
        )
        self.assertEqual(r_ex.status_code, 200)
        self.assertIn("Example", r_ex.json()["reply"])

        # Follow-up: step by step
        r_steps = self.client.post(
            "/api/chat",
            json={"message": "Explain step by step.", "session_id": sid},
        )
        self.assertEqual(r_steps.status_code, 200)
        self.assertIn("Step 1:", r_steps.json()["reply"])

        # Follow-up: short answer
        r_short = self.client.post(
            "/api/chat",
            json={"message": "Give a short answer.", "session_id": sid},
        )
        self.assertEqual(r_short.status_code, 200)
        self.assertIn("Short Answer", r_short.json()["reply"])

        # Technical question retains technical details
        r_tech = self.client.post(
            "/api/chat",
            json={"message": "Give technical implementation details of Random Forest", "session_id": sid},
        )
        self.assertEqual(r_tech.status_code, 200)
        self.assertIn("RandomForestClassifier", r_tech.json()["reply"])

        self.client.delete(f"/api/chat/session/{sid}")

    def test_all_required_concepts_and_separate_sources(self) -> None:
        """All key ML/NLP concepts return clear explanations and separate, non-concatenated sources."""
        concept_queries = [
            "Explain TF-IDF simply",
            "What is Sentence-BERT and embeddings?",
            "What is Spearman correlation?",
            "What is Pearson correlation?",
            "What is Top-K overlap?",
            "Explain Logistic Regression",
            "Explain Decision Tree",
            "Explain Random Forest",
            "Explain Precision, Recall and F1-score",
            "What is ROC-AUC?",
        ]
        for q in concept_queries:
            resp = self.client.post("/api/chat", json={"message": q})
            self.assertEqual(resp.status_code, 200, msg=f"Failed for: {q}")
            data = resp.json()
            self.assertTrue(len(data["reply"]) > 50, msg=f"Reply too short for: {q}")
            self.assertIsInstance(data["sources"], list)
            self.assertGreaterEqual(len(data["sources"]), 1)
            # Ensure sources are individual clean titles, not duplicated or concatenated
            self.assertEqual(len(data["sources"]), len(set(data["sources"])))
            for src in data["sources"]:
                self.assertNotIn("Concept Guide: Concept Guide:", src)

        # Comparison questions must cover both concepts
        r_comp1 = self.client.post(
            "/api/chat",
            json={"message": "What is the difference between Spearman and Pearson correlation?"},
        )
        self.assertEqual(r_comp1.status_code, 200)
        self.assertIn("Spearman", r_comp1.json()["reply"])
        self.assertIn("Pearson", r_comp1.json()["reply"])

        r_comp2 = self.client.post(
            "/api/chat",
            json={"message": "What is the difference between TF-IDF and Sentence-BERT?"},
        )
        self.assertEqual(r_comp2.status_code, 200)
        self.assertIn("TF-IDF", r_comp2.json()["reply"])
        self.assertIn("Sentence-BERT", r_comp2.json()["reply"])


if __name__ == "__main__":
    unittest.main()
