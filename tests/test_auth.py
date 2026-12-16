"""
Authentication & Authorization tests for Stage 4 (Shared App Password Protection).
"""

import os
import unittest

from fastapi.testclient import TestClient

from backend.auth import create_access_token, validate_auth_config
from backend.main import app


class TestSharedPasswordAuth(unittest.TestCase):
    """Verify login, signed token validation, expiry, and endpoint protection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_password = os.environ.get("APP_ACCESS_PASSWORD")
        os.environ["APP_ACCESS_PASSWORD"] = "UnitTestSecurePass!2026"
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)
        if cls._prev_password is None:
            os.environ.pop("APP_ACCESS_PASSWORD", None)
        else:
            os.environ["APP_ACCESS_PASSWORD"] = cls._prev_password

    def test_health_is_public(self) -> None:
        """GET /api/health remains publicly accessible without a token."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json().get("status"), "ok")

    def test_protected_endpoints_reject_unauthenticated(self) -> None:
        """All protected /api/* and chatbot endpoints reject requests without a token."""
        for method, path, kwargs in [
            ("GET", "/api/overview", {}),
            ("GET", "/api/jobs", {}),
            ("GET", "/api/analytics/summary", {}),
            ("GET", "/api/models", {}),
            ("GET", "/api/auth/session", {}),
            ("POST", "/api/chat", {"json": {"message": "How many resumes are available?"}}),
        ]:
            resp = self.client.request(method, path, **kwargs)
            self.assertEqual(resp.status_code, 401, msg=f"Expected 401 for {method} {path}")

    def test_login_invalid_password(self) -> None:
        """Wrong password returns 401 and does not leak the expected password."""
        resp = self.client.post("/api/auth/login", json={"password": "wrong-password"})
        self.assertEqual(resp.status_code, 401)
        self.assertNotIn("UnitTestSecurePass!2026", resp.text)

    def test_login_and_valid_token_access(self) -> None:
        """Valid password issues a signed token that unlocks protected endpoints."""
        login_resp = self.client.post(
            "/api/auth/login", json={"password": "UnitTestSecurePass!2026"}
        )
        self.assertEqual(login_resp.status_code, 200)
        body = login_resp.json()
        self.assertEqual(body["token_type"], "bearer")
        token = body["access_token"]
        self.assertIn(".", token)

        headers = {"Authorization": f"Bearer {token}"}
        self.assertEqual(self.client.get("/api/auth/session", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/api/overview", headers=headers).status_code, 200)

        chat_resp = self.client.post(
            "/api/chat",
            headers=headers,
            json={"message": "How many resumes are available?"},
        )
        self.assertEqual(chat_resp.status_code, 200)
        self.assertIn("reply", chat_resp.json())

    def test_invalid_and_tampered_tokens_rejected(self) -> None:
        """Malformed or tampered bearer tokens are rejected with 401."""
        for bad_token in ["not-a-token", "abc.def", "eyJzdWIiOiJyZWNydWl0ZXIifQ.invalid"]:
            resp = self.client.get(
                "/api/overview", headers={"Authorization": f"Bearer {bad_token}"}
            )
            self.assertEqual(resp.status_code, 401)

    def test_expired_token_rejected(self) -> None:
        """Expired signed tokens are rejected with 401."""
        expired = create_access_token(ttl_seconds=-10)["access_token"]
        resp = self.client.get(
            "/api/overview", headers={"Authorization": f"Bearer {expired}"}
        )
        self.assertEqual(resp.status_code, 401)
        self.assertIn("expired", resp.json()["detail"].lower())

    def test_unconfigured_password_returns_503(self) -> None:
        """If APP_ACCESS_PASSWORD is missing, login fails safely with 503."""
        saved = os.environ.pop("APP_ACCESS_PASSWORD", None)
        try:
            resp = self.client.post("/api/auth/login", json={"password": "anything"})
            self.assertEqual(resp.status_code, 503)
        finally:
            if saved is not None:
                os.environ["APP_ACCESS_PASSWORD"] = saved

    def test_production_requires_auth_secret(self) -> None:
        """In production mode, APP_AUTH_SECRET must be explicitly configured."""
        prev_env = os.environ.get("APP_ENV")
        prev_secret = os.environ.pop("APP_AUTH_SECRET", None)
        os.environ["APP_ENV"] = "production"
        try:
            with self.assertRaises(RuntimeError):
                validate_auth_config()
            os.environ["APP_AUTH_SECRET"] = "prod-secret-value-123"
            validate_auth_config()
        finally:
            if prev_env is None:
                os.environ.pop("APP_ENV", None)
            else:
                os.environ["APP_ENV"] = prev_env
            if prev_secret is None:
                os.environ.pop("APP_AUTH_SECRET", None)
            else:
                os.environ["APP_AUTH_SECRET"] = prev_secret


if __name__ == "__main__":
    unittest.main()
