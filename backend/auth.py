"""
Shared-password authentication and HMAC-SHA256 signed token utilities.

Configuration (via environment variables — never hardcoded):
- APP_ACCESS_PASSWORD: Required shared password for accessing the application.
- APP_AUTH_SECRET: Optional signing secret for tokens. If omitted, a secure
  per-process random 256-bit key is generated automatically.
- APP_TOKEN_TTL_SECONDS: Optional token lifetime in seconds (default: 28800 = 8h).
"""

import base64
import hmac
import hashlib
import json
import os
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_EPHEMERAL_SIGNING_KEY: bytes = secrets.token_bytes(32)
_BEARER_SCHEME = HTTPBearer(auto_error=False)
_DEFAULT_TTL_SECONDS = 28800  # 8 hours


def get_configured_password() -> str:
    """Return the configured shared access password from the environment."""
    return os.environ.get("APP_ACCESS_PASSWORD", "")


def is_production_env() -> bool:
    """Return True when running in production mode."""
    env = os.environ.get("APP_ENV", os.environ.get("ENVIRONMENT", "development")).strip().lower()
    return env == "production"


def validate_auth_config() -> None:
    """Fail fast in production if APP_ACCESS_PASSWORD or APP_AUTH_SECRET is missing."""
    if is_production_env():
        if not get_configured_password():
            raise RuntimeError("APP_ACCESS_PASSWORD must be set when APP_ENV=production.")
        if not os.environ.get("APP_AUTH_SECRET", "").strip():
            raise RuntimeError(
                "APP_AUTH_SECRET must be explicitly set when APP_ENV=production "
                "so tokens remain valid across restarts and workers."
            )


def get_signing_key() -> bytes:
    """Return the HMAC signing key from APP_AUTH_SECRET or the ephemeral process key."""
    env_secret = os.environ.get("APP_AUTH_SECRET", "").strip()
    if env_secret:
        return hashlib.sha256(env_secret.encode("utf-8")).digest()
    if is_production_env():
        raise RuntimeError("APP_AUTH_SECRET must be explicitly set when APP_ENV=production.")
    return _EPHEMERAL_SIGNING_KEY


def get_token_ttl_seconds() -> int:
    """Return configured token TTL in seconds (minimum 60s, default 8h)."""
    raw = os.environ.get("APP_TOKEN_TTL_SECONDS", "").strip()
    if raw.isdigit() and int(raw) >= 60:
        return int(raw)
    return _DEFAULT_TTL_SECONDS


def verify_shared_password(candidate_password: str) -> bool:
    """Constant-time verification of the user-provided password against APP_ACCESS_PASSWORD."""
    configured = get_configured_password()
    if not configured or not candidate_password:
        return False
    return hmac.compare_digest(
        candidate_password.encode("utf-8"),
        configured.encode("utf-8"),
    )


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def create_access_token(ttl_seconds: Optional[int] = None) -> Dict[str, Any]:
    """Create a signed HMAC-SHA256 bearer token and return token metadata."""
    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else get_token_ttl_seconds()
    exp = now + ttl
    payload = {
        "sub": "recruiter",
        "iat": now,
        "exp": exp,
        "jti": secrets.token_hex(12),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    token = f"{payload_b64}.{_b64url_encode(sig)}"
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": exp,
        "expires_in": ttl,
    }


def decode_and_verify_token(token: str) -> Dict[str, Any]:
    """
    Validate token signature and expiry.
    Raises HTTPException(401) on any invalid, tampered, or expired token.
    """
    if not token or "." not in token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    parts = token.split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload_b64, sig_b64 = parts
    try:
        expected_sig = hmac.new(
            get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        provided_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not hmac.compare_digest(provided_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or int(time.time()) >= int(exp):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return payload


def require_auth(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_BEARER_SCHEME),
) -> Dict[str, Any]:
    """FastAPI dependency that enforces Bearer token authentication on protected routes."""
    if not get_configured_password():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication is not configured on the server.",
        )

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please sign in.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return decode_and_verify_token(credentials.credentials)
