"""
Authentication router for Shared App Password login and session verification.
"""

from fastapi import APIRouter, Depends, HTTPException, status

from backend.auth import (
    create_access_token,
    get_configured_password,
    require_auth,
    verify_shared_password,
)
from backend.schemas import AuthLoginRequest, AuthLoginResponse, AuthSessionResponse

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/login", response_model=AuthLoginResponse)
def login(payload: AuthLoginRequest) -> AuthLoginResponse:
    """Authenticate with the shared APP_ACCESS_PASSWORD and issue a signed token."""
    if not get_configured_password():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Server access password is not configured. Set APP_ACCESS_PASSWORD.",
        )

    if not verify_shared_password(payload.password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect access password.",
        )

    token_data = create_access_token()
    return AuthLoginResponse(**token_data)


@router.get("/session", response_model=AuthSessionResponse)
def verify_session(claims: dict = Depends(require_auth)) -> AuthSessionResponse:
    """Verify the current Bearer token is valid and not expired."""
    return AuthSessionResponse(
        authenticated=True,
        expires_at=int(claims["exp"]),
    )
