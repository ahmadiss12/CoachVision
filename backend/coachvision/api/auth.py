"""Authentication endpoints: accounts, tokens and passwords."""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .deps import get_current_user
from .schemas import (
    ChangePasswordRequest,
    ForgotPasswordRequest,
    MessageResponse,
    RefreshRequest,
    RegisterRequest,
    ResetPasswordRequest,
    TokenPair,
)
from ..core.config import settings
from ..core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from ..db.models import User
from ..db.session import get_db
from ..services.mailer import email_delivery_available
from ..services.password_reset import check_code, issue_code, retire_codes, send_code_email

router = APIRouter(prefix="/auth")

# Same answer whether or not the email has an account.
FORGOT_PASSWORD_REPLY = "If an account exists for this email, we sent it a 6-digit code."


def issue_tokens(user: User) -> TokenPair:
    """Tokens carry the password fingerprint, so a password change ends them."""
    claims = {"pwd": user.password_fingerprint}
    return TokenPair(
        access_token=create_access_token(str(user.id), {"role": user.role, **claims}),
        refresh_token=create_refresh_token(str(user.id), claims),
    )


@router.post("/register", response_model=TokenPair)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> TokenPair:
    if not payload.privacy_accepted or not payload.terms_accepted:
        raise HTTPException(status_code=422, detail="Accept the Privacy Policy and Terms to register.")
    existing = db.scalar(select(User).where(User.email == payload.email.lower().strip()))
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=payload.email.lower().strip(),
        password_hash=hash_password(payload.password),
        display_name=payload.display_name.strip(),
        role=payload.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return issue_tokens(user)


@router.post("/login", response_model=TokenPair)
async def login(request: Request, db: Session = Depends(get_db)) -> TokenPair:
    content_type = request.headers.get("content-type", "").lower()
    email = ""
    password = ""

    if "application/x-www-form-urlencoded" in content_type or "multipart/form-data" in content_type:
        form_data = await request.form()
        email = str(form_data.get("username") or form_data.get("email") or "").lower().strip()
        password = str(form_data.get("password") or "")
    else:
        payload = await request.json()
        email = str(payload.get("email") or payload.get("username") or "").lower().strip()
        password = str(payload.get("password") or "")

    if not email or not password:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Email/username and password are required",
        )

    user = db.scalar(select(User).where(User.email == email))
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Email or password is incorrect.")

    return issue_tokens(user)


@router.post("/refresh", response_model=TokenPair)
def refresh(payload: RefreshRequest, db: Session = Depends(get_db)) -> TokenPair:
    try:
        token_data = decode_token(payload.refresh_token)
        if token_data.get("token_type") != "refresh":
            raise ValueError("Invalid token type")
        user_id = token_data["sub"]
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh token") from exc

    user = db.get(User, UUID(user_id))
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found")
    if token_data.get("pwd") not in (None, user.password_fingerprint):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Session expired")

    return issue_tokens(user)


@router.post("/logout")
def logout() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/password/change", response_model=TokenPair)
def change_password(
    payload: ChangePasswordRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> TokenPair:
    """Change the password, keep this device signed in, sign out every other one."""
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Current password is incorrect")
    if verify_password(payload.new_password, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Choose a new password that is different from your current one",
        )

    now = datetime.now(timezone.utc)
    current_user.password_hash = hash_password(payload.new_password)
    current_user.updated_at = now
    retire_codes(db, current_user.id, now)
    db.commit()
    db.refresh(current_user)
    return issue_tokens(current_user)


@router.post("/password/forgot", response_model=MessageResponse, status_code=status.HTTP_202_ACCEPTED)
def forgot_password(
    payload: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> MessageResponse:
    """Email a 6-digit reset code. The reply never says whether the account exists."""
    if not email_delivery_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Password reset by email is not available yet. Contact {settings.support_email} for help.",
        )

    user = db.scalar(select(User).where(User.email == payload.email.lower().strip()))
    if user is not None:
        code = issue_code(db, user)
        if code is not None:
            # Sent after the reply, so the response time does not reveal the account.
            background_tasks.add_task(send_code_email, user.email, code)
    return MessageResponse(detail=FORGOT_PASSWORD_REPLY)


@router.post("/password/reset", response_model=MessageResponse)
def reset_password(payload: ResetPasswordRequest, db: Session = Depends(get_db)) -> MessageResponse:
    """Set a new password with an emailed code. Every existing session ends."""
    user = db.scalar(select(User).where(User.email == payload.email.lower().strip()))
    valid, attempts_left = check_code(db, user, payload.code) if user is not None else (False, 0)
    if not valid:
        detail = "This code is not right or has expired. Request a new one."
        if attempts_left > 0:
            detail = f"This code is not right. {attempts_left} {'try' if attempts_left == 1 else 'tries'} left."
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)

    user.password_hash = hash_password(payload.new_password)
    user.updated_at = datetime.now(timezone.utc)
    db.commit()
    return MessageResponse(detail="Your password has been changed. Sign in with your new password.")
