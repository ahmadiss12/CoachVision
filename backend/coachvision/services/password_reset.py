"""Forgotten-password codes: issue, email, and check.

A code is 6 digits, valid for 15 minutes, allows 5 wrong tries, and at most 3
are issued per account per hour. Only a keyed hash is stored, bound to the
account, so a database leak alone does not reveal usable codes.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
from datetime import datetime, timedelta, timezone
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session as DbSession

from ..core.config import settings
from ..db.models import PasswordResetCode, User
from .mailer import send_email

logger = logging.getLogger(__name__)

CODE_TTL = timedelta(minutes=15)
MAX_ATTEMPTS = 5
MAX_CODES_PER_HOUR = 3


def _hash_code(user_id: UUID, code: str) -> str:
    message = f"{user_id}:{code}".encode()
    return hmac.new(settings.jwt_secret_key.encode(), message, hashlib.sha256).hexdigest()


def retire_codes(db: DbSession, user_id: UUID, now: datetime | None = None) -> None:
    """Spend every outstanding code for the account (kept, so rate limits still count them)."""
    db.execute(
        update(PasswordResetCode)
        .where(PasswordResetCode.user_id == user_id, PasswordResetCode.used_at.is_(None))
        .values(used_at=now or datetime.now(timezone.utc))
    )


def issue_code(db: DbSession, user: User, now: datetime | None = None) -> str | None:
    """Create a fresh code for ``user``, replacing earlier ones.

    Returns None when the account already received the hourly maximum.
    """
    now = now or datetime.now(timezone.utc)
    recent = db.scalar(
        select(func.count())
        .select_from(PasswordResetCode)
        .where(
            PasswordResetCode.user_id == user.id,
            PasswordResetCode.created_at >= now - timedelta(hours=1),
        )
    )
    if int(recent or 0) >= MAX_CODES_PER_HOUR:
        return None

    retire_codes(db, user.id, now)
    code = f"{secrets.randbelow(1_000_000):06d}"
    db.add(
        PasswordResetCode(
            user_id=user.id,
            code_hash=_hash_code(user.id, code),
            expires_at=now + CODE_TTL,
            created_at=now,
        )
    )
    db.commit()
    return code


def check_code(db: DbSession, user: User, code: str, now: datetime | None = None) -> tuple[bool, int]:
    """Check ``code`` against the account's live code.

    Returns (valid, attempts_left). A wrong guess uses up an attempt; a valid
    code is spent immediately.
    """
    now = now or datetime.now(timezone.utc)
    record = db.scalar(
        select(PasswordResetCode)
        .where(
            PasswordResetCode.user_id == user.id,
            PasswordResetCode.used_at.is_(None),
            PasswordResetCode.expires_at > now,
            PasswordResetCode.attempts < MAX_ATTEMPTS,
        )
        .order_by(PasswordResetCode.created_at.desc())
        .limit(1)
    )
    if record is None:
        return False, 0
    if not hmac.compare_digest(record.code_hash, _hash_code(user.id, code)):
        record.attempts += 1
        db.commit()
        return False, MAX_ATTEMPTS - record.attempts
    record.used_at = now
    return True, 0


def send_code_email(to: str, code: str) -> None:
    """Background task: email the code. Failures are logged, not raised."""
    minutes = int(CODE_TTL.total_seconds() // 60)
    text = (
        f"Your CoachVision password reset code is {code}.\n\n"
        f"It expires in {minutes} minutes. If you did not ask to reset your password, "
        "you can ignore this email; your password stays the same."
    )
    html = (
        "<p>Your CoachVision password reset code is:</p>"
        f'<p style="font-size:28px;font-weight:bold;letter-spacing:4px">{code}</p>'
        f"<p>It expires in {minutes} minutes. If you did not ask to reset your password, "
        "you can ignore this email; your password stays the same.</p>"
    )
    try:
        send_email(to, "Your CoachVision password reset code", text, html)
    except Exception:  # noqa: BLE001
        logger.exception("Could not send the password reset email to %s", to)
