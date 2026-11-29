"""Outgoing email.

EMAIL_PROVIDER picks how mail is sent:

- ``console``: prints the message to the server log. Development only, so a
  deployed server never pretends to have sent an email it did not send.
- ``resend`` / ``brevo``: the provider's HTTPS API. HTTPS also works on hosts
  that block outgoing SMTP ports.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from email.utils import parseaddr

from ..core.config import settings

logger = logging.getLogger(__name__)

RESEND_URL = "https://api.resend.com/emails"
BREVO_URL = "https://api.brevo.com/v3/smtp/email"


def email_delivery_available() -> bool:
    provider = settings.email_provider.strip().lower()
    if provider == "console":
        return settings.environment == "development"
    if provider == "resend":
        return bool(settings.resend_api_key and settings.email_from)
    if provider == "brevo":
        return bool(settings.brevo_api_key and settings.email_from)
    return False


def send_email(to: str, subject: str, text: str, html: str) -> None:
    """Send one email. Raises on any failure; callers decide how to report it."""
    provider = settings.email_provider.strip().lower()
    if not email_delivery_available():
        raise RuntimeError(f"Email provider {provider!r} is not configured")

    if provider == "console":
        logger.warning("Email (console provider, not sent) to %s: %s\n%s", to, subject, text)
        return

    if provider == "resend":
        _post_json(
            RESEND_URL,
            {"Authorization": f"Bearer {settings.resend_api_key}"},
            {"from": settings.email_from, "to": [to], "subject": subject, "text": text, "html": html},
        )
        return

    name, address = parseaddr(settings.email_from)
    _post_json(
        BREVO_URL,
        {"api-key": settings.brevo_api_key},
        {
            "sender": {"name": name or "CoachVision", "email": address},
            "to": [{"email": to}],
            "subject": subject,
            "textContent": text,
            "htmlContent": html,
        },
    )


def _post_json(url: str, headers: dict[str, str], body: dict) -> None:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "CoachVision/1.0",
            **headers,
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310 (fixed https URLs)
        response.read()
