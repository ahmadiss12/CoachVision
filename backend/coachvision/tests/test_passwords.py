"""Changing a password, and resetting a forgotten one with an emailed code.

Uses in-memory SQLite with foreign keys enforced, and captures outgoing email
instead of sending it.
"""

import json
import re
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select, update
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.core.config import settings
from coachvision.core.security import create_access_token, create_refresh_token
from coachvision.db.base import Base
from coachvision.db.models import PasswordResetCode, User
from coachvision.db.session import get_db
from coachvision.main import app
from coachvision.services import mailer, password_reset

engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@event.listens_for(engine, "connect")
def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


client = TestClient(app)
PASSWORD = "secret123"


class _Case(unittest.TestCase):
    _previous_override = None

    @classmethod
    def setUpClass(cls) -> None:
        # Scoped to the class: other test modules install their own override.
        cls._previous_override = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = _override_get_db
        Base.metadata.create_all(bind=engine)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_override is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = cls._previous_override

    def setUp(self) -> None:
        self.sent = []  # (to, subject, text, html) of every email the server sends
        for patcher in (
            patch.object(settings, "environment", "development"),
            patch.object(settings, "email_provider", "console"),
            patch.object(password_reset, "send_email", lambda *args: self.sent.append(args)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    # helpers -----------------------------------------------------------
    def register(self, password=PASSWORD):
        email = f"user-{uuid4().hex[:8]}@example.com"
        resp = client.post(
            "/v1/auth/register",
            json={
                "age": 18, "privacy_accepted": True, "terms_accepted": True,
                "email": email, "password": password, "display_name": "u"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return email, resp.json()

    @staticmethod
    def auth(tokens):
        return {"Authorization": f"Bearer {tokens['access_token']}"}

    @staticmethod
    def login(email, password):
        return client.post("/v1/auth/login", json={"email": email, "password": password})

    def forgot(self, email):
        return client.post("/v1/auth/password/forgot", json={"email": email})

    def last_code(self):
        self.assertTrue(self.sent, "no email was sent")
        return re.search(r"\b(\d{6})\b", self.sent[-1][2]).group(1)

    def reset(self, email, code, new_password="brandnew1"):
        return client.post(
            "/v1/auth/password/reset",
            json={"email": email, "code": code, "new_password": new_password},
        )


class ChangePasswordTest(_Case):
    def change(self, tokens, current, new):
        return client.post(
            "/v1/auth/password/change",
            json={"current_password": current, "new_password": new},
            headers=self.auth(tokens),
        )

    def test_change_keeps_this_device_and_signs_out_the_others(self) -> None:
        email, phone = self.register()
        tablet = self.login(email, PASSWORD).json()

        resp = self.change(phone, PASSWORD, "brandnew1")
        self.assertEqual(resp.status_code, 200, resp.text)
        fresh = resp.json()

        self.assertEqual(client.get("/v1/users/me", headers=self.auth(fresh)).status_code, 200)
        self.assertEqual(client.get("/v1/users/me", headers=self.auth(phone)).status_code, 401)
        self.assertEqual(client.get("/v1/users/me", headers=self.auth(tablet)).status_code, 401)
        old_refresh = client.post("/v1/auth/refresh", json={"refresh_token": tablet["refresh_token"]})
        self.assertEqual(old_refresh.status_code, 401)
        new_refresh = client.post("/v1/auth/refresh", json={"refresh_token": fresh["refresh_token"]})
        self.assertEqual(new_refresh.status_code, 200)

        self.assertEqual(self.login(email, PASSWORD).status_code, 401)
        self.assertEqual(self.login(email, "brandnew1").status_code, 200)

    def test_wrong_current_password_is_refused(self) -> None:
        email, tokens = self.register()
        resp = self.change(tokens, "not-it", "brandnew1")
        self.assertEqual(resp.status_code, 403, resp.text)
        self.assertEqual(resp.json()["detail"], "Current password is incorrect")
        self.assertEqual(self.login(email, PASSWORD).status_code, 200)

    def test_new_password_must_differ_and_be_long_enough(self) -> None:
        _, tokens = self.register()
        self.assertEqual(self.change(tokens, PASSWORD, PASSWORD).status_code, 400)
        self.assertEqual(self.change(tokens, PASSWORD, "short").status_code, 422)

    def test_change_needs_login(self) -> None:
        resp = client.post(
            "/v1/auth/password/change",
            json={"current_password": PASSWORD, "new_password": "brandnew1"},
        )
        self.assertEqual(resp.status_code, 401)

    def test_change_spends_a_pending_reset_code(self) -> None:
        email, tokens = self.register()
        self.forgot(email)
        code = self.last_code()
        self.assertEqual(self.change(tokens, PASSWORD, "brandnew1").status_code, 200)
        self.assertEqual(self.reset(email, code, "another1").status_code, 400)

    def test_tokens_from_before_fingerprints_still_work(self) -> None:
        # Sessions created before this release carry no fingerprint; they keep
        # working until they expire instead of everyone being signed out at once.
        email, _ = self.register()
        db = TestingSessionLocal()
        user = db.scalar(select(User).where(User.email == email))
        legacy_access = create_access_token(str(user.id), {"role": user.role})
        legacy_refresh = create_refresh_token(str(user.id))
        db.close()
        self.assertEqual(client.get("/v1/users/me", headers={"Authorization": f"Bearer {legacy_access}"}).status_code, 200)
        refreshed = client.post("/v1/auth/refresh", json={"refresh_token": legacy_refresh})
        self.assertEqual(refreshed.status_code, 200, refreshed.text)


class ForgotPasswordTest(_Case):
    def test_reply_is_the_same_whether_or_not_the_account_exists(self) -> None:
        email, _ = self.register()
        known = self.forgot(email)
        unknown = self.forgot("nobody-here@example.com")
        self.assertEqual(known.status_code, 202)
        self.assertEqual(unknown.status_code, 202)
        self.assertEqual(known.json(), unknown.json())
        self.assertEqual(len(self.sent), 1, "only the real account gets an email")
        self.assertEqual(self.sent[0][0], email)

    def test_code_resets_the_password_and_ends_every_session(self) -> None:
        email, tokens = self.register()
        self.forgot(email.upper())  # email matching ignores case
        code = self.last_code()
        resp = self.reset(email, code)
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(self.login(email, PASSWORD).status_code, 401)
        self.assertEqual(self.login(email, "brandnew1").status_code, 200)
        self.assertEqual(client.get("/v1/users/me", headers=self.auth(tokens)).status_code, 401)

    def test_code_works_only_once(self) -> None:
        email, _ = self.register()
        self.forgot(email)
        code = self.last_code()
        self.assertEqual(self.reset(email, code).status_code, 200)
        self.assertEqual(self.reset(email, code, "again123").status_code, 400)

    def test_wrong_guesses_count_down_then_lock_the_code(self) -> None:
        email, _ = self.register()
        self.forgot(email)
        code = self.last_code()
        wrong = f"{(int(code) + 1) % 1_000_000:06d}"
        first = self.reset(email, wrong)
        self.assertEqual(first.status_code, 400)
        self.assertIn("4 tries left", first.json()["detail"])
        for _ in range(4):
            self.reset(email, wrong)
        locked = self.reset(email, code)
        self.assertEqual(locked.status_code, 400, "the right code is useless after 5 wrong tries")
        self.assertIn("Request a new one", locked.json()["detail"])

    def test_expired_code_is_refused(self) -> None:
        email, _ = self.register()
        self.forgot(email)
        code = self.last_code()
        db = TestingSessionLocal()
        db.execute(update(PasswordResetCode).values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=1)))
        db.commit()
        db.close()
        self.assertEqual(self.reset(email, code).status_code, 400)

    def test_a_new_code_replaces_the_old_one(self) -> None:
        email, _ = self.register()
        self.forgot(email)
        first = self.last_code()
        self.forgot(email)
        second = self.last_code()
        if first != second:
            self.assertEqual(self.reset(email, first).status_code, 400)
        self.assertEqual(self.reset(email, second).status_code, 200)

    def test_an_older_code_does_not_come_back_when_the_newer_one_locks(self) -> None:
        # Otherwise each extra code requested would buy an attacker 5 more guesses.
        email, _ = self.register()
        self.forgot(email)
        older = self.last_code()
        self.forgot(email)
        newer = self.last_code()
        wrong = next(f"{n:06d}" for n in range(1_000_000) if f"{n:06d}" not in (older, newer))
        for _ in range(5):
            self.reset(email, wrong)
        if older != newer:
            self.assertEqual(self.reset(email, older).status_code, 400)

    def test_at_most_three_codes_per_hour(self) -> None:
        email, _ = self.register()
        for _ in range(4):
            self.assertEqual(self.forgot(email).status_code, 202)
        self.assertEqual(len(self.sent), 3)

    def test_code_for_one_account_does_not_work_for_another(self) -> None:
        alice, _ = self.register()
        bob, _ = self.register()
        self.forgot(alice)
        self.forgot(bob)
        alice_code = self.sent[0][2]
        code = re.search(r"\b(\d{6})\b", alice_code).group(1)
        self.assertEqual(self.reset(bob, code).status_code, 400)

    def test_badly_formed_code_is_rejected(self) -> None:
        email, _ = self.register()
        self.assertEqual(self.reset(email, "12ab56").status_code, 422)
        self.assertEqual(self.reset(email, "12345").status_code, 422)

    def test_unknown_email_cannot_reset(self) -> None:
        self.assertEqual(self.reset("nobody-here@example.com", "123456").status_code, 400)

    def test_without_an_email_service_the_app_is_told_to_contact_support(self) -> None:
        email, _ = self.register()
        with patch.object(settings, "environment", "production"):
            resp = self.forgot(email)
        self.assertEqual(resp.status_code, 503)
        self.assertIn(settings.support_email, resp.json()["detail"])
        self.assertEqual(self.sent, [])

    def test_deleting_the_account_removes_its_codes(self) -> None:
        email, tokens = self.register()
        self.forgot(email)
        db = TestingSessionLocal()
        user_id = db.scalar(select(User.id).where(User.email == email))
        self.assertEqual(len(db.scalars(select(PasswordResetCode).where(PasswordResetCode.user_id == user_id)).all()), 1)
        db.close()
        resp = client.request("DELETE", "/v1/users/me", json={"password": PASSWORD}, headers=self.auth(tokens))
        self.assertEqual(resp.status_code, 204, resp.text)
        db = TestingSessionLocal()
        self.assertEqual(db.scalars(select(PasswordResetCode).where(PasswordResetCode.user_id == user_id)).all(), [])
        db.close()


class MailerTest(unittest.TestCase):
    def capture(self):
        captured = {}

        class _Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"{}"

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["headers"] = {k.lower(): v for k, v in request.header_items()}
            captured["body"] = json.loads(request.data)
            captured["timeout"] = timeout
            return _Response()

        return captured, patch.object(mailer.urllib.request, "urlopen", fake_urlopen)

    def test_resend_request(self) -> None:
        captured, fake = self.capture()
        with fake, patch.multiple(settings, environment="production", email_provider="resend",
                                  resend_api_key="re_test", email_from="CoachVision <noreply@example.com>"):
            self.assertTrue(mailer.email_delivery_available())
            mailer.send_email("a@example.com", "Hi", "text body", "<p>html</p>")
        self.assertEqual(captured["url"], mailer.RESEND_URL)
        self.assertEqual(captured["headers"]["authorization"], "Bearer re_test")
        self.assertEqual(captured["body"], {"from": "CoachVision <noreply@example.com>", "to": ["a@example.com"],
                                            "subject": "Hi", "text": "text body", "html": "<p>html</p>"})

    def test_brevo_request(self) -> None:
        captured, fake = self.capture()
        with fake, patch.multiple(settings, environment="production", email_provider="brevo",
                                  brevo_api_key="xkeysib-test", email_from="CoachVision <noreply@example.com>"):
            mailer.send_email("a@example.com", "Hi", "text body", "<p>html</p>")
        self.assertEqual(captured["url"], mailer.BREVO_URL)
        self.assertEqual(captured["headers"]["api-key"], "xkeysib-test")
        self.assertEqual(captured["body"]["sender"], {"name": "CoachVision", "email": "noreply@example.com"})
        self.assertEqual(captured["body"]["to"], [{"email": "a@example.com"}])

    def test_console_only_counts_in_development(self) -> None:
        with patch.multiple(settings, email_provider="console", environment="production"):
            self.assertFalse(mailer.email_delivery_available())
            with self.assertRaises(RuntimeError):
                mailer.send_email("a@example.com", "Hi", "t", "h")
        with patch.multiple(settings, email_provider="console", environment="development"):
            self.assertTrue(mailer.email_delivery_available())

    def test_provider_without_a_key_is_not_available(self) -> None:
        with patch.multiple(settings, email_provider="resend", resend_api_key="", email_from="x@example.com"):
            self.assertFalse(mailer.email_delivery_available())
        with patch.multiple(settings, email_provider="brevo", brevo_api_key="k", email_from=""):
            self.assertFalse(mailer.email_delivery_available())

    def test_a_failed_send_is_logged_not_raised(self) -> None:
        def boom(*args):
            raise OSError("network down")

        with patch.object(password_reset, "send_email", boom), self.assertLogs("coachvision.services.password_reset", "ERROR"):
            password_reset.send_code_email("a@example.com", "123456")


if __name__ == "__main__":
    unittest.main()
