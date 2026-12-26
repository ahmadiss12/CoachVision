"""The name people type at sign-up and in Settings, and the phone's time zone."""

import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.db.base import Base
from coachvision.db.session import get_db
from coachvision.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def _override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


client = TestClient(app)


def _register(display_name="Lina Haddad"):
    return client.post(
        "/v1/auth/register",
        json={
            "age": 18, "privacy_accepted": True, "terms_accepted": True,
            "email": f"n-{uuid4().hex[:8]}@example.com", "password": "secret123", "display_name": display_name},
    )


class DisplayNameAndTimezoneTests(unittest.TestCase):
    _previous_override = None

    @classmethod
    def setUpClass(cls) -> None:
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
        resp = _register()
        self.assertEqual(resp.status_code, 200, resp.text)
        self.headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    def me(self):
        return client.get("/v1/users/me", headers=self.headers).json()

    def patch_me(self, body):
        return client.patch("/v1/users/me", json=body, headers=self.headers)

    def test_name_from_sign_up_is_kept_as_typed(self):
        self.assertEqual(self.me()["display_name"], "Lina Haddad")

    def test_sign_up_trims_the_name(self):
        resp = _register("  maya el-Khoury  ")
        self.assertEqual(resp.status_code, 200, resp.text)
        headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}
        me = client.get("/v1/users/me", headers=headers).json()
        self.assertEqual(me["display_name"], "maya el-Khoury")

    def test_sign_up_rejects_a_blank_or_too_long_name(self):
        self.assertEqual(_register("   ").status_code, 422)
        self.assertEqual(_register("x" * 81).status_code, 422)

    def test_name_can_be_changed_and_is_trimmed(self):
        resp = self.patch_me({"display_name": "  Lina H.  "})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["display_name"], "Lina H.")
        self.assertEqual(self.me()["display_name"], "Lina H.")

    def test_name_of_80_characters_is_allowed(self):
        resp = self.patch_me({"display_name": "a" * 80})
        self.assertEqual(resp.status_code, 200, resp.text)

    def test_blank_or_too_long_name_is_rejected(self):
        for bad in ["", "   ", "b" * 81]:
            with self.subTest(name=bad):
                self.assertEqual(self.patch_me({"display_name": bad}).status_code, 422)
        self.assertEqual(self.me()["display_name"], "Lina Haddad")

    def test_other_fields_leave_the_name_alone(self):
        self.assertEqual(self.patch_me({"height_cm": 170}).status_code, 200)
        self.assertEqual(self.me()["display_name"], "Lina Haddad")

    def test_time_zone_from_the_phone_is_saved(self):
        resp = self.patch_me({"timezone": "Asia/Beirut"})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(self.me()["timezone"], "Asia/Beirut")

    def test_unknown_time_zone_is_rejected(self):
        self.assertEqual(self.patch_me({"timezone": "Mars/Olympus"}).status_code, 422)
