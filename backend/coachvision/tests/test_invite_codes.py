"""Short invite codes: format, forgiving entry, old tokens, and clear refusals."""

import re
import unittest
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.api.trainer import INVITE_ALPHABET, normalize_invite_code
from coachvision.db.base import Base
from coachvision.db.models import ClientInvite, User
from coachvision.db.session import get_db
from coachvision.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
client = TestClient(app)
CODE = re.compile(rf"^[{INVITE_ALPHABET}]{{4}}-[{INVITE_ALPHABET}]{{4}}$")


def _override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def _register(email: str, role: str) -> dict[str, str]:
    resp = client.post(
        "/v1/auth/register",
        json={
            "age": 18, "privacy_accepted": True, "terms_accepted": True,
            "email": email, "password": "secret123", "display_name": email.split("@")[0], "role": role},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


class NormalizeTest(unittest.TestCase):
    def test_forgiving_forms(self) -> None:
        for typed in ["K7QF-4MZ2", "k7qf 4mz2", "k7qf4mz2", " K7QF - 4MZ2 ", "k7qf–4mz2"]:
            self.assertEqual(normalize_invite_code(typed), "K7QF-4MZ2", typed)

    def test_not_a_code(self) -> None:
        for typed in ["", "K7QF-4MZ", "K7QF-4MZ22", "O0I1-L234", "abc"]:
            self.assertIsNone(normalize_invite_code(typed), typed)


class InviteCodeApiTest(unittest.TestCase):
    _previous = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._previous = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = _override_get_db
        cls.addClassCleanup(cls._restore)
        Base.metadata.create_all(bind=engine)
        cls.trainer = _register("codes.trainer@test.dev", "trainer")

    @classmethod
    def _restore(cls) -> None:
        if cls._previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = cls._previous

    def _invite(self) -> dict:
        resp = client.post("/v1/trainer/invites", json={}, headers=self.trainer)
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()

    def _accept(self, token: str, headers: dict) -> object:
        return client.post("/v1/invites/accept", json={"sharingAccepted": True, "token": token}, headers=headers)

    def test_consent_is_required_and_refusal_does_not_consume_invite(self):
        code = self._invite()["token"]
        headers = _register("codes.consent@test.dev", "client")
        for extra in ({}, {"sharingAccepted": False}, {"sharingAccepted": "yes"}):
            response = client.post("/v1/invites/accept", json={"token": code, **extra}, headers=headers)
            self.assertEqual(response.status_code, 422)
        self.assertEqual(client.get("/v1/me/trainers", headers=headers).json(), [])
        self.assertEqual(self._accept(code, headers).status_code, 200)

    def test_new_codes_are_short_and_unique(self) -> None:
        codes = {self._invite()["token"] for _ in range(25)}
        self.assertEqual(len(codes), 25)
        for code in codes:
            self.assertRegex(code, CODE)
        listed = client.get("/v1/trainer/invites", headers=self.trainer).json()
        self.assertTrue(all(CODE.match(i["token"]) for i in listed))

    def test_lowercase_with_space_is_accepted(self) -> None:
        code = self._invite()["token"]
        typed = code.replace("-", " ").lower()
        resp = self._accept(typed, _register("codes.space@test.dev", "client"))
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()["trainerName"], "codes.trainer")

    def test_no_dash_is_accepted(self) -> None:
        code = self._invite()["token"]
        resp = self._accept(code.replace("-", ""), _register("codes.nodash@test.dev", "client"))
        self.assertEqual(resp.status_code, 200, resp.text)

    def test_old_long_token_still_works_typed_exactly(self) -> None:
        db = TestingSessionLocal()
        trainer = db.query(User).filter_by(email="codes.trainer@test.dev").one()
        db.add(ClientInvite(
            trainer_id=trainer.id,
            token="Legacy-Token_abc123XYZ",
            expires_at=datetime.now(timezone.utc) + timedelta(days=3),
        ))
        db.commit()
        db.close()
        other = _register("codes.legacy2@test.dev", "client")
        self.assertEqual(self._accept("legacy-token_abc123xyz", other).status_code, 404)
        resp = self._accept("Legacy-Token_abc123XYZ", _register("codes.legacy@test.dev", "client"))
        self.assertEqual(resp.status_code, 200, resp.text)

    def test_reused_code_is_refused_plainly(self) -> None:
        code = self._invite()["token"]
        self.assertEqual(self._accept(code, _register("codes.first@test.dev", "client")).status_code, 200)
        resp = self._accept(code.lower(), _register("codes.second@test.dev", "client"))
        self.assertEqual(resp.status_code, 404)
        self.assertEqual(resp.json()["detail"], "This code has already been used. Ask your coach for a new one.")

    def test_revoked_code_is_refused_plainly(self) -> None:
        invite = self._invite()
        self.assertEqual(client.delete(f"/v1/trainer/invites/{invite['id']}", headers=self.trainer).status_code, 200)
        resp = self._accept(invite["token"], _register("codes.revoked@test.dev", "client"))
        self.assertEqual(resp.status_code, 404)
        self.assertIn("cancelled", resp.json()["detail"])

    def test_expired_code_is_refused_plainly(self) -> None:
        db = TestingSessionLocal()
        trainer = db.query(User).filter_by(email="codes.trainer@test.dev").one()
        db.add(ClientInvite(
            trainer_id=trainer.id,
            token="ABCD-EFGH",
            expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        ))
        db.commit()
        db.close()
        headers = _register("codes.expired@test.dev", "client")
        for _ in range(2):  # first marks it expired, second reads the stored status
            resp = self._accept("abcd efgh", headers)
            self.assertEqual(resp.status_code, 410)
            self.assertEqual(resp.json()["detail"], "This code has expired. Ask your coach for a new one.")

    def test_unknown_code_is_refused_plainly(self) -> None:
        resp = self._accept("ZZZZ-ZZZZ", _register("codes.unknown@test.dev", "client"))
        self.assertEqual(resp.status_code, 404)
        self.assertIn("doesn't match any invite", resp.json()["detail"])


if __name__ == "__main__":
    unittest.main()
