"""The profile photo and training goals are saved on the account."""

import base64
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.api.schemas import AVATAR_MAX_CHARS
from coachvision.db.base import Base
from coachvision.db.session import get_db
from coachvision.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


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
SMALL_JPEG = "data:image/jpeg;base64," + base64.b64encode(b"\xff\xd8\xff\xe0" + b"0" * 2000).decode()


class ProfilePhotoAndGoalsTests(unittest.TestCase):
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
        resp = client.post(
            "/v1/auth/register",
            json={"email": f"u-{uuid4().hex[:8]}@example.com", "password": "secret123", "display_name": "Maya"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.headers = {"Authorization": f"Bearer {resp.json()['access_token']}"}

    def patch_me(self, body):
        return client.patch("/v1/users/me", json=body, headers=self.headers)

    def test_photo_is_saved_and_comes_back(self):
        self.assertEqual(self.patch_me({"avatar_url": SMALL_JPEG}).status_code, 200)
        me = client.get("/v1/users/me", headers=self.headers).json()
        self.assertEqual(me["avatar_url"], SMALL_JPEG)

    def test_saving_body_data_keeps_the_photo(self):
        self.patch_me({"avatar_url": SMALL_JPEG})
        self.patch_me({"height_cm": 170, "weight_kg": 64})
        me = client.get("/v1/users/me", headers=self.headers).json()
        self.assertEqual(me["avatar_url"], SMALL_JPEG)

    def test_device_only_paths_are_rejected(self):
        for value in ("file:///data/user/0/photo.jpg", "blob:http://x/1", "content://media/1", "data:text/html;base64,PGI+"):
            self.assertEqual(self.patch_me({"avatar_url": value}).status_code, 422, value)

    def test_oversized_photo_is_rejected(self):
        huge = "data:image/jpeg;base64," + "A" * AVATAR_MAX_CHARS
        resp = self.patch_me({"avatar_url": huge})
        self.assertEqual(resp.status_code, 422)
        self.assertIn("too large", resp.text)

    def test_goals_are_saved_and_come_back(self):
        resp = self.patch_me({"target_weight_kg": 60, "target_body_fat_percent": 20, "weekly_workout_target": 3})
        self.assertEqual(resp.status_code, 200, resp.text)
        me = client.get("/v1/users/me", headers=self.headers).json()
        self.assertEqual((me["target_weight_kg"], me["target_body_fat_percent"], me["weekly_workout_target"]), (60, 20, 3))

    def test_new_account_has_no_goals(self):
        me = client.get("/v1/users/me", headers=self.headers).json()
        self.assertIsNone(me["weekly_workout_target"])

    def test_out_of_range_goals_are_rejected(self):
        for body in ({"weekly_workout_target": 0}, {"weekly_workout_target": 15}, {"target_weight_kg": 5}, {"target_body_fat_percent": 0}):
            self.assertEqual(self.patch_me(body).status_code, 422, body)
