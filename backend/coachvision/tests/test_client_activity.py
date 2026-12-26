"""Client activity on the coach's roster: last workout, count and average this week."""

import unittest
from datetime import datetime, timedelta, timezone

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.db.base import Base
from coachvision.db.models import Exercise, Session as WorkoutSession, User
from coachvision.db.session import get_db
from coachvision.main import app

engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
client = TestClient(app)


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


def _user_id(email: str):
    db = TestingSessionLocal()
    try:
        return db.query(User).filter_by(email=email).one().id
    finally:
        db.close()


def _workout(user_id, days_ago: float, score, status: str = "completed") -> None:
    when = datetime.now(timezone.utc) - timedelta(days=days_ago)
    db = TestingSessionLocal()
    db.add(WorkoutSession(
        user_id=user_id,
        exercise_id="squat",
        difficulty="intermediate",
        status=status,
        avg_form_score=score,
        started_at=when - timedelta(minutes=10),
        ended_at=when if status == "completed" else None,
        created_at=when - timedelta(minutes=10),
    ))
    db.commit()
    db.close()


class ClientActivityTest(unittest.TestCase):
    _previous = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._previous = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = _override_get_db
        cls.addClassCleanup(cls._restore)
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()
        db.add(Exercise(id="squat", name="Squat", default_difficulty="intermediate"))
        db.commit()
        db.close()
        cls.trainer = _register("activity.trainer@test.dev", "trainer")
        cls.active = _register("activity.active@test.dev", "client")
        cls.lapsed = _register("activity.lapsed@test.dev", "client")
        cls.fresh = _register("activity.fresh@test.dev", "client")
        for headers in (cls.active, cls.lapsed, cls.fresh):
            code = client.post("/v1/trainer/invites", json={}, headers=cls.trainer).json()["token"]
            assert client.post("/v1/invites/accept", json={"sharingAccepted": True, "token": code}, headers=headers).status_code == 200

        active = _user_id("activity.active@test.dev")
        _workout(active, 1, 73)
        _workout(active, 2, 74)
        _workout(active, 3, 0)          # not scored: counted, not averaged
        _workout(active, 4, None)       # no score at all
        _workout(active, 0.5, 99, status="aborted")  # not completed: ignored
        _workout(active, 9, 20)         # outside the week
        lapsed = _user_id("activity.lapsed@test.dev")
        _workout(lapsed, 12, 60)
        _workout(lapsed, 30, 50)

    @classmethod
    def _restore(cls) -> None:
        if cls._previous is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = cls._previous

    def _roster(self) -> dict[str, dict]:
        resp = client.get("/v1/trainer/clients", headers=self.trainer)
        self.assertEqual(resp.status_code, 200, resp.text)
        return {item["email"]: item for item in resp.json()}

    def test_every_item_has_the_fields(self) -> None:
        for item in self._roster().values():
            for key in ("lastWorkoutAt", "workoutsLast7Days", "avgFormScore7d"):
                self.assertIn(key, item)

    def test_active_client(self) -> None:
        item = self._roster()["activity.active@test.dev"]
        self.assertEqual(item["workoutsLast7Days"], 4)
        self.assertEqual(item["avgFormScore7d"], 74)  # (73 + 74) / 2 = 73.5, half up
        last = datetime.fromisoformat(item["lastWorkoutAt"].replace("Z", "+00:00"))
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - last
        self.assertTrue(timedelta(hours=23) < age < timedelta(hours=25), age)

    def test_lapsed_client(self) -> None:
        item = self._roster()["activity.lapsed@test.dev"]
        self.assertEqual(item["workoutsLast7Days"], 0)
        self.assertIsNone(item["avgFormScore7d"])
        self.assertIsNotNone(item["lastWorkoutAt"])

    def test_never_trained_client(self) -> None:
        item = self._roster()["activity.fresh@test.dev"]
        self.assertIsNone(item["lastWorkoutAt"])
        self.assertEqual(item["workoutsLast7Days"], 0)
        self.assertIsNone(item["avgFormScore7d"])

    def test_my_trainers_has_defaults(self) -> None:
        resp = client.get("/v1/me/trainers", headers=self.active)
        self.assertEqual(resp.status_code, 200, resp.text)
        [item] = resp.json()
        self.assertIsNone(item["lastWorkoutAt"])
        self.assertEqual(item["workoutsLast7Days"], 0)
        self.assertIsNone(item["avgFormScore7d"])


if __name__ == "__main__":
    unittest.main()
