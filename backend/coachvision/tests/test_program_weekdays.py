"""Programs run on weekdays: dayIndex 1 = Monday, assignments start on a Monday,
and trainers can edit a program in place."""

import unittest
from datetime import datetime, timezone
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.db.base import Base
from coachvision.db.models import Exercise, Program, ProgramAssignment, TrainerClient, User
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

# Wednesday 2 December 2026, midday UTC. Its Monday is 30 November.
WEDNESDAY = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def _freeze(moment: datetime):
    return patch("coachvision.api.programs._utcnow", return_value=moment)


def _register(role: str) -> tuple[dict[str, str], str]:
    email = f"{role}-{uuid4().hex[:8]}@test.dev"
    resp = client.post(
        "/v1/auth/register",
        json={
            "age": 18, "privacy_accepted": True, "terms_accepted": True,
            "email": email, "password": "secret123", "display_name": "Sam", "role": role},
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}, email


def _user_id(email: str):
    db = TestingSessionLocal()
    try:
        return db.query(User).filter_by(email=email).one().id
    finally:
        db.close()


def _day(index: int, sets: int = 3, reps: int = 10) -> dict:
    return {
        "dayIndex": index,
        "exercises": [{"exerciseId": "squat", "targetSets": sets, "targetReps": reps}],
    }


class ProgramWeekdayTests(unittest.TestCase):
    _previous_override = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._previous_override = app.dependency_overrides.get(get_db)
        app.dependency_overrides[get_db] = _override_get_db
        Base.metadata.create_all(bind=engine)
        db = TestingSessionLocal()
        if db.get(Exercise, "squat") is None:
            db.add(Exercise(id="squat", name="Squat", default_difficulty="intermediate"))
            db.commit()
        db.close()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._previous_override is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = cls._previous_override

    def setUp(self) -> None:
        self.trainer, trainer_email = _register("trainer")
        self.client_headers, client_email = _register("client")
        self.client_id = _user_id(client_email)
        db = TestingSessionLocal()
        db.add(TrainerClient(trainer_id=_user_id(trainer_email), client_id=self.client_id))
        db.commit()
        db.close()

    def _create(self, days: list[dict], weeks: int = 1, name: str = "Weekday plan"):
        resp = client.post(
            "/v1/trainer/programs",
            json={"name": name, "weeks": weeks, "days": days},
            headers=self.trainer,
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()["id"]

    def _assign(self, program_id: str, **extra):
        resp = client.post(
            f"/v1/trainer/programs/{program_id}/assign",
            json={"clientId": str(self.client_id), **extra},
            headers=self.trainer,
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    def _today(self) -> dict:
        resp = client.get("/v1/me/plan/today", headers=self.client_headers)
        self.assertEqual(resp.status_code, 200, resp.text)
        return resp.json()

    # --- start date and weekday mapping -------------------------------------------

    def test_assigned_on_wednesday_starts_that_monday(self) -> None:
        program_id = self._create([_day(1), _day(3, reps=12)])
        with _freeze(WEDNESDAY):
            assigned = self._assign(program_id)
            plan = self._today()
        self.assertEqual(assigned["startDate"], "2026-11-30")
        self.assertEqual(plan["startDate"], "2026-11-30")
        self.assertFalse(plan["restDay"])
        self.assertEqual(plan["dayIndex"], 3)
        self.assertEqual(plan["exercises"][0]["prescribedReps"], 12)

    def test_rest_day_message(self) -> None:
        program_id = self._create([_day(1)])
        with _freeze(WEDNESDAY):
            self._assign(program_id)
            plan = self._today()
        self.assertTrue(plan["restDay"])
        self.assertEqual(plan["dayIndex"], 3)
        self.assertEqual(plan["message"], "No training today. Rest and recover.")

    def test_week_two_of_a_two_week_program(self) -> None:
        program_id = self._create([_day(3, reps=5), _day(10, reps=7)], weeks=2)
        with _freeze(WEDNESDAY):
            self._assign(program_id)
        # Wednesday 9 Dec is in week 2.
        with _freeze(datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)):
            plan = self._today()
        self.assertEqual(plan["dayIndex"], 10)
        self.assertEqual(plan["cycleLength"], 14)
        self.assertEqual(plan["exercises"][0]["prescribedReps"], 7)
        # Week 3 starts again at week 1.
        with _freeze(datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)):
            plan = self._today()
        self.assertEqual(plan["dayIndex"], 3)
        self.assertEqual(plan["exercises"][0]["prescribedReps"], 5)

    def test_explicit_start_date_moves_back_to_its_monday(self) -> None:
        program_id = self._create([_day(1)])
        with _freeze(WEDNESDAY):
            assigned = self._assign(program_id, startDate="2026-12-10")  # a Thursday
            plan = self._today()
        self.assertEqual(assigned["startDate"], "2026-12-07")
        self.assertTrue(plan["restDay"])
        self.assertEqual(plan["startDate"], "2026-12-07")
        self.assertEqual(plan["message"], "Your plan starts on Mon 7 Dec.")

    def test_client_time_zone_decides_today(self) -> None:
        db = TestingSessionLocal()
        db.get(User, self.client_id).timezone = "Pacific/Auckland"
        db.commit()
        db.close()
        program_id = self._create([_day(1), _day(2, reps=4)])
        # Sunday 6 Dec 20:00 UTC is already Monday 7 Dec in Auckland.
        with _freeze(datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc)):
            assigned = self._assign(program_id)
            plan = self._today()
        self.assertEqual(assigned["startDate"], "2026-12-07")
        self.assertEqual(plan["dayIndex"], 1)
        self.assertFalse(plan["restDay"])

    def test_assignment_list_counts_days_in_client_time(self) -> None:
        program_id = self._create([_day(1)])
        with _freeze(WEDNESDAY):
            self._assign(program_id)
            rows = client.get(
                f"/v1/trainer/clients/{self.client_id}/assignments", headers=self.trainer
            ).json()
        self.assertEqual(rows[0]["daysElapsed"], 3)

    def test_existing_mid_week_assignment_is_left_alone(self) -> None:
        program_id = self._create([_day(1)])
        db = TestingSessionLocal()
        db.add(
            ProgramAssignment(
                program_id=db.get(Program, UUID(program_id)).id,
                trainer_id=db.query(TrainerClient).filter_by(client_id=self.client_id).one().trainer_id,
                client_id=self.client_id,
                start_date=datetime(2026, 12, 2).date(),
            )
        )
        db.commit()
        db.close()
        with _freeze(WEDNESDAY):
            plan = self._today()
        self.assertEqual(plan["startDate"], "2026-12-02")
        self.assertEqual(plan["dayIndex"], 1)
        self.assertFalse(plan["restDay"])

    # --- names -------------------------------------------------------------------

    def test_blank_name_rejected(self) -> None:
        resp = client.post(
            "/v1/trainer/programs",
            json={"name": "   ", "weeks": 1, "days": [_day(1)]},
            headers=self.trainer,
        )
        self.assertEqual(resp.status_code, 422)
        self.assertIn("Give the program a name.", resp.text)

    # --- editing -----------------------------------------------------------------

    def _put(self, program_id: str, body: dict, headers=None):
        return client.put(
            f"/v1/trainer/programs/{program_id}", json=body, headers=headers or self.trainer
        )

    def test_owner_can_edit_in_place(self) -> None:
        program_id = self._create([_day(1), _day(3)])
        resp = self._put(
            program_id,
            {"name": "  Renamed  ", "weeks": 2, "days": [_day(2, reps=6), _day(9, reps=8)]},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["id"], program_id)
        self.assertEqual(body["name"], "Renamed")
        self.assertEqual(body["weeks"], 2)
        self.assertEqual([d["dayIndex"] for d in body["days"]], [2, 9])
        self.assertIsNotNone(body["updatedAt"])
        listed = client.get("/v1/trainer/programs", headers=self.trainer).json()
        mine = [p for p in listed if p["id"] == program_id]
        self.assertEqual(len(mine), 1)
        self.assertEqual(mine[0]["days"][0]["exercises"][0]["targetReps"], 6)

    def test_edit_can_reuse_the_same_weekdays(self) -> None:
        program_id = self._create([_day(1, reps=5), _day(3, reps=5)])
        resp = self._put(program_id, {"name": "Same days", "weeks": 1, "days": [_day(1, reps=9), _day(3, reps=9)]})
        self.assertEqual(resp.status_code, 200, resp.text)
        reps = [d["exercises"][0]["targetReps"] for d in resp.json()["days"]]
        self.assertEqual(reps, [9, 9])

    def test_other_trainer_and_unknown_get_404(self) -> None:
        program_id = self._create([_day(1)])
        other, _ = _register("trainer")
        body = {"name": "Mine now", "weeks": 1, "days": [_day(1)]}
        self.assertEqual(self._put(program_id, body, headers=other).status_code, 404)
        self.assertEqual(self._put(str(uuid4()), body).status_code, 404)

    def test_client_gets_403(self) -> None:
        program_id = self._create([_day(1)])
        resp = self._put(program_id, {"name": "x", "weeks": 1, "days": []}, headers=self.client_headers)
        self.assertEqual(resp.status_code, 403)

    def test_edit_uses_the_same_checks(self) -> None:
        program_id = self._create([_day(1)])
        cases = [
            {"name": "", "weeks": 1, "days": [_day(1)]},
            {"name": "Too far", "weeks": 1, "days": [_day(8)]},
            {"name": "Twice", "weeks": 1, "days": [_day(2), _day(2)]},
            {"name": "Unknown", "weeks": 1, "days": [{"dayIndex": 1, "exercises": [{"exerciseId": "nope"}]}]},
        ]
        for body in cases:
            with self.subTest(body=body["name"]):
                self.assertEqual(self._put(program_id, body).status_code, 422)
        # Nothing changed after the failed edits.
        listed = client.get("/v1/trainer/programs", headers=self.trainer).json()
        self.assertEqual([d["dayIndex"] for d in listed[0]["days"]], [1])

    def test_assigned_client_sees_the_edit(self) -> None:
        program_id = self._create([_day(1)])
        with _freeze(WEDNESDAY):
            self._assign(program_id)
            self.assertTrue(self._today()["restDay"])
            self._put(program_id, {"name": "Now Wednesdays", "weeks": 1, "days": [_day(3, reps=11)]})
            plan = self._today()
        self.assertFalse(plan["restDay"])
        self.assertEqual(plan["programName"], "Now Wednesdays")
        self.assertEqual(plan["exercises"][0]["prescribedReps"], 11)


if __name__ == "__main__":
    unittest.main()
