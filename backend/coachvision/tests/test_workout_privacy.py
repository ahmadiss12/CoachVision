from types import SimpleNamespace

from sqlalchemy import create_engine
from sqlalchemy.orm import Session as DbSession

from coachvision.api.schemas import CreateSessionRequest
from coachvision.api.sessions import create_session
from coachvision.db.base import Base
from coachvision.db.models import Exercise, Session, User

from coachvision.api.fatigue import _feature_snapshot_from_row, _reported_snapshot


def test_missing_answers_are_not_reported_or_mutated():
    snapshot = {"self_report": {"sleepHours": 7.5, "muscleSoreness": 2, "stress": 2}}
    assert _reported_snapshot(snapshot, {}) == {"self_report": {}}
    assert _reported_snapshot(snapshot, {"stress": 2})["self_report"] == {"stress": 2}
    assert snapshot["self_report"]["sleepHours"] == 7.5


def test_history_hides_imputed_values_but_keeps_explicit_zero():
    row = SimpleNamespace(input_snapshot={
        "userContext": {"sleepHours": 0, "stress": None},
        "feature_snapshot": {"self_report": {"sleepHours": 0, "stress": 2}, "sessions": 8},
    })
    assert _feature_snapshot_from_row(row) == {"self_report": {"sleepHours": 0}, "sessions": 8}


def test_create_session_only_records_explicit_weight():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with DbSession(engine) as db:
        user = User(display_name="Client", role="client", email="client@example.org",
                    password_hash="test", weight_kg=81)
        db.add_all([user, Exercise(id="squat", name="Squat", default_difficulty="intermediate")])
        db.commit()
        for fields, expected in [({}, None), ({"bodyWeightKg": None}, None), ({"bodyWeightKg": 72}, 72)]:
            request = CreateSessionRequest(exerciseId="squat", **fields)
            response = create_session(request, db, user)
            assert response.body_weight_kg == expected
            assert db.get(Session, response.id).body_weight_kg == expected
        assert user.weight_kg == 81
    engine.dispose()
