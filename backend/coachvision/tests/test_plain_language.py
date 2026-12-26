"""User-facing training text stays in plain words and never contradicts the numbers."""

from coachvision.services.fatigue_engine import predict_rule_v1
from coachvision.services.fatigue_features import RollingFeatureSnapshot
from coachvision.services.session_feedback_generator import _add_rep_metric_issues, _compose_summary


def _tired_snapshot() -> RollingFeatureSnapshot:
    return RollingFeatureSnapshot(
        sessions_7d=5,
        reps_7d=900,
        avg_form_score_7d=45.0,
        avg_rom_7d=80.0,
        rom_trend_7d=-9.5,
        avg_rep_duration_ms_7d=1800.0,
        days_since_last_session=0,
        form_degradation_7d=-71.5,
        shallow_rep_ratio_7d=0.5,
        rep_duration_trend_7d=1.4,
    )


def test_readiness_factors_avoid_symbols_and_model_jargon():
    result = predict_rule_v1(_tired_snapshot(), {"stress": 4}, window_days=14, exercise_id="squat")
    details = [factor.detail for factor in result.explainability]
    assert details, "expected factors for a tired athlete"
    for text in details:
        assert "Δ" not in text
        assert "window" not in text
        assert "ROM" not in text
        assert "(s)" not in text


def test_unscored_set_is_not_praised():
    text = _compose_summary(2, 0, {}, [], {})
    assert "Solid" not in text
    assert "couldn't score your form" in text
    assert "2 reps" in text


def test_exercise_without_form_score_does_not_blame_the_camera():
    text = _compose_summary(6, 0, {}, [], {}, has_form_score=False)
    assert "6 reps" in text
    assert "camera" not in text


def test_good_squats_are_not_reported_as_incomplete():
    # The counter ends a rep just after 155 degrees, the standing position.
    good_rep = {"min_angle": 85, "max_angle": 156, "range_of_motion": 71, "duration": 2.5, "depth_quality": "good"}
    issues = []
    _add_rep_metric_issues("squat", good_rep, issues.append)
    assert issues == []


def test_flagged_set_reads_like_a_sentence():
    text = _compose_summary(3, 67, {"a": 1}, ["a"], {"a": "Rushed reps"})
    assert text.startswith("Completed 3 reps; overall score around 67/100. Main focus: rushed reps (once).")


def test_low_score_without_flags_is_not_called_solid():
    text = _compose_summary(10, 45, {}, [], {})
    assert "Solid" not in text
    assert "45/100" in text


def test_good_clean_set_is_still_praised():
    assert _compose_summary(1, 90, {}, [], {}).startswith("Solid session: 1 rep ")


def test_recommendations_are_plain_actions():
    for snapshot_kwargs in ({}, {"stress": 5, "sleep_hours": 4, "soreness": 5}):
        result = predict_rule_v1(_tired_snapshot(), snapshot_kwargs, window_days=14, exercise_id="squat")
        text = result.recommendation
        assert text.startswith("You're"), text
        for jargon in ("mobility", "variation", "degrades", "technique cues"):
            assert jargon not in text, text
