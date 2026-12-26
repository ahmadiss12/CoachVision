"""On-device pose landmarks -> ExerciseDispatcher metrics (v1 WebSocket)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from coachvision.ai.counters.dispatcher import ExerciseDispatcher
from coachvision.ai.squat_form_classifier import (
    SquatFormPrediction,
    SquatFormSmoother,
    get_squat_form_classifier,
)
from coachvision.ai.utils.geometry import LandmarkFilter
from coachvision.ai.voice.feedback_policy import FeedbackLabel, FeedbackPolicy
from coachvision.ai.voice.phrases import get_phrase
from coachvision.realtime.contract import WsErrorCode

# Normalized joint names used by the live exercise counters.
IMPORTANT_LANDMARKS: dict[str, int] = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# One Euro filter tuning for live landmark smoothing.
#
# The filter behaves as an EMA whose group delay is roughly
# ``(1 - alpha) / alpha * Te`` with ``alpha = r / (r + 1)`` and
# ``r = 2*pi*cutoff*Te``. At a ~15 Hz live rate (Te = 0.067 s):
#   min_cutoff 0.5 Hz -> alpha 0.17 -> ~320 ms of lag
#   min_cutoff 2.0 Hz -> alpha 0.46 -> ~80 ms of lag
# Landmarks arrive in normalized [0, 1] coordinates, so joint speed during a
# squat is only ~0.3 units/s; beta must be O(1) to meaningfully raise the
# cutoff during fast motion (the previous 0.01 added ~0.003 Hz, i.e. nothing).
LANDMARK_FILTER_MIN_CUTOFF = 2.0
LANDMARK_FILTER_BETA = 1.0

# When the camera can't see the body clearly, the counters drop the rep in
# progress. One blurry frame should not do that, so shorter gaps are skipped and
# the rep goes on with the next clear frame.
MIN_CLEAR_CONFIDENCE = 0.5
UNCLEAR_GRACE_MS = 600


@dataclass
class LiveSessionState:
    """Per-WebSocket-connection state (no global dispatcher singleton)."""

    session_id: str
    exercise_name: str
    difficulty: str
    # Skeleton overlays are drawn client-side from the client's own landmarks,
    # so echoing 33 landmarks back on every metrics message is wasted payload.
    # Clients that want the server copy opt in via `includePose` on `start`.
    include_pose: bool = False
    dispatcher: ExerciseDispatcher = field(default_factory=ExerciseDispatcher)
    frame_count: int = 0
    fps: float = 30.0
    last_timestamp_ms: int = 0
    last_clear_ms: int | None = None
    last_counter_output: tuple[int, Any, float] | None = None
    landmark_filters: dict[str, LandmarkFilter] = field(default_factory=dict)
    voice_policy: FeedbackPolicy = field(init=False)
    last_voice_feedback: str | None = None
    last_voice_count: int = 0
    squat_form_smoother: SquatFormSmoother = field(default_factory=SquatFormSmoother)

    pose_fps: int | None = None

    def __post_init__(self) -> None:
        overrides = None
        if self.exercise_name == "squat" and self.pose_fps in (15, 20):
            # At the original 10 Hz, 3 angles span 200 ms and 7 predictions
            # span 600 ms. Count intervals between samples, including both ends.
            overrides = {"angle_buffer_size": 1 + round(0.2 * self.pose_fps)}
            self.squat_form_smoother = SquatFormSmoother(window_size=1 + round(0.6 * self.pose_fps))
        self.dispatcher.set_exercise(self.exercise_name, level=self.difficulty, custom_config=overrides)
        self.voice_policy = FeedbackPolicy(self.exercise_name, self.difficulty)
        for name in IMPORTANT_LANDMARKS:
            self.landmark_filters[name] = LandmarkFilter(
                min_cutoff=LANDMARK_FILTER_MIN_CUTOFF,
                beta=LANDMARK_FILTER_BETA,
            )

    def reset_counters(self) -> None:
        self.dispatcher.reset()
        for flt in self.landmark_filters.values():
            flt.reset()
        self.frame_count = 0
        self.last_clear_ms = None
        self.voice_policy = FeedbackPolicy(self.exercise_name, self.difficulty)
        self.last_voice_feedback = None
        self.last_voice_count = 0
        self.squat_form_smoother.reset()

    def _extract_landmarks(self, pose_landmarks: Any) -> dict[str, tuple[float, float]]:
        t = time.time()
        out: dict[str, tuple[float, float]] = {}
        lm_list = pose_landmarks  # iterable of landmarks
        for name, idx in IMPORTANT_LANDMARKS.items():
            if idx < len(lm_list):
                lm = lm_list[idx]
                fx, fy = self.landmark_filters[name].filter(lm.x, lm.y, t)
                out[name] = (fx, fy)
        return out


class ClientPoseLandmark(NamedTuple):
    """Small adapter for normalized landmarks produced by client-side MediaPipe JS."""

    x: float
    y: float
    presence: float = 1.0


def _serialize_pose_landmarks(pose_lms: Any) -> list[list[float]]:
    """Normalized [x, y, presence] per landmark for mobile skeleton overlay."""
    return [[float(lm.x), float(lm.y), float(lm.presence)] for lm in pose_lms]


def _infer_form_name(form_warning: str | None) -> str:
    if not form_warning:
        return "Correct"
    lower = form_warning.lower()
    if "shallow" in lower or "deeper" in lower or "depth" in lower:
        return "Shallow"
    if "lean" in lower or "chest" in lower:
        return "Forward Lean"
    return "Adjust"


def _can_judge_squat(form_name: str, movement_state: str) -> bool:
    """Standing between reps is not a squat, and "go deeper" is no use on the way up."""
    if movement_state in ("IDLE", "UP"):
        return False
    return not (form_name == "Shallow" and movement_state == "ASCENDING")


def _resolve_form_metrics(
    state: LiveSessionState,
    pose_lms: Any,
    pose_confidence: float,
    movement_state: str,
    rule_feedback: str | None,
    timing_ms: dict[str, Any],
) -> tuple[str, str, float | None, list[float] | None, str]:
    """Use XGBoost for squat form and retain rule feedback as a safe fallback."""
    prediction: SquatFormPrediction | None = None
    exercise = state.exercise_name.lower().replace("-", "_").replace(" ", "_")
    if exercise == "squat" and pose_confidence >= 0.5:
        classifier = get_squat_form_classifier()
        prediction = classifier.predict(pose_lms)
        if prediction is not None:
            prediction = state.squat_form_smoother.update(prediction, classifier.class_names)
            timing_ms["form_model"] = round(prediction.inference_ms, 2)

    if prediction is not None and not _can_judge_squat(prediction.form_name, movement_state):
        return "Correct", rule_feedback or "Keep going.", None, prediction.probabilities, "xgboost"

    if prediction is not None and prediction.confidence >= 0.5:
        return (
            prediction.form_name,
            prediction.feedback,
            prediction.confidence,
            prediction.probabilities,
            "xgboost",
        )

    source = "rule_based_fallback" if exercise == "squat" else "rule_based"
    return (
        # Most feedback is guidance ("Press upward"); only a correction means wrong form.
        _infer_form_name(state.dispatcher.get_form_warning()),
        rule_feedback or "Keep going.",
        None,
        None,
        source,
    )


def _voice_cue_for_metrics(
    state: LiveSessionState,
    count: int,
    movement_state: str,
    angle: float,
    form_name: str | None,
    feedback: str | None,
) -> dict[str, str] | None:
    is_hold_exercise = state.exercise_name.lower().replace("-", "_").replace(" ", "_") in {"plank", "wall_sit"}
    label = state.voice_policy.decide(count, movement_state, angle, form_name)
    if label == FeedbackLabel.NONE:
        phrase = ""
    else:
        if label == FeedbackLabel.REP_COMPLETE:
            state.voice_policy.mark_rep_spoken()
        phrase = get_phrase(state.exercise_name, state.difficulty, label)

    if phrase:
        state.last_voice_count = max(state.last_voice_count, count)
        return {"label": label.value, "text": phrase}

    if count > state.last_voice_count:
        state.last_voice_count = count
        cue_name = "hold_complete" if is_hold_exercise else "rep_complete"
        cue_text = "Good hold" if is_hold_exercise else "Good rep"
        return {"label": f"{cue_name}_{count}", "text": cue_text}

    clean_feedback = (feedback or "").strip()
    if clean_feedback and clean_feedback.lower() not in {"keep going", "keep going."}:
        # A countdown ("Hold for 4 more seconds") changes on screen but is only said once.
        cue = re.sub(r"\d+", "#", clean_feedback)
        if cue != state.last_voice_feedback:
            state.last_voice_feedback = cue
            return {"label": f"feedback_{abs(hash(cue))}", "text": clean_feedback}

    state.last_voice_count = max(state.last_voice_count, count)
    return None


def _normalize_timestamp(state: LiveSessionState, timestamp_ms: int | None) -> int:
    state.frame_count += 1
    if timestamp_ms is None:
        timestamp_ms = int(time.monotonic() * 1000)
    if timestamp_ms <= state.last_timestamp_ms:
        timestamp_ms = state.last_timestamp_ms + 1
    state.last_timestamp_ms = timestamp_ms
    return timestamp_ms


def _coerce_client_pose_landmarks(raw_landmarks: Any) -> list[ClientPoseLandmark] | None:
    if not isinstance(raw_landmarks, list):
        return None

    landmarks: list[ClientPoseLandmark] = []
    for raw in raw_landmarks:
        try:
            if isinstance(raw, dict):
                x = float(raw["x"])
                y = float(raw["y"])
                presence = float(raw.get("presence", raw.get("visibility", 1.0)))
            elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
                x = float(raw[0])
                y = float(raw[1])
                presence = float(raw[2]) if len(raw) >= 3 and raw[2] is not None else 1.0
            else:
                return None
        except (KeyError, TypeError, ValueError):
            return None
        landmarks.append(ClientPoseLandmark(x, y, presence))

    if len(landmarks) <= max(IMPORTANT_LANDMARKS.values()):
        return None
    return landmarks


def _metrics_from_pose_landmarks(
    state: LiveSessionState,
    pose_lms: list[ClientPoseLandmark],
    timestamp_ms: int | None,
    timing_ms: dict[str, float] | None = None,
    total_start: float | None = None,
) -> dict[str, Any]:
    total_start = total_start or time.perf_counter()
    timing_ms = timing_ms or {}
    now_ms = _normalize_timestamp(state, timestamp_ms)

    key_confidences = [
        pose_lms[idx].presence for idx in IMPORTANT_LANDMARKS.values() if idx < len(pose_lms)
    ]
    confidence = float(np.mean(key_confidences)) if key_confidences else 0.0

    is_clear = confidence >= MIN_CLEAR_CONFIDENCE
    if is_clear:
        state.last_clear_ms = now_ms
    if is_clear or state.last_clear_ms is None or now_ms - state.last_clear_ms > UNCLEAR_GRACE_MS:
        state.last_counter_output = state.dispatcher.update(state._extract_landmarks(pose_lms), confidence)
    count, st, angle = state.last_counter_output
    measurement = state.dispatcher.get_live_measurement(count)
    feedback = state.dispatcher.get_feedback()
    progress = state.dispatcher.get_progress()
    state_name = getattr(st, "name", None) or getattr(st, "value", str(st))
    form_name, output_feedback, form_confidence, form_probabilities, form_source = (
        _resolve_form_metrics(state, pose_lms, confidence, state_name, feedback, timing_ms)
    )
    voice = _voice_cue_for_metrics(
        state,
        count,
        state_name,
        float(angle),
        form_name,
        output_feedback,
    )
    timing_ms["total"] = round((time.perf_counter() - total_start) * 1000, 2)

    return {
        "kind": "metrics",
        "session_id": state.session_id,
        "count": measurement["value"],
        "raw_count": count,
        "measurement_type": measurement["type"],
        "measurement_label": measurement["label"],
        "hold_duration_sec": measurement.get("holdDurationSec"),
        "total_hold_time_sec": measurement.get("totalHoldTimeSec"),
        "best_hold_sec": measurement.get("bestHoldSec"),
        "completed_holds": measurement.get("completedHolds"),
        "state": state_name,
        "angle": float(angle),
        "feedback": output_feedback,
        "progress": float(progress),
        "form_name": form_name,
        "form_confidence": form_confidence,
        "form_probabilities": form_probabilities,
        "form_source": form_source,
        "confidence": confidence,
        "pose": _serialize_pose_landmarks(pose_lms) if state.include_pose else None,
        "voice": voice,
        "timing_ms": timing_ms,
    }


def process_pose_landmarks(
    state: LiveSessionState,
    pose_landmarks: Any,
    timestamp_ms: int | None = None,
    client_inference_ms: float | None = None,
) -> dict[str, Any]:
    """Run counters from client-side pose landmarks without JPEG decode or server inference."""
    total_start = time.perf_counter()
    coerce_start = time.perf_counter()
    pose_lms = _coerce_client_pose_landmarks(pose_landmarks)
    if pose_lms is None:
        return {"kind": "error", "code": WsErrorCode.BAD_FRAME, "message": "bad_pose_landmarks"}

    timing_ms = {
        "coerce": round((time.perf_counter() - coerce_start) * 1000, 2),
        "source": "client_pose",
    }
    if client_inference_ms is not None:
        timing_ms["client_infer"] = round(float(client_inference_ms), 2)

    return _metrics_from_pose_landmarks(
        state,
        pose_lms,
        timestamp_ms,
        timing_ms,
        total_start,
    )
