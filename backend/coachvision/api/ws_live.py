"""WebSocket live workout channel (v1 contract aligned with mobile team)."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import orjson
from fastapi import APIRouter, Depends, Query, WebSocket, WebSocketDisconnect
from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from coachvision.ai.counters.dispatcher import CONFIG_PRESETS, ExerciseType
from coachvision.ai.squat_form_classifier import get_squat_form_classifier
from coachvision.api.plan_access import (
    entitlements_for,
    exercise_access,
    exercise_locked_message,
)
from coachvision.core.security import decode_token
from coachvision.db.models import Session as WorkoutSession, TrainerClient, User
from coachvision.db.session import get_db
from coachvision.realtime.connection_manager import live_registry
from coachvision.realtime.contract import SCHEMA_VERSION, WsErrorCode
from coachvision.realtime.pipeline import (
    LiveSessionState,
    process_jpeg_frame,
    process_pose_landmarks,
)
from coachvision.services.ws_persistence import (
    abort_active_workout,
    finalize_completed_workout,
    load_or_create_workout_for_ws_start,
    normalize_exercise_id,
)

router = APIRouter()


def _j(payload: dict[str, Any]) -> dict[str, Any]:
    return {"schemaVersion": SCHEMA_VERSION, **payload}


async def _send_metrics(websocket: WebSocket, metrics: dict[str, Any]) -> None:
    # Mobile and trainer clients expect a JSON text frame, not binary data.
    payload = orjson.dumps(metrics, option=orjson.OPT_SERIALIZE_NUMPY)
    await websocket.send_text(payload.decode())


async def _send_error(
    websocket: WebSocket,
    session_id: str | None,
    message: str,
    code: str,
) -> None:
    await websocket.send_json(
        _j({"type": "error", "sessionId": session_id, "message": message, "code": code})
    )


def _metrics_message(result: dict[str, Any]) -> dict[str, Any]:
    return _j(
        {
            "type": "metrics",
            "sessionId": result["session_id"],
            "count": result["count"],
            "rawCount": result.get("raw_count"),
            "measurementType": result.get("measurement_type"),
            "measurementLabel": result.get("measurement_label"),
            "holdDurationSec": result.get("hold_duration_sec"),
            "totalHoldTimeSec": result.get("total_hold_time_sec"),
            "bestHoldSec": result.get("best_hold_sec"),
            "completedHolds": result.get("completed_holds"),
            "state": result["state"],
            "angle": result["angle"],
            "feedback": result["feedback"],
            "progress": result["progress"],
            "formName": result["form_name"],
            "formConfidence": result.get("form_confidence"),
            "formProbabilities": result.get("form_probabilities"),
            "formSource": result.get("form_source"),
            "confidence": result["confidence"],
            "pose": result.get("pose"),
            "voice": result.get("voice"),
            "serverTimingMs": result.get("timing_ms"),
        }
    )


def _optional_bounded_float(value: Any, *, min_value: float, max_value: float) -> float | None:
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed != parsed or parsed in (float("inf"), float("-inf")):  # noqa: PLR0124
        return None
    return max(min_value, min(max_value, parsed))


def _first_value(payload: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    return None


def _authenticate(token: str) -> UUID:
    """Decode the access token and return the user id; raises on any problem."""
    payload = decode_token(token)
    if payload.get("token_type") != "access":
        raise ValueError("Invalid token type")
    return UUID(str(payload["sub"]))


@router.websocket("/ws/live")
async def websocket_live(
    websocket: WebSocket,
    token: str = Query(..., description="JWT access token"),
    db: DbSession = Depends(get_db),
) -> None:
    await websocket.accept()

    session_state: LiveSessionState | None = None
    active_id: UUID | None = None
    # Whether the workout's owner gets every squat fault probability or only
    # the top fault (formName). Decided at start so a set is never cut short.
    full_form_breakdown = True

    def _for_owner(metrics: dict[str, Any]) -> dict[str, Any]:
        if full_form_breakdown:
            return metrics
        return {**metrics, "formProbabilities": None}

    try:
        try:
            user_uuid = _authenticate(token)
        except Exception as exc:  # noqa: BLE001
            await _send_error(websocket, None, str(exc), WsErrorCode.INVALID_TOKEN)
            await websocket.close(code=4401)
            return

        while True:
            raw = await websocket.receive_text()
            try:
                msg: dict[str, Any] = orjson.loads(raw)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                await _send_error(
                    websocket,
                    session_state.session_id if session_state else None,
                    "invalid_json",
                    WsErrorCode.BAD_MESSAGE,
                )
                continue

            mtype = msg.get("type")

            if mtype == "start":
                if session_state is not None:
                    await _send_error(
                        websocket,
                        session_state.session_id,
                        "session_already_active",
                        WsErrorCode.ALREADY_ACTIVE,
                    )
                    continue

                exercise_name = str(msg.get("exerciseName", "squat")).strip()
                difficulty = str(msg.get("difficulty", "intermediate")).strip().lower()
                target_sets = int(msg.get("targetSets", 1))
                target_reps = int(msg.get("targetReps", 1))
                readiness_context = msg.get("readinessContext")
                if not isinstance(readiness_context, dict):
                    readiness_context = {}
                load_value = _first_value(msg, "externalLoadKg", "external_load_kg", "loadKg")
                if load_value is None:
                    load_value = _first_value(
                        readiness_context,
                        "externalLoadKg",
                        "external_load_kg",
                        "loadKg",
                    )
                body_weight_value = _first_value(msg, "bodyWeightKg", "body_weight_kg")
                if body_weight_value is None:
                    body_weight_value = _first_value(
                        readiness_context,
                        "bodyWeightKg",
                        "body_weight_kg",
                    )
                external_load_kg = _optional_bounded_float(
                    load_value,
                    min_value=0,
                    max_value=300,
                )
                body_weight_kg = _optional_bounded_float(
                    body_weight_value,
                    min_value=20,
                    max_value=400,
                )
                rest_sid = msg.get("sessionId")
                rest_uuid: UUID | None = None
                if rest_sid is not None:
                    try:
                        rest_uuid = UUID(str(rest_sid))
                    except (ValueError, TypeError):
                        await _send_error(
                            websocket, None, "invalid_sessionId", WsErrorCode.BAD_MESSAGE
                        )
                        continue

                try:
                    ExerciseType.from_string(exercise_name)
                except ValueError as exc:
                    await _send_error(
                        websocket, None, str(exc), WsErrorCode.UNSUPPORTED_EXERCISE
                    )
                    continue

                if difficulty not in CONFIG_PRESETS:
                    await _send_error(
                        websocket,
                        None,
                        f"Invalid difficulty: {difficulty}",
                        WsErrorCode.BAD_DIFFICULTY,
                    )
                    continue

                exercise_id = normalize_exercise_id(exercise_name)
                user = db.get(User, user_uuid)
                if user is None:
                    db.rollback()
                    await _send_error(websocket, None, "user_not_found", WsErrorCode.INVALID_TOKEN)
                    continue
                access = exercise_access(db, user, exercise_id)
                if not access.allowed:
                    db.rollback()
                    await _send_error(
                        websocket,
                        None,
                        exercise_locked_message(exercise_id),
                        WsErrorCode.PLAN_REQUIRED,
                    )
                    continue
                if not access.weighted:
                    external_load_kg = None
                full_form_breakdown = entitlements_for(user).has_feature("full_form_breakdown")

                workout_id, err = load_or_create_workout_for_ws_start(
                    db,
                    user_id=user_uuid,
                    exercise_name=exercise_name,
                    difficulty=difficulty,
                    rest_session_id=rest_uuid,
                    target_sets=target_sets,
                    target_reps=target_reps,
                    external_load_kg=external_load_kg,
                    body_weight_kg=body_weight_kg,
                )
                if err or workout_id is None:
                    db.rollback()
                    await _send_error(
                        websocket, None, err or "start_failed", err or WsErrorCode.START_FAILED
                    )
                    continue

                active_id = workout_id
                try:
                    session_state = LiveSessionState(
                        session_id=str(workout_id),
                        exercise_name=exercise_id,
                        difficulty=difficulty,
                        include_pose=bool(msg.get("includePose", False)),
                        pose_fps=msg.get("poseFps") if msg.get("poseFps") in (15, 20) else None,
                    )
                except ValueError as exc:
                    abort_active_workout(db, workout_id)
                    active_id = None
                    await _send_error(
                        websocket, str(workout_id), str(exc), WsErrorCode.UNSUPPORTED_EXERCISE
                    )
                    continue
                # The first model load can take hundreds of milliseconds. Keep it
                # off the event loop and finish before the phone starts streaming.
                if exercise_id == "squat":
                    await asyncio.to_thread(get_squat_form_classifier().warm_up)
                live_registry.register_session(str(workout_id), str(user_uuid), exercise_id)
                await websocket.send_json(_j({"type": "started", "sessionId": str(workout_id)}))
                continue

            if session_state is None:
                await _send_error(websocket, None, "send_start_first", WsErrorCode.NO_SESSION)
                continue

            if msg.get("sessionId") != session_state.session_id and mtype in (
                "pose",
                "frame",
                "reset",
                "end",
            ):
                await _send_error(
                    websocket, session_state.session_id, "session_mismatch", WsErrorCode.NO_SESSION
                )
                continue

            if mtype == "pose":
                timestamp_ms = msg.get("timestampMs")
                if not isinstance(timestamp_ms, int):
                    timestamp_ms = None

                client_inference_ms = msg.get("clientInferenceMs")
                if not isinstance(client_inference_ms, (int, float)):
                    client_inference_ms = None

                landmarks = msg.get("landmarks")
                # The normal 33-point mobile packet has bounded work. Avoid a
                # thread handoff per frame, but yield between buffered messages.
                # Keep unusual payloads and JPEG inference on worker threads.
                args = (session_state, landmarks, timestamp_ms, client_inference_ms)
                if isinstance(landmarks, list) and len(landmarks) == 33 and len(raw) <= 8192:
                    await asyncio.sleep(0)
                    result = process_pose_landmarks(*args)
                else:
                    result = await asyncio.to_thread(process_pose_landmarks, *args)

                if result["kind"] == "error":
                    await _send_error(
                        websocket, session_state.session_id, result["message"], result["code"]
                    )
                    continue

                metrics = _metrics_message(result)
                await _send_metrics(websocket, _for_owner(metrics))
                # Observers are trainers whose own plan covers the full view.
                await live_registry.broadcast(session_state.session_id, metrics)
                continue

            if mtype == "frame":
                timestamp_ms = msg.get("timestampMs")
                if not isinstance(timestamp_ms, int):
                    timestamp_ms = None

                b64 = msg.get("imageJpegBase64")
                if not b64 or not isinstance(b64, str):
                    await _send_error(
                        websocket,
                        session_state.session_id,
                        "missing_imageJpegBase64",
                        WsErrorCode.BAD_MESSAGE,
                    )
                    continue
                result = await asyncio.to_thread(
                    process_jpeg_frame,
                    session_state,
                    b64,
                    timestamp_ms,
                )

                if result["kind"] == "error":
                    await _send_error(
                        websocket, session_state.session_id, result["message"], result["code"]
                    )
                    continue

                if result["kind"] == "no_pose":
                    await websocket.send_json(
                        _j(
                            {
                                "type": "noPose",
                                "sessionId": result["session_id"],
                                "serverTimingMs": result.get("timing_ms"),
                            }
                        )
                    )
                    continue

                metrics = _metrics_message(result)
                await _send_metrics(websocket, _for_owner(metrics))
                # Observers are trainers whose own plan covers the full view.
                await live_registry.broadcast(session_state.session_id, metrics)
                continue

            if mtype == "reset":
                session_state.reset_counters()
                await websocket.send_json(
                    _j({"type": "resetAck", "sessionId": session_state.session_id})
                )
                continue

            if mtype == "end":
                summary = session_state.dispatcher.export_session_data()
                wid = UUID(session_state.session_id)
                row = db.get(WorkoutSession, wid)
                if row is not None:
                    finalize_completed_workout(db, row, summary)
                else:
                    db.rollback()
                ended_message = _j(
                    {
                        "type": "ended",
                        "sessionId": session_state.session_id,
                        "summary": summary,
                    }
                )
                await websocket.send_json(ended_message)
                await live_registry.broadcast(session_state.session_id, ended_message)
                live_registry.unregister_session(session_state.session_id)
                session_state = None
                active_id = None
                continue

            await _send_error(
                websocket,
                session_state.session_id,
                f"unknown_type:{mtype}",
                WsErrorCode.BAD_MESSAGE,
            )

    except WebSocketDisconnect:
        pass
    finally:
        if session_state is not None:
            # Client disconnected mid-workout: tell observers and clean up.
            await live_registry.broadcast(
                session_state.session_id,
                _j({"type": "ended", "sessionId": session_state.session_id, "summary": None}),
            )
            live_registry.unregister_session(session_state.session_id)
        abort_active_workout(db, active_id)


@router.websocket("/ws/observe/{session_id}")
async def websocket_observe(
    websocket: WebSocket,
    session_id: str,
    token: str = Query(..., description="JWT access token of a trainer or admin"),
    db: DbSession = Depends(get_db),
) -> None:
    """Read-only mirror of a client's live workout for their trainer.

    Access rules: the caller must hold a valid access token for a trainer
    (with an active link to the session's owner) or an admin, and the
    session must currently be live. Observers only receive; any message
    they send is ignored (used as keep-alive).
    """
    await websocket.accept()

    try:
        payload = decode_token(token)
        if payload.get("token_type") != "access":
            raise ValueError("Invalid token type")
        viewer_id = UUID(str(payload["sub"]))
    except Exception:  # noqa: BLE001
        await _send_error(websocket, session_id, "Invalid token", WsErrorCode.INVALID_TOKEN)
        await websocket.close(code=4401)
        return

    viewer = db.get(User, viewer_id)
    if viewer is None or viewer.role not in ("trainer", "admin"):
        await _send_error(websocket, session_id, "Trainer or admin required", WsErrorCode.INVALID_TOKEN)
        await websocket.close(code=4403)
        return

    if not entitlements_for(viewer).has_feature("live_monitoring"):
        await _send_error(
            websocket,
            session_id,
            "Live monitoring requires the pro plan",
            WsErrorCode.PLAN_REQUIRED,
        )
        await websocket.close(code=4402)
        return

    info = live_registry.get_session(session_id)
    if info is None:
        await _send_error(websocket, session_id, "Session is not live", "NOT_LIVE")
        await websocket.close(code=4404)
        return

    if viewer.role == "trainer":
        link = db.scalar(
            select(TrainerClient).where(
                TrainerClient.trainer_id == viewer.id,
                TrainerClient.client_id == UUID(info.user_id),
                TrainerClient.status == "active",
            )
        )
        if link is None:
            await _send_error(websocket, session_id, "Session is not live", "NOT_LIVE")
            await websocket.close(code=4404)
            return

    # Authorization is complete. Release the read transaction while observing.
    db.rollback()
    live_registry.add_observer(session_id, websocket)
    await websocket.send_json(
        _j(
            {
                "type": "observing",
                "sessionId": session_id,
                "exerciseId": info.exercise_id,
                "startedAt": info.started_at,
            }
        )
    )
    try:
        while True:
            # Observers are receive-only; incoming frames are keep-alives.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        live_registry.remove_observer(session_id, websocket)
