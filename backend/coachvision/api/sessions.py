"""Workout session lifecycle endpoints."""

from datetime import datetime, timezone
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from .deps import get_current_user
from .plan_access import (
    completed_session_stats,
    entitlements_for,
    exercise_access,
    history_cutoff,
    history_locked_message,
    is_before_cutoff,
    plan_required,
    require_exercise_access,
    trim_feedback,
)
from .reports import build_session_breakdown
from .schemas import (
    CreateSessionRequest,
    DailyReportSessionResponse,
    EndSessionRequest,
    SessionFeedbackResponse,
    SessionResponse,
    SessionStatsResponse,
)
from ..db.models import Exercise, ProgramAssignment, Session, SessionFeedback, User
from ..db.session import get_db
from ..services.ws_persistence import workout_duration_seconds

router = APIRouter(prefix="/sessions")


def _require_within_history(session: Session, user: User) -> None:
    """Completed sessions older than the plan's history window are locked, not gone."""
    entitlements = entitlements_for(user)
    if session.status == "completed" and is_before_cutoff(
        session.ended_at, history_cutoff(entitlements)
    ):
        raise plan_required(history_locked_message(entitlements))


@router.post("", response_model=SessionResponse)
def create_session(
    payload: CreateSessionRequest,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionResponse:
    exercise = db.get(Exercise, payload.exercise_id)
    if not exercise:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Exercise not found")
    access = require_exercise_access(db, current_user, exercise.id)

    # Link the workout to the client's plan when it was started from Today's
    # plan; a stale/foreign assignment id is ignored rather than blocking the
    # workout.
    assignment_id = None
    if payload.assignment_id is not None:
        assignment = db.get(ProgramAssignment, payload.assignment_id)
        if (
            assignment is not None
            and assignment.client_id == current_user.id
            and assignment.status == "active"
        ):
            assignment_id = assignment.id

    session = Session(
        user_id=current_user.id,
        exercise_id=payload.exercise_id,
        assignment_id=assignment_id,
        difficulty=payload.difficulty,
        status="planned",
        target_sets=payload.target_sets,
        target_reps=payload.target_reps,
        external_load_kg=payload.external_load_kg if access.weighted else None,
        body_weight_kg=payload.body_weight_kg,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return SessionResponse.model_validate(session)


@router.get("", response_model=list[SessionResponse])
def list_sessions(
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[SessionResponse]:
    query = select(Session).where(
        Session.user_id == current_user.id, Session.status == "completed"
    )
    cutoff = history_cutoff(entitlements_for(current_user))
    if cutoff is not None:
        query = query.where(Session.ended_at >= cutoff)
    rows = db.scalars(
        query.order_by(Session.ended_at.desc(), Session.created_at.desc())
    ).all()
    return [SessionResponse.model_validate(row) for row in rows]


@router.get("/stats", response_model=SessionStatsResponse)
def session_stats(
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionStatsResponse:
    """Completed-workout totals, including sessions outside the history window."""
    return completed_session_stats(db, current_user.id, entitlements_for(current_user))


@router.get("/{session_id}", response_model=SessionResponse)
def get_session(
    session_id: UUID,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionResponse:
    session = db.get(Session, session_id)
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    _require_within_history(session, current_user)
    return SessionResponse.model_validate(session)


@router.get("/{session_id}/breakdown", response_model=DailyReportSessionResponse)
def get_session_breakdown(
    session_id: UUID,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DailyReportSessionResponse:
    """The athlete's own view of a finished workout: the same breakdown a coach sees,
    limited like the session feedback by the athlete's own plan."""
    session = db.get(Session, session_id)
    if not session or session.user_id != current_user.id or session.status != "completed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    _require_within_history(session, current_user)
    full_detail = entitlements_for(current_user).has_feature("full_session_review")
    return build_session_breakdown(db, session, full_detail=full_detail)


@router.get("/{session_id}/feedback", response_model=SessionFeedbackResponse)
def get_session_feedback(
    session_id: UUID,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionFeedbackResponse:
    session = db.get(Session, session_id)
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    _require_within_history(session, current_user)
    row = db.scalars(
        select(SessionFeedback).where(
            SessionFeedback.session_id == session_id,
            SessionFeedback.user_id == current_user.id,
        )
    ).first()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session feedback not found",
        )
    feedback = SessionFeedbackResponse.model_validate(row)
    if not entitlements_for(current_user).has_feature("full_session_review"):
        feedback = trim_feedback(feedback)
    return feedback


@router.post("/{session_id}/start", response_model=SessionResponse)
def start_session(
    session_id: UUID,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionResponse:
    session = db.get(Session, session_id)
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    session.status = "active"
    if not session.started_at:
        session.started_at = datetime.now(timezone.utc)
    session.updated_at = datetime.now(timezone.utc)
    db.add(session)
    db.commit()
    db.refresh(session)
    return SessionResponse.model_validate(session)


@router.post("/{session_id}/end", response_model=SessionResponse)
def end_session(
    session_id: UUID,
    payload: EndSessionRequest | None = None,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> SessionResponse:
    session = db.get(Session, session_id)
    if not session or session.user_id != current_user.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")
    if session.status == "completed":
        from ..services.session_feedback_generator import ensure_session_feedback_for_completed_workout

        ensure_session_feedback_for_completed_workout(db, session)
        db.commit()
        db.refresh(session)
        return SessionResponse.model_validate(session)

    session.status = "completed"
    now_utc = datetime.now(timezone.utc)
    session.ended_at = now_utc
    if session.started_at:
        session.duration_seconds = workout_duration_seconds(session.started_at, now_utc)
    if payload is not None and payload.total_reps is not None:
        session.total_reps = payload.total_reps
    if payload is not None and payload.avg_form_score is not None:
        session.avg_form_score = payload.avg_form_score
    if (
        payload is not None
        and payload.external_load_kg is not None
        and exercise_access(db, current_user, session.exercise_id).weighted
    ):
        session.external_load_kg = payload.external_load_kg
    if payload is not None and payload.body_weight_kg is not None:
        session.body_weight_kg = payload.body_weight_kg
    session.updated_at = now_utc
    db.add(session)
    from ..services.session_feedback_generator import ensure_session_feedback_for_completed_workout

    ensure_session_feedback_for_completed_workout(db, session)
    db.commit()
    db.refresh(session)
    from ..services.fatigue_post_session import run_after_completed_session

    run_after_completed_session(db, session.id)
    return SessionResponse.model_validate(session)

