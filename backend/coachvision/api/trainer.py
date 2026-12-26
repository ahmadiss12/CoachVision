"""Trainer-side endpoints: invites, client roster, client session history.

Isolation model: every trainer query goes through the trainer_clients link
table, so a trainer can only ever read data for clients with an *active* link
to them. Clients accept invites; they never appear in a roster without one.
"""

import re
import secrets
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session as DbSession

from .chat import blocked_partners
from .deps import get_current_user, require_role
from .plan_access import (
    completed_session_stats,
    entitlements_for,
    has_client_capacity,
    history_cutoff,
    history_locked_message,
    is_before_cutoff,
    plan_required,
)
from .reports import build_session_breakdown
from .schemas import (
    DailyReportSessionResponse,
    InviteAcceptRequest,
    InviteAcceptResponse,
    InviteCreateRequest,
    InviteResponse,
    LiveClientSessionResponse,
    SessionResponse,
    SessionStatsResponse,
    TrainerClientResponse,
)
from ..db.models import ClientInvite, Session, TrainerClient, User
from ..db.session import get_db
from ..realtime.connection_manager import live_registry


router = APIRouter()

_now = lambda: datetime.now(timezone.utc)  # noqa: E731

# Invite codes are short enough to read out or type: 8 characters with no
# look-alikes (no 0/O, 1/I/L), stored and shown as "XXXX-XXXX".
INVITE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
INVITE_CODE_LENGTH = 8
_CODE_SEPARATORS = re.compile(r"[\s\-\u2010-\u2015\u2212]+")

INVITE_NOT_FOUND = "That code doesn't match any invite. Check it with your coach and try again."
INVITE_EXPIRED = "This code has expired. Ask your coach for a new one."
INVITE_REVOKED = "Your coach cancelled this code. Ask them for a new one."
INVITE_USED = "This code has already been used. Ask your coach for a new one."


def generate_invite_code() -> str:
    raw = "".join(secrets.choice(INVITE_ALPHABET) for _ in range(INVITE_CODE_LENGTH))
    return f"{raw[:4]}-{raw[4:]}"


def normalize_invite_code(typed: str) -> str | None:
    """"k7qf 4mz2" -> "K7QF-4MZ2". None when it can't be a short code."""
    compact = _CODE_SEPARATORS.sub("", typed or "").upper()
    if len(compact) != INVITE_CODE_LENGTH or any(ch not in INVITE_ALPHABET for ch in compact):
        return None
    return f"{compact[:4]}-{compact[4:]}"


def _new_unique_code(db: DbSession) -> str:
    for _ in range(20):
        code = generate_invite_code()
        if db.scalar(select(ClientInvite.id).where(ClientInvite.token == code)) is None:
            return code
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Could not make a new code just now. Please try again.",
    )


def _find_invite(db: DbSession, typed: str) -> ClientInvite | None:
    # Older long tokens are matched exactly as typed; new codes loosely.
    exact = (typed or "").strip()
    invite = db.scalar(select(ClientInvite).where(ClientInvite.token == exact).with_for_update()) if exact else None
    if invite is not None:
        return invite
    code = normalize_invite_code(typed)
    if code is None:
        return None
    return db.scalar(select(ClientInvite).where(ClientInvite.token == code).with_for_update())


def _round_half_up(value: float) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def client_activity(db: DbSession, client_ids: list[UUID]) -> dict[UUID, dict]:
    """lastWorkoutAt, workoutsLast7Days and avgFormScore7d per client.

    Counts completed workouts only. The average uses scored workouts (score
    above 0) from the last 7 days, rounded half up; None when there are none.
    """
    out = {
        cid: {"last_workout_at": None, "workouts_last_7_days": 0, "avg_form_score_7d": None}
        for cid in client_ids
    }
    if not client_ids:
        return out
    since = _now() - timedelta(days=7)
    scores: dict[UUID, list[float]] = {cid: [] for cid in client_ids}
    rows = db.execute(
        select(Session.user_id, Session.ended_at, Session.created_at, Session.avg_form_score).where(
            Session.user_id.in_(client_ids), Session.status == "completed"
        )
    ).all()
    for user_id, ended_at, created_at, score in rows:
        when = ended_at or created_at
        if when is None:
            continue
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        entry = out[user_id]
        if entry["last_workout_at"] is None or when > entry["last_workout_at"]:
            entry["last_workout_at"] = when
        if when >= since:
            entry["workouts_last_7_days"] += 1
            if score is not None and float(score) > 0:
                scores[user_id].append(float(score))
    for cid, values in scores.items():
        if values:
            out[cid]["avg_form_score_7d"] = _round_half_up(sum(values) / len(values))
    return out


def _client_limit_message(limit: int | None) -> str:
    return f"Your plan allows {limit} active clients. Upgrade to add more."


def _get_active_link(db: DbSession, trainer_id: UUID, client_id: UUID) -> TrainerClient | None:
    return db.scalar(
        select(TrainerClient).where(
            TrainerClient.trainer_id == trainer_id,
            TrainerClient.client_id == client_id,
            TrainerClient.status == "active",
        )
    )


@router.post(
    "/trainer/invites",
    response_model=InviteResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_invite(
    payload: InviteCreateRequest,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> InviteResponse:
    if not has_client_capacity(db, trainer):
        raise plan_required(_client_limit_message(entitlements_for(trainer).definition.max_clients))

    invite = ClientInvite(
        trainer_id=trainer.id,
        token=_new_unique_code(db),
        email=payload.email.lower().strip() if payload.email else None,
        expires_at=_now() + timedelta(days=payload.expires_in_days),
    )
    db.add(invite)
    db.commit()
    db.refresh(invite)
    return InviteResponse.model_validate(invite)


@router.get("/trainer/invites", response_model=list[InviteResponse])
def list_invites(
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> list[InviteResponse]:
    rows = db.scalars(
        select(ClientInvite)
        .where(ClientInvite.trainer_id == trainer.id)
        .order_by(ClientInvite.created_at.desc())
    ).all()
    return [InviteResponse.model_validate(row) for row in rows]


@router.delete("/trainer/invites/{invite_id}", response_model=InviteResponse)
def revoke_invite(
    invite_id: UUID,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> InviteResponse:
    invite = db.get(ClientInvite, invite_id)
    if not invite or invite.trainer_id != trainer.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Invite not found")
    if invite.status != "pending":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Invite is {invite.status}, only pending invites can be revoked",
        )
    invite.status = "revoked"
    db.commit()
    db.refresh(invite)
    return InviteResponse.model_validate(invite)


@router.post("/invites/accept", response_model=InviteAcceptResponse)
def accept_invite(
    payload: InviteAcceptRequest,
    db: DbSession = Depends(get_db),
    client: User = Depends(require_role("client")),
) -> InviteAcceptResponse:
    if not payload.sharing_accepted:
        raise HTTPException(status_code=422, detail="Confirm what your coach can see before connecting.")
    invite = _find_invite(db, payload.token)
    if invite is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=INVITE_NOT_FOUND)
    if invite.status == "accepted":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=INVITE_USED)
    if invite.status == "revoked":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=INVITE_REVOKED)
    if invite.status == "expired":
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=INVITE_EXPIRED)

    expires_at = invite.expires_at
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    if expires_at < _now():
        invite.status = "expired"
        db.commit()
        raise HTTPException(status_code=status.HTTP_410_GONE, detail=INVITE_EXPIRED)

    if invite.email and invite.email != client.email:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This code was made for a different email address. Ask your coach to check it.",
        )

    link = db.scalar(
        select(TrainerClient).with_for_update().where(
            TrainerClient.trainer_id == invite.trainer_id,
            TrainerClient.client_id == client.id,
        )
    )
    trainer = db.get(User, invite.trainer_id)
    is_new_client = link is None or link.status != "active"
    if is_new_client and trainer is not None and not has_client_capacity(db, trainer):
        # The invite stays pending, so it works once the trainer has room.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This trainer cannot take on more clients right now",
        )
    if db.scalar(select(User.id).where(
        User.id == invite.trainer_id,
        User.role == "trainer",
        User.id.not_in(blocked_partners(client.id)),
    )) is None:
        raise HTTPException(status_code=404, detail=INVITE_NOT_FOUND)
    if link is None:
        link = TrainerClient(trainer_id=invite.trainer_id, client_id=client.id, status="active")
        db.add(link)
    else:
        link.status = "active"
        link.ended_at = None

    invite.status = "accepted"
    invite.accepted_by = client.id
    invite.accepted_at = _now()
    db.commit()

    return InviteAcceptResponse(
        trainer_id=invite.trainer_id,
        trainer_name=trainer.display_name if trainer else "",
        status="active",
    )


@router.get("/trainer/clients/live", response_model=list[LiveClientSessionResponse])
def live_client_sessions(
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> list[LiveClientSessionResponse]:
    """Which of my linked clients are in a live workout right now.

    Empty for plans without live monitoring, so dashboards that poll this
    simply show no live badge.
    """
    if not entitlements_for(trainer).has_feature("live_monitoring"):
        return []

    rows = db.execute(
        select(TrainerClient, User)
        .join(User, User.id == TrainerClient.client_id)
        .where(
            TrainerClient.trainer_id == trainer.id,
            TrainerClient.status == "active",
        )
    ).all()
    clients_by_id = {str(link.client_id): (link.client_id, user) for link, user in rows}

    out: list[LiveClientSessionResponse] = []
    for info in live_registry.sessions_for_users(set(clients_by_id)):
        client_id, user = clients_by_id[info.user_id]
        out.append(
            LiveClientSessionResponse(
                session_id=info.session_id,
                client_id=client_id,
                client_name=user.display_name,
                exercise_id=info.exercise_id,
                started_at=datetime.fromtimestamp(info.started_at, tz=timezone.utc),
            )
        )
    return out


@router.get("/trainer/clients", response_model=list[TrainerClientResponse])
def list_clients(
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> list[TrainerClientResponse]:
    rows = db.execute(
        select(TrainerClient, User)
        .join(User, User.id == TrainerClient.client_id)
        .where(
            TrainerClient.trainer_id == trainer.id,
            TrainerClient.status == "active",
        )
        .order_by(TrainerClient.created_at.desc())
    ).all()
    activity = client_activity(db, [link.client_id for link, _ in rows])
    return [
        TrainerClientResponse(
            client_id=link.client_id,
            display_name=user.display_name,
            email=user.email,
            status=link.status,
            linked_at=link.created_at,
            **activity[link.client_id],
        )
        for link, user in rows
    ]


@router.get("/trainer/clients/{client_id}/sessions", response_model=list[SessionResponse])
def client_sessions(
    client_id: UUID,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> list[SessionResponse]:
    if _get_active_link(db, trainer.id, client_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Client not found")
    query = select(Session).where(Session.user_id == client_id, Session.status == "completed")
    # What a trainer sees follows the trainer's plan, not the client's.
    cutoff = history_cutoff(entitlements_for(trainer))
    if cutoff is not None:
        query = query.where(Session.ended_at >= cutoff)
    rows = db.scalars(
        query.order_by(Session.ended_at.desc(), Session.created_at.desc())
    ).all()
    return [SessionResponse.model_validate(row) for row in rows]


@router.get("/trainer/clients/{client_id}/sessions/stats", response_model=SessionStatsResponse)
def client_session_stats(
    client_id: UUID,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> SessionStatsResponse:
    """A client's completed-workout totals, windowed by the trainer's plan."""
    if _get_active_link(db, trainer.id, client_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Client not found")
    return completed_session_stats(db, client_id, entitlements_for(trainer))


@router.get(
    "/trainer/clients/{client_id}/sessions/{session_id}",
    response_model=DailyReportSessionResponse,
)
def client_session_detail(
    client_id: UUID,
    session_id: UUID,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> DailyReportSessionResponse:
    """Full coaching breakdown of one client session.

    Same shape as the client's own daily report entries: targets vs actual,
    volume load, the generated form review (top errors + action items), and
    aggregated per-rep quality stats (ROM, tempo, depth).
    """
    if _get_active_link(db, trainer.id, client_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Client not found")

    session = db.get(Session, session_id)
    if not session or session.user_id != client_id or session.status != "completed":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found")

    # What a trainer sees follows the trainer's plan, not the client's.
    entitlements = entitlements_for(trainer)
    if is_before_cutoff(session.ended_at, history_cutoff(entitlements)):
        raise plan_required(history_locked_message(entitlements))
    full_detail = entitlements.has_feature("full_client_session_detail")
    return build_session_breakdown(db, session, full_detail=full_detail)


@router.delete("/trainer/clients/{client_id}", status_code=status.HTTP_204_NO_CONTENT)
async def end_client_link(
    client_id: UUID,
    db: DbSession = Depends(get_db),
    trainer: User = Depends(require_role("trainer")),
) -> None:
    link = _get_active_link(db, trainer.id, client_id)
    if link is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Client not found")
    link.status = "ended"
    link.ended_at = _now()
    viewer = str(trainer.id)
    db.commit()
    await live_registry.revoke_observers(viewer, str(client_id))


@router.delete("/me/trainers/{trainer_id}", status_code=status.HTTP_204_NO_CONTENT)
async def unlink_trainer(
    trainer_id: UUID,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    client_id = current_user.id
    link = _get_active_link(db, trainer_id, client_id)
    if link is None:
        raise HTTPException(status_code=404, detail="Trainer not found")
    link.status = "ended"
    link.ended_at = _now()
    db.commit()
    await live_registry.revoke_observers(str(trainer_id), str(client_id))


@router.get("/me/trainers", response_model=list[TrainerClientResponse])
def my_trainers(
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[TrainerClientResponse]:
    """Client-side view: which trainers currently coach me."""
    rows = db.execute(
        select(TrainerClient, User)
        .join(User, User.id == TrainerClient.trainer_id)
        .where(
            TrainerClient.client_id == current_user.id,
            TrainerClient.status == "active",
        )
        .order_by(TrainerClient.created_at.desc())
    ).all()
    return [
        TrainerClientResponse(
            client_id=link.trainer_id,
            display_name=user.display_name,
            email=user.email,
            status=link.status,
            linked_at=link.created_at,
        )
        for link, user in rows
    ]
