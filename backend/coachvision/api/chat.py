"""Trainer-client chat: REST history/sending + WebSocket live delivery.

Design (deliberately SignalR-like, on plain WebSockets):
- Sending goes through REST so every message is persisted before delivery.
- Each user may keep a /ws/chat socket open; new messages are pushed to the
  recipient's sockets (and the sender's other devices) instantly.
- Conversations exist only along active trainer_clients links — the same
  isolation rule as every other trainer/client feature.
"""

import re
import unicodedata
from datetime import datetime, timezone
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session as DbSession

from .ws_auth import receive_access_token

from .deps import get_current_user
from .schemas import ChatMessageResponse, ChatSendRequest, ConversationResponse
from ..db.models import ChatBlock, ChatMessage, ChatReport, TrainerClient, User
from ..db.session import get_db
from ..realtime.connection_manager import chat_registry, live_registry

router = APIRouter()


class ReportRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message_id: UUID = Field(alias="messageId")
    reason: str = Field(min_length=1, max_length=500)


def blocked_partners(user_id: UUID):
    return select(ChatBlock.blocked_id).where(ChatBlock.blocker_id == user_id).union(
        select(ChatBlock.blocker_id).where(ChatBlock.blocked_id == user_id)
    )


def _link_query(user_a: UUID, user_b: UUID):
    return select(TrainerClient).where(
        or_(
            (TrainerClient.trainer_id == user_a) & (TrainerClient.client_id == user_b),
            (TrainerClient.trainer_id == user_b) & (TrainerClient.client_id == user_a),
        )
    )


def _has_active_link(db: DbSession, user_a: UUID, user_b: UUID) -> bool:
    link = db.scalar(_link_query(user_a, user_b).where(
        TrainerClient.status == "active"
    ).with_for_update())
    if link is None:
        return False
    eligible = db.scalar(
        select(func.count(User.id)).where(
            User.id.in_([user_a, user_b]),
            User.id.not_in(blocked_partners(user_a)),
            User.chat_banned.is_(False),
        )
    )
    return eligible == 2


def _partners_for(db: DbSession, user: User) -> list[User]:
    """Everyone this user can chat with: active links in either direction."""
    if user.chat_banned:
        return []
    partner_ids = set(
        db.scalars(
            select(TrainerClient.client_id).where(
                TrainerClient.trainer_id == user.id, TrainerClient.status == "active"
            )
        ).all()
    ) | set(
        db.scalars(
            select(TrainerClient.trainer_id).where(
                TrainerClient.client_id == user.id, TrainerClient.status == "active"
            )
        ).all()
    )
    if not partner_ids:
        return []
    return list(db.scalars(select(User).where(
        User.id.in_(partner_ids), User.id.not_in(blocked_partners(user.id)), User.chat_banned.is_(False)
    )).all())


@router.get("/chat/conversations", response_model=list[ConversationResponse])
def list_conversations(
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ConversationResponse]:
    partners = _partners_for(db, current_user)
    out: list[ConversationResponse] = []
    for partner in partners:
        last = db.scalars(
            select(ChatMessage).where(ChatMessage.removed_at.is_(None))
            .where(
                or_(
                    (ChatMessage.sender_id == current_user.id)
                    & (ChatMessage.recipient_id == partner.id),
                    (ChatMessage.sender_id == partner.id)
                    & (ChatMessage.recipient_id == current_user.id),
                )
            )
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        ).first()
        unread = db.scalar(
            select(func.count(ChatMessage.id)).where(
                ChatMessage.sender_id == partner.id,
                ChatMessage.recipient_id == current_user.id,
                ChatMessage.read_at.is_(None),
                ChatMessage.removed_at.is_(None),
            )
        )
        out.append(
            ConversationResponse(
                partner_id=partner.id,
                partner_name=partner.display_name,
                partner_role=partner.role,
                last_message=last.body if last else None,
                last_at=last.created_at if last else None,
                unread_count=int(unread or 0),
            )
        )
    out.sort(key=lambda c: (c.last_at is not None, c.last_at), reverse=True)
    return out


@router.get("/chat/unread-count")
def unread_count(
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> dict[str, int]:
    partners = [partner.id for partner in _partners_for(db, current_user)]
    total = db.scalar(
        select(func.count(ChatMessage.id)).where(
            ChatMessage.recipient_id == current_user.id,
            ChatMessage.sender_id.in_(partners),
            ChatMessage.read_at.is_(None),
            ChatMessage.removed_at.is_(None),
        )
    )
    return {"unread": int(total or 0)}


@router.get("/chat/{partner_id}/messages", response_model=list[ChatMessageResponse])
def get_messages(
    partner_id: UUID,
    limit: int = 50,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[ChatMessageResponse]:
    if not _has_active_link(db, current_user.id, partner_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    rows = db.scalars(
        select(ChatMessage).where(ChatMessage.removed_at.is_(None))
        .where(
            or_(
                (ChatMessage.sender_id == current_user.id)
                & (ChatMessage.recipient_id == partner_id),
                (ChatMessage.sender_id == partner_id)
                & (ChatMessage.recipient_id == current_user.id),
            )
        )
        .order_by(ChatMessage.created_at.desc())
        .limit(max(1, min(limit, 200)))
    ).all()

    # Opening the conversation marks the partner's messages as read.
    now = datetime.now(timezone.utc)
    for row in rows:
        if row.recipient_id == current_user.id and row.read_at is None:
            row.read_at = now
    db.commit()

    return [ChatMessageResponse.model_validate(row) for row in reversed(rows)]


@router.post(
    "/chat/{partner_id}/messages",
    response_model=ChatMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
async def send_message(
    partner_id: UUID,
    payload: ChatSendRequest,
    db: DbSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChatMessageResponse:
    if not _has_active_link(db, current_user.id, partner_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found")

    _check_body(payload.body)
    message = ChatMessage(
        sender_id=current_user.id,
        recipient_id=partner_id,
        body=payload.body.strip(),
    )
    db.add(message)
    db.commit()
    db.refresh(message)

    response = ChatMessageResponse.model_validate(message)
    push = {
        "type": "message",
        **response.model_dump(by_alias=True, mode="json"),
        "senderName": current_user.display_name,
    }
    # Instant delivery to the partner, and to the sender's other devices.
    await chat_registry.send_to_user(str(partner_id), push)
    await chat_registry.send_to_user(str(current_user.id), push)
    return response


# Match whole phrases so exercise cues like "deadlift" remain unaffected.
_ABUSE = re.compile(
    r"\b(?:kill (?:yourself|urself)|go die|kys|(?:i will|i ll|ill|gonna) (?:kill|rape) (?:you|u)"
    r"|send (?:me )?nudes|fuck (?:you|off)|bitch|asshole|faggot|nigger)\b"
)


def _check_body(body: str) -> None:
    text = unicodedata.normalize("NFKD", body).casefold()
    text = "".join(c for c in text if unicodedata.category(c) not in {"Cf", "Mn"})
    text = text.translate(str.maketrans("01345@$", "oieasas"))
    words = re.sub(r"[\W_]+", " ", text).strip()
    if not text.strip():
        raise HTTPException(status_code=400, detail="Enter a message.")
    if _ABUSE.search(words):
        raise HTTPException(status_code=400, detail="Please remove abusive or sexual language.")


@router.get("/chat/blocks")
def list_blocks(db: DbSession = Depends(get_db), user: User = Depends(get_current_user)):
    partners = db.scalars(select(User).join(ChatBlock, ChatBlock.blocked_id == User.id)
                          .where(ChatBlock.blocker_id == user.id))
    return [{"partnerId": p.id, "partnerName": p.display_name} for p in partners]


@router.post("/chat/{partner_id}/block", status_code=204)
async def block_partner(
    partner_id: UUID, db: DbSession = Depends(get_db), user: User = Depends(get_current_user)
) -> None:
    links = db.scalars(_link_query(user.id, partner_id).with_for_update()).all()
    if not links:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if not db.get(ChatBlock, (user.id, partner_id)):
        db.add(ChatBlock(blocker_id=user.id, blocked_id=partner_id))
    pairs = [(str(link.trainer_id), str(link.client_id)) for link in links]
    for link in links:
        if link.status == "active":
            link.status = "ended"
            link.ended_at = datetime.now(timezone.utc)
    db.commit()
    for trainer, client in pairs:
        await live_registry.revoke_observers(trainer, client)


@router.delete("/chat/{partner_id}/block", status_code=204)
def unblock_partner(
    partner_id: UUID, db: DbSession = Depends(get_db), user: User = Depends(get_current_user)
) -> None:
    block = db.get(ChatBlock, (user.id, partner_id))
    if block:
        db.delete(block)
        db.commit()


@router.post("/chat/{partner_id}/report", status_code=201)
def report_message(
    partner_id: UUID, payload: ReportRequest,
    db: DbSession = Depends(get_db), user: User = Depends(get_current_user),
):
    message = db.scalar(select(ChatMessage).where(
        ChatMessage.id == payload.message_id, ChatMessage.sender_id == partner_id,
        ChatMessage.recipient_id == user.id,
    ).with_for_update())
    if message is None:
        raise HTTPException(status_code=404, detail="Message not found")
    report = db.scalar(select(ChatReport).where(ChatReport.message_id == message.id))
    if report is None:
        report = ChatReport(message_id=message.id, reason=payload.reason)
        db.add(report)
        db.commit()
    return {"id": report.id, "status": report.status}


@router.websocket("/ws/chat")
async def websocket_chat(
    websocket: WebSocket,
    db: DbSession = Depends(get_db),
) -> None:
    await websocket.accept()
    try:
        user = get_current_user(await receive_access_token(websocket), db)
        if user.chat_banned:
            await websocket.close(code=4403)
            return
        key = str(user.id)
        db.rollback()
    except Exception:
        await websocket.close(code=4401)
        return

    chat_registry.add(key, websocket)
    await websocket.send_json({"type": "connected"})
    try:
        while True:
            # Receive-only channel; inbound frames are keep-alives.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        chat_registry.remove(key, websocket)
