"""Privacy and moderation across the trainer, live and chat APIs."""

import unittest
from unittest.mock import AsyncMock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from coachvision.api import admin, chat, trainer, ws_live
from coachvision.api.deps import get_current_user
from coachvision.core.security import create_access_token
from coachvision.db.base import Base
from coachvision.db.models import TrainerClient, User
from coachvision.db.session import get_db
from coachvision.realtime.connection_manager import live_registry


class ChatSafetyTest(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", poolclass=StaticPool,
                               connect_args={"check_same_thread": False})
        self.addCleanup(engine.dispose)
        Base.metadata.create_all(engine)
        sessions = sessionmaker(engine, expire_on_commit=False)
        with sessions() as db:
            self.coach, self.athlete, self.other, self.admin = [
                User(email=f"{i}@test.dev", display_name=str(i), password_hash="x", role=role)
                for i, role in enumerate(["trainer", "client", "client", "admin"])
            ]
            if hasattr(User, "subscription_plan"):
                self.coach.subscription_plan = "pro"
            db.add_all([self.coach, self.athlete, self.other, self.admin])
            db.flush()
            db.add(TrainerClient(trainer_id=self.coach.id, client_id=self.athlete.id))
            db.commit()

        def database():
            with sessions() as db:
                yield db

        app = FastAPI()
        for router in (admin.router, chat.router, trainer.router, ws_live.router):
            app.include_router(router)
        app.dependency_overrides[get_db] = database
        app.dependency_overrides[get_current_user] = lambda: self.actor
        self.http = TestClient(app)
        self.actor = self.athlete
        self.path = f"/chat/{self.coach.id}"
        self.reverse = f"/chat/{self.athlete.id}"

    def send(self, body="Nice deadlift"):
        self.actor = self.coach
        response = self.http.post(self.reverse + "/messages", json={"body": body})
        self.actor = self.athlete
        return response

    def observe(self):
        session = str(uuid4())
        live_registry.register_session(session, str(self.athlete.id), "squat")
        self.addCleanup(live_registry.unregister_session, session)
        coach, other = AsyncMock(), AsyncMock()
        live_registry.add_observer(session, coach, str(self.coach.id))
        live_registry.add_observer(session, other, str(self.admin.id))
        return coach, other

    def test_athlete_unlink_is_scoped(self):
        coach, other = self.observe()
        url = f"/me/trainers/{self.coach.id}"
        self.actor = self.other
        self.assertEqual(self.http.delete(url).status_code, 404)
        coach.close.assert_not_awaited()
        self.actor = self.athlete
        self.assertEqual(self.http.delete(url).status_code, 204)
        coach.close.assert_awaited_once_with(code=4403)
        other.close.assert_not_awaited()
        self.assertEqual(self.http.get("/me/trainers").json(), [])
        self.assertEqual(self.send().status_code, 404)

    def test_coach_unlink(self):
        coach, other = self.observe()
        self.actor = self.coach
        self.assertEqual(self.http.delete(f"/trainer/clients/{self.athlete.id}").status_code, 204)
        coach.close.assert_awaited_once_with(code=4403)
        other.close.assert_not_awaited()

    def test_block_relink_and_report(self):
        coach, _ = self.observe()
        message = self.send().json()
        self.assertEqual(self.http.get("/chat/unread-count").json(), {"unread": 1})
        self.actor = self.coach
        token = self.http.post("/trainer/invites", json={}).json()["token"]
        self.actor = self.athlete
        for _ in range(2):
            self.assertEqual(self.http.post(self.path + "/block").status_code, 204)
        coach.close.assert_awaited_once_with(code=4403)
        self.assertEqual(self.http.get("/chat/blocks").json()[0]["partnerId"], str(self.coach.id))
        self.assertEqual(self.http.get("/chat/conversations").json(), [])
        self.assertEqual(self.http.get("/chat/unread-count").json(), {"unread": 0})
        self.assertEqual(self.http.get(self.path + "/messages").status_code, 404)
        self.assertEqual(self.send().status_code, 404)
        self.assertEqual(self.http.post(self.path + "/report", json={
            "messageId": message["id"], "reason": "harassment"
        }).status_code, 201)
        self.assertEqual(self.http.post("/invites/accept", json={"sharingAccepted": True, "token": token}).status_code, 404)
        self.assertEqual(self.http.delete(self.path + "/block").status_code, 204)
        self.assertEqual(self.send().status_code, 404)
        self.assertEqual(self.http.post("/invites/accept", json={"sharingAccepted": True, "token": token}).status_code, 200)
        self.assertEqual(self.send().status_code, 201)

    def test_filter_and_report_permissions(self):
        for body in ["  ", "KILL yourself", "send   nudes", "fuc\u200bk you"]:
            self.assertEqual(self.send(body).status_code, 400)
        self.assertEqual(self.http.get("/chat/unread-count").json(), {"unread": 0})
        data = {"messageId": self.send().json()["id"], "reason": "   "}
        self.assertEqual(self.http.post(self.path + "/report", json=data).status_code, 422)
        data["reason"] = "spam"
        self.actor = self.other
        self.assertEqual(self.http.post(self.path + "/report", json=data).status_code, 404)
        self.actor = self.athlete
        report = self.http.post(self.path + "/report", json=data).json()
        self.assertEqual(self.http.post(self.path + "/report", json=data).json(), report)
        path = "/admin/chat/reports"
        self.assertEqual(self.http.get(path).status_code, 403)
        review = f"{path}/{report['id']}"
        self.assertEqual(self.http.patch(review, json={"action": "ban"}).status_code, 403)
        self.actor = self.admin
        self.assertEqual(self.http.get(path).json()[0]["reason"], "spam")
        self.assertEqual(self.http.patch(review, json={"action": "remove"}).status_code, 204)
        self.assertEqual(self.http.patch(review, json={"action": "dismiss"}).status_code, 409)
        self.actor = self.athlete
        self.assertEqual(self.http.get("/chat/unread-count").json(), {"unread": 0})
        self.assertIsNone(self.http.get("/chat/conversations").json()[0]["lastMessage"])
        self.assertEqual(self.http.get(self.path + "/messages").json(), [])

    def test_dismiss_then_ban(self):
        for action in ("dismiss", "ban"):
            data = {"messageId": self.send().json()["id"], "reason": "spam"}
            report = self.http.post(self.path + "/report", json=data).json()
            self.actor = self.admin
            review = f"/admin/chat/reports/{report['id']}"
            self.assertEqual(self.http.patch(review, json={"action": action}).status_code, 204)
            self.actor = self.athlete
            if action == "dismiss":
                self.assertEqual(len(self.http.get(self.path + "/messages").json()), 1)
        self.assertEqual(self.send().status_code, 404)
        self.assertEqual(self.http.get("/chat/conversations").json(), [])

    def auth(self, user):
        return {"type": "auth", "token": create_access_token(
            str(user.id), {"pwd": user.password_fingerprint}
        )}

    def test_observer_closes_on_unlink(self):
        session = str(uuid4())
        live_registry.register_session(session, str(self.athlete.id), "squat")
        self.addCleanup(live_registry.unregister_session, session)
        with self.http, self.http.websocket_connect(f"/ws/observe/{session}") as ws:
            ws.send_json(self.auth(self.coach))
            self.assertEqual(ws.receive_json()["type"], "observing")
            self.assertEqual(self.http.delete(f"/me/trainers/{self.coach.id}").status_code, 204)
            self.assertEqual(ws.receive()["code"], 4403)
            self.assertEqual(live_registry.observer_count(session), 0)

    def test_chat_first_frame_auth_and_stale_password(self):
        with self.http, self.http.websocket_connect("/ws/chat") as ws:
            ws.send_json(self.auth(self.athlete))
            self.assertEqual(ws.receive_json()["type"], "connected")
            message = self.send().json()
            self.assertEqual(ws.receive_json()["id"], message["id"])
        self.athlete.password_hash = "previous"
        with self.http.websocket_connect("/ws/chat") as ws:
            ws.send_json(self.auth(self.athlete))
            self.assertEqual(ws.receive()["code"], 4401)
        with self.http.websocket_connect("/ws/chat") as ws:
            ws.send_json({"type": "message"})
            self.assertEqual(ws.receive()["code"], 4401)

    def test_ban_closes_chat_and_prevents_reconnect(self):
        auth = self.auth(self.coach)
        with self.http, self.http.websocket_connect("/ws/chat") as ws:
            ws.send_json(auth)
            self.assertEqual(ws.receive_json()["type"], "connected")
            data = {"messageId": self.send().json()["id"], "reason": "spam"}
            self.assertEqual(ws.receive_json()["id"], data["messageId"])
            report = self.http.post(self.path + "/report", json=data).json()
            self.actor = self.admin
            review = f"/admin/chat/reports/{report['id']}"
            self.assertEqual(self.http.patch(review, json={"action": "ban"}).status_code, 204)
            self.assertEqual(ws.receive()["code"], 4403)
        with self.http.websocket_connect("/ws/chat") as ws:
            ws.send_json(auth)
            self.assertEqual(ws.receive()["code"], 4403)
