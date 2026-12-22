"""A live stream and its observer can share even a one-connection pool."""

import unittest
from uuid import UUID, uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from coachvision.ai.counters.dispatcher import ExerciseType
from coachvision.api.ws_live import router
from coachvision.core.security import create_access_token
from coachvision.db.base import Base
from coachvision.db.models import Exercise, Session, User
from coachvision.db.session import get_db
from coachvision.realtime.pipeline import LiveSessionState, process_pose_landmarks
from coachvision.tests.test_squat_form_classifier import sample_landmarks


class LivePoseTest(unittest.TestCase):
    def test_every_counter_accepts_client_landmarks(self):
        points = sample_landmarks()
        points[13:17] = [[0.35, 0.4, 1], [0.65, 0.4, 1], [0.3, 0.6, 1], [0.7, 0.6, 1]]
        objects = [dict(x=x, y=y, visibility=v) for x, y, v in points]
        for exercise in ExerciseType:
            with self.subTest(exercise=exercise.value):
                state = LiveSessionState("test", exercise.value, "intermediate", include_pose=True)
                for frame in (points, objects):
                    result = process_pose_landmarks(state, frame)
                    self.assertEqual(result["kind"], "metrics")
                    self.assertEqual(result["pose"], points)


class LiveConnectionsTest(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False},
            poolclass=QueuePool, pool_size=1, max_overflow=0, pool_timeout=1,
        )
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.sessions = sessionmaker(bind=self.engine)
        athlete, admin = uuid4(), uuid4()
        with self.sessions.begin() as db:
            db.add(Exercise(id="squat", name="Squat", default_difficulty="intermediate"))
            for uid, role in [(athlete, "client"), (admin, "admin")]:
                db.add(User(id=uid, display_name=role, role=role,
                            email=f"{role}@example.org", password_hash="test"))

        def local_db():
            with self.sessions() as db:
                yield db

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = local_db
        self.client = TestClient(app)
        self.live = "/ws/live?token=" + create_access_token(str(athlete))
        self.admin_token = create_access_token(str(admin))

    def test_stream_observer_and_completion(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json({"type": "start", "sessionId": str(uuid4())})
            self.assertEqual(ws.receive_json()["type"], "error")
            self.assertEqual(self.engine.pool.checkedout(), 0)
            ws.send_json({"type": "start", "includePose": True, "poseFps": 15})
            sid = ws.receive_json()["sessionId"]
            self.assertEqual(self.engine.pool.checkedout(), 0)
            with self.client.websocket_connect(f"/ws/observe/{sid}?token={self.admin_token}") as observer:
                self.assertEqual(observer.receive_json()["type"], "observing")
                self.assertEqual(self.engine.pool.checkedout(), 0)
                ws.send_json({"type": "pose", "sessionId": sid, "landmarks": sample_landmarks()})
                metrics = ws.receive_json()
                self.assertEqual(metrics["pose"], sample_landmarks())
                self.assertEqual(observer.receive_json(), metrics)
                ws.send_json({"type": "end", "sessionId": sid})
                self.assertEqual(ws.receive_json()["type"], "ended")
                self.assertEqual(observer.receive_json()["type"], "ended")
                self.assertEqual(self.engine.pool.checkedout(), 0)
        with self.sessions() as db:
            self.assertEqual(db.get(Session, UUID(sid)).status, "completed")

    def test_invalid_and_oversized_packets_do_not_break_normal_stream(self):
        with self.client.websocket_connect(self.live) as ws:
            for invalid in ("[", "null", "[]"):
                ws.send_text(invalid)
                self.assertEqual(ws.receive_json()["message"], "invalid_json")
            ws.send_json({"type": "start", "includePose": True})
            sid = ws.receive_json()["sessionId"]
            points = sample_landmarks()
            for packet in (points[:5], points, points + points, points):
                ws.send_json({"type": "pose", "sessionId": sid, "landmarks": packet})
                reply = ws.receive_json()
                if len(packet) < 33:
                    self.assertEqual(reply["message"], "bad_pose_landmarks")
                else:
                    self.assertEqual(reply["pose"], packet)
                    self.assertEqual(reply["formSource"], "xgboost")

    def test_disconnect_and_resume(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json({"type": "start"})
            sid = ws.receive_json()["sessionId"]
        with self.sessions() as db:
            self.assertEqual(db.get(Session, UUID(sid)).status, "aborted")
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json({"type": "start", "sessionId": sid})
            self.assertEqual(ws.receive_json()["sessionId"], sid)
            self.assertEqual(self.engine.pool.checkedout(), 0)
