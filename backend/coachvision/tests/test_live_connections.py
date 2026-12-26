"""A live stream and its observer can share even a one-connection pool."""

import unittest
from datetime import timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from coachvision.ai.counters.dispatcher import ExerciseType
from coachvision.api import ws_live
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
        from coachvision.api.sessions import router as sessions_router
        app.include_router(sessions_router)
        app.include_router(router)
        app.dependency_overrides[get_db] = local_db
        self.client = TestClient(app)
        self.live = "/ws/live"
        self.auth = {"type": "auth", "token": create_access_token(str(athlete))}
        self.admin_token = create_access_token(str(admin))

    def test_credentials_required_and_jpeg_unsupported(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json({"type": "start"})
            self.assertEqual(ws.receive_json()["type"], "error")
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start"})
            sid = ws.receive_json()["sessionId"]
            ws.send_json({"type": "frame", "sessionId": sid, "imageJpegBase64": "ignored"})
            self.assertEqual(ws.receive_json()["message"], "unknown_type:frame")
            ws.send_json({"type": "pose", "sessionId": sid, "landmarks": sample_landmarks()})
            self.assertEqual(ws.receive_json()["type"], "metrics")

    def test_stream_observer_and_completion(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start", "sessionId": str(uuid4())})
            self.assertEqual(ws.receive_json()["type"], "error")
            self.assertEqual(self.engine.pool.checkedout(), 0)
            ws.send_json({"type": "start", "includePose": True, "poseFps": 15})
            sid = ws.receive_json()["sessionId"]
            self.assertEqual(self.engine.pool.checkedout(), 0)
            with self.client.websocket_connect(f"/ws/observe/{sid}") as observer:
                observer.send_json({"type": "auth", "token": self.admin_token})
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
            ws.send_json(self.auth)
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

    def test_save_reps_then_retry_end(self):
        from unittest.mock import patch
        from coachvision.db.models import RepEvent, SessionFeedback

        export = {"summary": {"total_reps": 2, "good_reps": 1},
                  "rep_metrics": [{"duration": 1.2}, {"duration": 1.4}]}
        with patch("coachvision.realtime.pipeline.ExerciseDispatcher.export_session_data", return_value=export):
            with self.client.websocket_connect(self.live) as ws:
                ws.send_json(self.auth)
                ws.send_json({"type": "start"})
                sid = ws.receive_json()["sessionId"]
                ws.send_json({"type": "end", "sessionId": sid})
                self.assertEqual(ws.receive_json()["type"], "ended")
        headers = {"Authorization": "Bearer " + self.auth["token"]}
        response = self.client.post(f"/sessions/{sid}/end", headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        with self.sessions() as db:
            row = db.get(Session, UUID(sid))
            self.assertEqual((row.status, row.total_reps), ("completed", 2))
            self.assertEqual(db.query(RepEvent).count(), 2)
            self.assertEqual(db.query(SessionFeedback).count(), 1)

    def test_end_after_socket_disconnect(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start"})
            sid = ws.receive_json()["sessionId"]
        headers = {"Authorization": "Bearer " + self.auth["token"]}
        response = self.client.post(f"/sessions/{sid}/end", headers=headers, json={"totalReps": 3})
        self.assertEqual(response.status_code, 200, response.text)
        with self.sessions() as db:
            row = db.get(Session, UUID(sid))
            self.assertEqual((row.status, row.total_reps), ("completed", 3))
            self.assertGreaterEqual(row.duration_seconds, 0)

    def test_disconnect_and_resume(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start"})
            sid = ws.receive_json()["sessionId"]
        with self.sessions() as db:
            self.assertEqual(db.get(Session, UUID(sid)).status, "aborted")
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start", "sessionId": sid})
            self.assertEqual(ws.receive_json()["sessionId"], sid)
            self.assertEqual(self.engine.pool.checkedout(), 0)

    def test_start_with_unreadable_targets_still_works(self):
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start", "targetSets": "three", "targetReps": None})
            self.assertEqual(ws.receive_json()["type"], "started")

    def _count_after_reconnect(self, **start):
        """Do 5 reps, lose the connection, start again and send one frame."""
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start"})
            sid = ws.receive_json()["sessionId"]
            ws_live._workouts[sid].state.dispatcher._counter.count = 5
        with self.sessions.begin() as db:
            db.get(Session, UUID(sid)).started_at -= timedelta(minutes=5)
        with self.client.websocket_connect(self.live) as ws:
            ws.send_json(self.auth)
            ws.send_json({"type": "start", "sessionId": sid, **start})
            self.assertEqual(ws.receive_json()["type"], "started")
            ws.send_json({"type": "pose", "sessionId": sid, "landmarks": sample_landmarks()})
            count = ws.receive_json()["count"]
        with self.sessions() as db:
            self.duration = db.get(Session, UUID(sid)).duration_seconds
        return count

    def test_resume_keeps_the_reps_and_the_clock(self):
        self.assertEqual(self._count_after_reconnect(resume=True), 5)
        self.assertGreaterEqual(self.duration, 300)

    def test_restart_begins_at_zero(self):
        self.assertEqual(self._count_after_reconnect(), 0)
        self.assertLess(self.duration, 60)

    def test_resume_expires(self):
        with patch.object(ws_live, "RESUME_WINDOW_SECONDS", -1):
            self.assertEqual(self._count_after_reconnect(resume=True), 0)

    def test_old_connection_closing_late_leaves_the_resumed_workout_alone(self):
        with self.client.websocket_connect(self.live) as old:
            old.send_json(self.auth)
            old.send_json({"type": "start"})
            sid = old.receive_json()["sessionId"]
            with self.client.websocket_connect(self.live) as new:
                new.send_json(self.auth)
                new.send_json({"type": "start", "sessionId": sid, "resume": True})
                self.assertEqual(new.receive_json()["type"], "started")
                old.close()
                new.send_json({"type": "reset", "sessionId": sid})
                self.assertEqual(new.receive_json()["type"], "resetAck")
                with self.sessions() as db:
                    self.assertEqual(db.get(Session, UUID(sid)).status, "active")
                self.assertIsNotNone(ws_live.live_registry.get_session(sid))
                new.send_json({"type": "end", "sessionId": sid})
                self.assertEqual(new.receive_json()["type"], "ended")
        self.assertNotIn(sid, ws_live._workouts)
