"""Replays simple movements through the live pipeline: good reps count, and good form is not corrected.

A movement is two body positions as an upright phone sees them; the frames in between are blended.
"""

import math
import unittest
from unittest.mock import patch

from coachvision.ai.counters.dispatcher import CONFIG_PRESETS
from coachvision.realtime.pipeline import LiveSessionState, process_pose_landmarks

FPS = 15
# The left landmark of each joint; the right one is the next index.
JOINTS = (11, 13, 15, 23, 25, 27, 31)  # shoulder, elbow, wrist, hip, knee, ankle, foot
STANDING = [(0.51, 0.23), (0.52, 0.37), (0.55, 0.51), (0.50, 0.47), (0.51, 0.69), (0.50, 0.90), (0.63, 0.92)]
ON_HANDS = [(0.82, 0.49), (0.80, 0.60), (0.81, 0.71), (0.59, 0.56), (0.39, 0.62), (0.20, 0.68), (0.18, 0.72)]
ARMS_DOWN = [(0.63, 0.22), (0.65, 0.37), (0.69, 0.50), (0.57, 0.47), (0.57, 0.68), (0.56, 0.90), (0.58, 0.93)]
MOVES = {
    "squat": (
        STANDING,
        [(0.58, 0.44), (0.78, 0.46), (0.96, 0.46), (0.38, 0.64), (0.64, 0.71), (0.50, 0.90), (0.63, 0.92)],
    ),
    "pushup": (
        ON_HANDS,
        [(0.82, 0.57), (0.71, 0.64), (0.81, 0.71), (0.57, 0.61), (0.37, 0.65), (0.16, 0.68), (0.15, 0.72)],
    ),
    "lunge": (
        STANDING,
        [(0.28, 0.43), (0.26, 0.58), (0.32, 0.71), (0.25, 0.68), (0.53, 0.69), (0.50, 0.90), (0.63, 0.92)],
        [(0.28, 0.43), (0.26, 0.58), (0.32, 0.71), (0.25, 0.68), (0.22, 0.89), (-0.06, 0.87), (0.05, 0.91)],
    ),
    "deadlift": (
        STANDING,
        [(0.65, 0.40), (0.65, 0.55), (0.65, 0.68), (0.37, 0.53), (0.56, 0.69), (0.50, 0.90), (0.63, 0.92)],
    ),
    "bicep_curl": (
        STANDING,
        [(0.51, 0.23), (0.52, 0.37), (0.63, 0.26), (0.50, 0.47), (0.51, 0.69), (0.50, 0.90), (0.63, 0.92)],
    ),
    "shoulder_press": (
        [(0.63, 0.22), (0.82, 0.24), (0.80, 0.10), (0.57, 0.47), (0.59, 0.68), (0.60, 0.90), (0.63, 0.93)],
        [(0.63, 0.22), (0.66, 0.08), (0.68, -0.06), (0.57, 0.47), (0.59, 0.68), (0.60, 0.90), (0.63, 0.93)],
    ),
    "situp": (
        [(0.21, 0.67), (0.31, 0.61), (0.18, 0.59), (0.46, 0.69), (0.61, 0.58), (0.75, 0.69), (0.84, 0.72)],
        [(0.42, 0.50), (0.52, 0.44), (0.39, 0.42), (0.46, 0.69), (0.61, 0.58), (0.75, 0.69), (0.84, 0.72)],
    ),
    "jumping_jack": (
        ARMS_DOWN,
        [(0.63, 0.22), (0.67, 0.08), (0.69, -0.05), (0.57, 0.47), (0.68, 0.68), (0.79, 0.90), (0.81, 0.93)],
    ),
    "high_knees": (
        STANDING,
        [(0.51, 0.23), (0.52, 0.37), (0.55, 0.51), (0.50, 0.47), (0.78, 0.46), (0.76, 0.67), (0.86, 0.68)],
    ),
    "mountain_climber": (
        ON_HANDS,
        [(0.82, 0.49), (0.80, 0.60), (0.81, 0.71), (0.59, 0.56), (0.73, 0.68), (0.58, 0.80), (0.58, 0.84)],
    ),
    "plank": (
        [(0.78, 0.60), (0.78, 0.71), (0.91, 0.71), (0.54, 0.63), (0.33, 0.65), (0.12, 0.68), (0.11, 0.72)],
    ),
    "wall_sit": (
        [(0.22, 0.44), (0.26, 0.58), (0.40, 0.66), (0.22, 0.68), (0.50, 0.68), (0.50, 0.90), (0.63, 0.92)],
    ),
}
FACING_THE_PHONE = {"shoulder_press", "jumping_jack"}
ONE_LEG_AT_A_TIME = {"high_knees", "mountain_climber"}
HOLDS = {"plank", "wall_sit"}


def picture(name: str, left: float = 0.0, right: float | None = None, mirrored: bool = False) -> list[list[float]]:
    """One frame. `left` and `right` say how far each side is in the movement, from 0 to 1."""
    start, *ends = MOVES[name]
    points = [[0.5, 0.5, 0.9] for _ in range(33)]
    for side, depth in enumerate((left, left if right is None else right)):
        end = ends[side % len(ends)] if ends else start
        for joint, a, b in zip(JOINTS, start, end):
            x, y = (p + (q - p) * depth for p, q in zip(a, b))
            if mirrored != (side == 1 and name in FACING_THE_PHONE):
                x = 1 - x
            points[joint + side] = [x, y, 0.9]
    return points


class Athlete:
    """Does an exercise in front of the live pipeline, on a simulated clock."""

    def __init__(self, test: unittest.TestCase, exercise: str, level: str = "beginner", mirrored: bool = False):
        clock = patch("time.time", return_value=1_000.0)
        self.clock = clock.start()
        test.addCleanup(clock.stop)
        self.exercise = exercise
        self.mirrored = mirrored
        self.session = LiveSessionState("test", exercise, level, pose_fps=FPS)
        self.seen: list[dict] = []
        self.is_blurry = lambda frame_number: False

    def wait(self, seconds: float) -> None:
        self.clock.return_value += seconds

    def move(self, seconds: float, left=lambda t: 0.0, right=None, position: str | None = None) -> "Athlete":
        """Send frames; `left`/`right` turn the time since the start into a depth."""
        for i in range(round(seconds * FPS)):
            self.wait(1 / FPS)
            t = i / FPS
            frame = picture(position or self.exercise, left(t), right(t) if right else None, self.mirrored)
            if self.is_blurry(len(self.seen)):
                frame = [[x, y, 0.2] for x, y, _ in frame]
            self.seen.append(process_pose_landmarks(self.session, frame, int(self.clock.return_value * 1000)))
        return self

    def reps(self, count: int, seconds: float) -> "Athlete":
        def depth(t: float) -> float:
            return (1 - math.cos(2 * math.pi * t / seconds)) / 2

        self.move(1)
        for _ in range(count):
            if self.exercise in ONE_LEG_AT_A_TIME:
                self.move(seconds, depth, lambda t: 0.0).move(seconds, lambda t: 0.0, depth)
            else:
                self.move(seconds, depth)
        return self.move(1)

    @property
    def count(self) -> int:
        return self.seen[-1]["count"]


class CounterMovementTests(unittest.TestCase):
    def test_good_reps_count_and_are_not_corrected(self):
        for exercise in MOVES.keys() - HOLDS:
            quick = exercise in ONE_LEG_AT_A_TIME | {"jumping_jack"}
            for level in CONFIG_PRESETS:
                for mirrored in (False, True):
                    with self.subTest(exercise=exercise, level=level, mirrored=mirrored):
                        athlete = Athlete(self, exercise, level, mirrored).reps(3, 1.0 if quick else 2.6)
                        self.assertEqual(athlete.count, 3)
                        if exercise != "squat":  # A trained model judges squats, not these counters.
                            self.assertEqual({m["form_name"] for m in athlete.seen}, {"Correct"})

    def test_a_blurry_moment_does_not_cancel_the_rep(self):
        for exercise in MOVES.keys() - HOLDS:
            quick = exercise in ONE_LEG_AT_A_TIME | {"jumping_jack"}
            with self.subTest(exercise=exercise):
                athlete = Athlete(self, exercise)
                athlete.is_blurry = lambda frame_number: frame_number % 11 < 2
                self.assertEqual(athlete.reps(3, 1.0 if quick else 2.6).count, 3)

    def test_a_rep_is_dropped_when_the_body_stays_out_of_sight(self):
        athlete = Athlete(self, "squat").move(1).move(1.3, lambda t: min(1.0, t))
        athlete.is_blurry = lambda frame_number: True
        athlete.move(2, lambda t: 1.0)
        self.assertEqual(athlete.seen[-1]["state"], "IDLE")
        athlete.is_blurry = lambda frame_number: False
        self.assertEqual(athlete.move(2).count, 0)

    def test_holds_count_real_seconds(self):
        for exercise in HOLDS:
            for mirrored in (False, True):
                with self.subTest(exercise=exercise, mirrored=mirrored):
                    athlete = Athlete(self, exercise, mirrored=mirrored).move(8)
                    self.assertAlmostEqual(athlete.count, 8, delta=1)
                    # A pause in the middle is not hold time.
                    athlete.wait(60)
                    self.assertAlmostEqual(athlete.move(4).count, 12, delta=1)

    def test_standing_is_not_a_plank(self):
        athlete = Athlete(self, "plank").move(8, position="bicep_curl")
        self.assertEqual(athlete.count, 0)
        self.assertEqual(athlete.seen[-1]["feedback"], "Get into plank position (on elbows or hands)")

    def test_hold_countdown_is_spoken_once(self):
        voices = [m["voice"]["text"] for m in Athlete(self, "plank").move(4).seen if m["voice"]]
        self.assertEqual(len([text for text in voices if text.startswith("Hold for")]), 1)

    def test_alternating_curls_count_each_arm(self):
        def curl(t: float) -> float:
            return (1 - math.cos(2 * math.pi * t / 3)) / 2 if t > 0 else 0.0

        # The right arm starts when the left arm is at the top, so the arms overlap.
        athlete = Athlete(self, "bicep_curl").move(1)
        athlete.move(10.5, lambda t: curl(t) if t < 9 else 0.0, lambda t: curl(t - 1.5)).move(1)
        self.assertEqual(athlete.count, 6)
        summary = athlete.session.dispatcher.export_session_data()["summary"]
        self.assertEqual((summary["left_arm_reps"], summary["right_arm_reps"]), (3, 3))

    def test_shallow_reps_are_corrected(self):
        def half_way(t: float) -> float:
            return 0.45 * (1 - math.cos(2 * math.pi * t / 2.6)) / 2

        athlete = Athlete(self, "pushup", "advanced").move(1).move(5.2, half_way)
        self.assertEqual(athlete.count, 0)
        self.assertIn("Go deeper - chest to ground", {m["feedback"] for m in athlete.seen})

    def test_squat_model_only_judges_squats(self):
        athlete = Athlete(self, "squat").move(2)
        standing = athlete.seen[-1]
        self.assertEqual((standing["form_name"], standing["form_confidence"]), ("Correct", None))
        self.assertEqual(standing["form_source"], "xgboost")
        self.assertEqual(len(standing["form_probabilities"]), 6)
        at_the_bottom = athlete.move(2, lambda t: min(1.0, t)).seen[-1]
        self.assertEqual(at_the_bottom["state"], "DOWN")
        self.assertIsNotNone(at_the_bottom["form_confidence"])


if __name__ == "__main__":
    unittest.main()
