"""Tests for deployed XGBoost squat-form feature extraction and smoothing."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from coachvision.ai.squat_form_classifier import (
    FEATURE_NAMES,
    SquatFormClassifier,
    SquatFormPrediction,
    SquatFormSmoother,
    extract_squat_features,
    get_squat_form_classifier,
)
from coachvision.realtime.pipeline import LiveSessionState, process_pose_landmarks


def sample_landmarks() -> list[list[float]]:
    landmarks = [[0.5, 0.5, 1.0] for _ in range(33)]
    points = {
        11: [0.42, 0.25, 1.0],
        12: [0.58, 0.25, 1.0],
        23: [0.45, 0.50, 1.0],
        24: [0.55, 0.50, 1.0],
        25: [0.44, 0.70, 1.0],
        26: [0.56, 0.70, 1.0],
        27: [0.43, 0.90, 1.0],
        28: [0.57, 0.90, 1.0],
        31: [0.39, 0.94, 1.0],
        32: [0.61, 0.94, 1.0],
    }
    for index, point in points.items():
        landmarks[index] = point
    return landmarks


class SquatFeatureTests(unittest.TestCase):
    def test_ios_scoring_rate_preserves_squat_counts(self):
        # Replay the same knee trajectory at the legacy and new iOS rates.
        # A partial descent near the threshold exposed different counts
        # when the smoothing window was left at just three samples.
        for amplitude, expected in [(45, 0), (80, 0), (105, 1)]:
            for rate in (10, 15):
                with self.subTest(amplitude=amplitude, rate=rate), patch("time.time") as clock:
                    clock.return_value = 1000
                    session = LiveSessionState(
                        "test", "squat", "intermediate", pose_fps=15 if rate == 15 else None
                    )
                    for frame in range(4 * rate):
                        t = frame / rate
                        clock.return_value = 1000 + t
                        phase = min(1, max(0, (t - 0.4) / 3.2))
                        depth = (1 - math.cos(2 * math.pi * phase)) / 2
                        angle = math.radians(amplitude * depth)
                        pose = sample_landmarks()
                        for side in (0, 1):
                            knee = pose[27 + side][0] + 0.04 * depth
                            pose[25 + side][0] = knee
                            pose[23 + side][0] = knee - 0.20 * math.sin(angle)
                            pose[23 + side][1] = 0.70 - 0.20 * math.cos(angle)
                        result = process_pose_landmarks(session, pose, 1000 + int(t * 1000))
                    self.assertEqual(result["count"], expected)

    def test_warm_up_runs_once_and_does_not_change_prediction(self):
        classifier = SquatFormClassifier()
        classifier.warm_up()
        expected = classifier.predict(sample_landmarks())
        with patch.object(classifier._booster, "inplace_predict", wraps=classifier._booster.inplace_predict) as predict:
            classifier.warm_up()
            predict.assert_not_called()
            actual = classifier.predict(sample_landmarks())
            self.assertEqual(actual.probabilities, expected.probabilities)

    def test_extracts_exact_training_feature_count(self):
        features = extract_squat_features(sample_landmarks())
        self.assertEqual(features.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(features).all())

    def test_features_match_original_float64_angles(self):
        def reference_angle(first, vertex, third):
            left = np.asarray(first) - np.asarray(vertex)
            right = np.asarray(third) - np.asarray(vertex)
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            if denominator <= 1e-9:
                return 0.0
            cosine = np.dot(left, right) / denominator
            return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

        rng = np.random.default_rng(42)
        poses = [sample_landmarks(), [[0.5, 0.5, 1.0]] * 33]
        poses.extend(rng.random((100, 33, 3)))
        with patch("coachvision.ai.squat_form_classifier._angle", reference_angle):
            reference = [extract_squat_features(pose) for pose in poses]
        np.testing.assert_array_equal([extract_squat_features(pose) for pose in poses], reference)

    def test_rejects_incomplete_landmark_array(self):
        with self.assertRaises(ValueError):
            extract_squat_features([[0.0, 0.0, 1.0]] * 20)

    def test_probability_smoothing_prevents_single_frame_flip(self):
        smoother = SquatFormSmoother(window_size=3)
        stable = SquatFormPrediction(0, "Correct", 0.9, [0.9, 0.02, 0.02, 0.02, 0.02, 0.02], "")
        outlier = SquatFormPrediction(1, "Shallow", 0.9, [0.02, 0.9, 0.02, 0.02, 0.02, 0.02], "")
        smoother.update(stable)
        smoother.update(stable)
        result = smoother.update(outlier)
        self.assertEqual(result.form_name, "Correct")

    def test_deployed_model_loads_and_returns_six_probabilities(self):
        classifier = get_squat_form_classifier()
        self.assertTrue(classifier.available, classifier.load_error)
        result = classifier.predict(sample_landmarks())
        self.assertIsNotNone(result)
        self.assertEqual(len(result.probabilities), 6)
        self.assertAlmostEqual(sum(result.probabilities), 1.0, places=4)

    def test_live_squat_pipeline_uses_xgboost_without_replacing_counter(self):
        state = LiveSessionState("test-session", "squat", "intermediate")
        squatting = sample_landmarks()
        for side in (0, 1):
            squatting[23 + side] = [squatting[25 + side][0] - 0.2, 0.7, 1.0]  # Thighs level
        with patch("time.time") as clock:
            for frame in range(20):
                clock.return_value = 1000 + frame / 15
                pose = sample_landmarks() if frame < 5 else squatting
                result = process_pose_landmarks(state, pose, timestamp_ms=1000 + frame * 67)
        self.assertEqual(result["kind"], "metrics")
        self.assertEqual(result["state"], "DOWN")
        self.assertEqual(result["form_source"], "xgboost")
        self.assertIsNotNone(result["form_confidence"])
        self.assertEqual(len(result["form_probabilities"]), 6)
        self.assertIn("count", result)


if __name__ == "__main__":
    unittest.main()
