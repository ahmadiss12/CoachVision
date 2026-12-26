"""
Bicep curl counter using a finite state machine with hysteresis.
Tracks elbow angle to count repetitions and checks for proper form
(keeping elbows pinned to sides, no swinging).
"""

from enum import Enum
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any, List
import time
import numpy as np

from ..utils.geometry import calculate_angle, calculate_distance, joint_midpoint
from .interface import ExerciseCounter, RepCounterConfig
from .reference_angles import (
    BICEP_ELBOW_EXTENDED_DEG,
    BICEP_ELBOW_FULL_CURL_DEG,
    BICEP_BUFFER_DEG,
)


class BicepCurlState(Enum):
    """Bicep curl FSM states."""
    IDLE = "IDLE"           # No valid curl pose detected
    DOWN = "DOWN"           # Arms extended (bottom position)
    ASCENDING = "ASCENDING" # In the ascent phase (curling up)
    UP = "UP"               # Arms flexed (top position)
    DESCENDING = "DESCENDING" # In the descent phase (lowering down)


@dataclass
class BicepCurlConfig(RepCounterConfig):
    """
    Configuration for bicep curl counter.
    
    Extends base config with bicep curl specific thresholds.
    """
    extension_threshold: float = BICEP_ELBOW_EXTENDED_DEG
    flexion_threshold: float = BICEP_ELBOW_FULL_CURL_DEG
    
    buffer: float = BICEP_BUFFER_DEG
    
    # Smoothing settings
    angle_buffer_size: int = 3
    
    # Form thresholds
    elbow_movement_threshold: float = 0.05  # Max elbow movement from body (normalized)
    shoulder_movement_threshold: float = 0.03  # Max shoulder movement (no swinging)
    
    # Which arm to track (left, right, or average)
    track_both_arms: bool = True
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if hasattr(super(), '__post_init__'):
            super().__post_init__()
            
        if self.extension_threshold <= self.flexion_threshold:
            raise ValueError("extension_threshold must be greater than flexion_threshold")
        if self.buffer < 0:
            raise ValueError("buffer must be non-negative")


@dataclass
class _Arm:
    """How far one arm is in its curl."""
    state: BicepCurlState = BicepCurlState.IDLE
    started_at: float = 0.0
    min_angle: float = float('inf')
    max_angle: float = 0.0


class BicepCurlCounter(ExerciseCounter):
    """
    Bicep curl counter using finite state machine with dual thresholds.
    
    Tracks the elbow angle of each arm through a complete curl cycle:
    DOWN -> ASCENDING -> UP -> DESCENDING -> DOWN (count increments)
    
    Both arms together count as one rep; one-arm and alternating curls count per arm.

    Checks for proper form:
    - Elbows pinned to sides
    - No shoulder swinging
    - Full range of motion
    """
    
    def __init__(self, config: Optional[BicepCurlConfig] = None):
        """
        Initialize bicep curl counter.
        
        Args:
            config: Configuration object (uses defaults if None)
        """
        self.config = config or BicepCurlConfig()
        
        # FSM state
        self.state = BicepCurlState.IDLE
        self.count = 0
        
        # Arm tracking
        self._arms = {'left': _Arm(), 'right': _Arm()}
        self._last_curl_times = (0.0, 0.0)  # Start and end of the last counted curl
        
        # Internal tracking
        self._last_elbow_angle = 0.0
        self._last_shoulder_pos: Optional[Tuple[float, float]] = None
        self._last_elbow_pos: Optional[Tuple[float, float]] = None
        self._initial_shoulder_pos: Optional[Tuple[float, float]] = None
        
        self._rep_metrics: List[Dict[str, Any]] = []
        
        # Smoothing buffers
        self._left_buffer = []
        self._right_buffer = []
        
        # Performance tracking
        self._total_valid_frames = 0
        self._total_frames = 0
        
        # Form warnings
        self._form_warnings: List[str] = []
        
        # Movement tracking
        self._max_elbow_movement = 0.0
        self._max_shoulder_movement = 0.0
    
    @property
    def name(self) -> str:
        """Return the name of the exercise."""
        return "bicep_curl"
    
    @property
    def required_landmarks(self) -> list:
        """
        Return list of landmark names required for bicep curl.
        
        Returns:
            List of strings matching the keys expected in update() landmarks dict
        """
        return [
            # Shoulders (for stability check)
            'left_shoulder', 'right_shoulder',
            # Elbows (primary tracking)
            'left_elbow', 'right_elbow',
            # Wrists
            'left_wrist', 'right_wrist'
        ]
    
    def _check_elbow_position(self, elbow_pos: Tuple[float, float], shoulder_pos: Tuple[float, float]) -> bool:
        """
        Check if elbow is staying close to body (not flaring out).
        
        Args:
            elbow_pos: Current elbow position
            shoulder_pos: Current shoulder position
            
        Returns:
            True if elbow position is acceptable
        """
        if self._last_elbow_pos is None:
            self._last_elbow_pos = elbow_pos
            return True
        
        # Calculate horizontal distance from shoulder
        # In normalized coordinates, elbow should be roughly under shoulder
        horizontal_distance = abs(elbow_pos[0] - shoulder_pos[0])
        
        if horizontal_distance > self.config.elbow_movement_threshold:
            if horizontal_distance > self.config.elbow_movement_threshold * 2:
                self._form_warnings.append("Keep elbows pinned to your sides")
            else:
                self._form_warnings.append("Elbows drifting - keep them stable")
            return False
        
        # Track maximum movement during rep
        if self._initial_shoulder_pos is not None:
            movement = calculate_distance(elbow_pos, self._last_elbow_pos)
            self._max_elbow_movement = max(self._max_elbow_movement, movement)
        
        self._last_elbow_pos = elbow_pos
        return True
    
    def _check_shoulder_stability(self, shoulder_pos: Tuple[float, float]) -> bool:
        """
        Check if shoulders are stable (no swinging).
        
        Args:
            shoulder_pos: Current shoulder position
            
        Returns:
            True if shoulder movement is acceptable
        """
        if self._last_shoulder_pos is None:
            self._last_shoulder_pos = shoulder_pos
            self._initial_shoulder_pos = shoulder_pos
            return True
        
        # Calculate movement from last frame
        movement = calculate_distance(shoulder_pos, self._last_shoulder_pos)
        self._last_shoulder_pos = shoulder_pos
        self._max_shoulder_movement = max(self._max_shoulder_movement, movement)
        
        # Check against threshold
        if movement > self.config.shoulder_movement_threshold:
            if movement > self.config.shoulder_movement_threshold * 2:
                self._form_warnings.append("Don't swing your shoulders - use only arms")
            else:
                self._form_warnings.append("Minimize shoulder movement")
            return False
        
        return True
    
    def update(self, landmarks: Dict[str, Tuple[float, float]], confidence: float) -> Tuple[int, Enum, float]:
        """
        Update counter state with new frame data.
        
        Args:
            landmarks: Dictionary containing required landmarks
            confidence: Overall confidence of pose detection
            
        Returns:
            Tuple of (count, state, elbow_angle)
        """
        self._total_frames += 1
        self._form_warnings = []
        
        # Reset if confidence is too low
        if confidence < self.config.min_confidence:
            self.state = BicepCurlState.IDLE
            for arm in self._arms.values():
                arm.state = BicepCurlState.IDLE
            return self.count, self.state, self._last_elbow_angle
        
        # Extract required landmarks
        try:
            left_shoulder = landmarks['left_shoulder']
            right_shoulder = landmarks['right_shoulder']
            left_elbow = landmarks['left_elbow']
            right_elbow = landmarks['right_elbow']
            left_wrist = landmarks['left_wrist']
            right_wrist = landmarks['right_wrist']
            
        except KeyError as e:
            raise ValueError(f"Missing required landmark: {e}")
        
        # Calculate elbow angles
        left_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
        right_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
        
        # Smooth angles
        self._left_buffer.append(left_angle)
        self._right_buffer.append(right_angle)
        
        if len(self._left_buffer) > self.config.angle_buffer_size:
            self._left_buffer.pop(0)
        if len(self._right_buffer) > self.config.angle_buffer_size:
            self._right_buffer.pop(0)
        
        smoothed_left = np.mean(self._left_buffer)
        smoothed_right = np.mean(self._right_buffer)
        
        # Follow each arm on its own: in alternating curls one arm is already coming up
        # while the other is still on its way down.
        now = time.time()
        angles = {'left': smoothed_left, 'right': smoothed_right}
        if not self.config.track_both_arms:
            del angles['left']
        for side, angle in angles.items():
            if self._update_arm(self._arms[side], angle):
                self._finish_curl(side, now)

        # Show the arm that is doing the work. An arm that never straightens is a bad
        # guess of the arm hidden behind the body.
        visible = [side for side in angles if self._arms[side].state != BicepCurlState.IDLE] or list(angles)
        lead = min(visible, key=lambda side: angles[side])
        self.state = self._arms[lead].state
        self._last_elbow_angle = angles[lead]
        
        # Check form
        shoulder_pos = joint_midpoint(landmarks, 'shoulder')
        self._check_elbow_position(joint_midpoint(landmarks, 'elbow'), shoulder_pos)
        self._check_shoulder_stability(shoulder_pos)
        
        self._total_valid_frames += 1
        return self.count, self.state, self._last_elbow_angle
    
    def _update_arm(self, arm: _Arm, angle: float) -> bool:
        """
        Update the FSM of one arm.
        
        Args:
            arm: The arm to update
            angle: Its current smoothed elbow angle

        Returns:
            True when this frame completes a curl
        """
        cfg = self.config
        
        if arm.state == BicepCurlState.IDLE:
            # IDLE -> DOWN: Arm extended
            if angle > cfg.extension_threshold:
                arm.state = BicepCurlState.DOWN
            return False
        
        if arm.state == BicepCurlState.DOWN:
            # DOWN -> ASCENDING: Starting curl
            if angle < cfg.extension_threshold - cfg.buffer:
                arm.state = BicepCurlState.ASCENDING
                arm.started_at = time.time()
                arm.min_angle = arm.max_angle = angle
            return False
        
        arm.min_angle = min(arm.min_angle, angle)
        arm.max_angle = max(arm.max_angle, angle)
        
        if angle < cfg.flexion_threshold:
            # ASCENDING -> UP: Reached top position (or DESCENDING -> UP: Aborted descent)
            arm.state = BicepCurlState.UP
        elif arm.state == BicepCurlState.UP and angle > cfg.flexion_threshold + cfg.buffer:
            # UP -> DESCENDING: Starting descent
            arm.state = BicepCurlState.DESCENDING
        elif angle > cfg.extension_threshold:
            # DESCENDING -> DOWN: Completed rep (ASCENDING -> DOWN: Aborted ascent)
            completed = arm.state == BicepCurlState.DESCENDING
            arm.state = BicepCurlState.DOWN
            return completed
        return False
    
    def _finish_curl(self, side: str, now: float) -> None:
        """Count a completed curl. Both arms moving together are one rep."""
        arm = self._arms[side]
        duration = now - arm.started_at
        last = self._rep_metrics[-1] if self._rep_metrics else None

        if last and last['arm_used'] not in ('both', side):
            # Together the arms start or finish at about the same time; alternating
            # arms are half a curl apart.
            started_apart = abs(arm.started_at - self._last_curl_times[0])
            finished_apart = now - self._last_curl_times[1]
            if min(started_apart, finished_apart) < duration / 4:
                last['arm_used'] = 'both'
                return

        self.count += 1
        self._last_curl_times = (arm.started_at, now)
        self._rep_metrics.append({
            'rep_number': len(self._rep_metrics) + 1,
            'arm_used': side,
            'min_angle': arm.min_angle,
            'max_angle': arm.max_angle,
            'range_of_motion': arm.max_angle - arm.min_angle,
            'duration': duration,
            'max_elbow_movement': self._max_elbow_movement,
            'max_shoulder_movement': self._max_shoulder_movement,
            'depth_quality': self._classify_depth_quality(arm.min_angle),
            'form_issues': self._form_warnings.copy() if self._form_warnings else []
        })
        self._reset_rep_tracking()
    
    def _classify_depth_quality(self, min_angle: float) -> str:
        """Classify the quality of curl depth."""
        if min_angle <= self.config.flexion_threshold:
            return "full_range"
        elif min_angle <= self.config.flexion_threshold + 20:
            return "partial"
        else:
            return "very_partial"
    
    def _reset_rep_tracking(self) -> None:
        """Reset tracking variables for a new rep."""
        self._last_shoulder_pos = None
        self._last_elbow_pos = None
        self._initial_shoulder_pos = None
        self._max_elbow_movement = 0.0
        self._max_shoulder_movement = 0.0
    
    def reset(self) -> None:
        """Reset counter to initial state."""
        self.state = BicepCurlState.IDLE
        self.count = 0
        self._last_elbow_angle = 0.0
        self._left_buffer.clear()
        self._right_buffer.clear()
        self._arms = {'left': _Arm(), 'right': _Arm()}
        self._reset_rep_tracking()
        self._rep_metrics = []
        self._form_warnings = []
        self._total_valid_frames = 0
        self._total_frames = 0
    
    def get_progress(self) -> float:
        """
        Get normalized progress of current repetition (0.0 to 1.0).
        
        Returns:
            0.0 = down position
            0.25 = ascending
            0.5 = at top
            0.75 = descending
            1.0 = back to down (completed)
        """
        cfg = self.config
        angle = self._last_elbow_angle
        
        if self.state == BicepCurlState.IDLE or self.state == BicepCurlState.DOWN:
            return 0.0
        
        elif self.state == BicepCurlState.ASCENDING:
            # Progress from 0.0 to 0.5 as angle decreases
            span = cfg.extension_threshold - cfg.flexion_threshold
            if span <= 0:
                return 0.25
            prog = (cfg.extension_threshold - angle) / span
            return min(0.5, max(0.0, prog * 0.5))
        
        elif self.state == BicepCurlState.UP:
            return 0.5
        
        elif self.state == BicepCurlState.DESCENDING:
            # Progress from 0.5 to 1.0 as angle increases
            span = cfg.extension_threshold - cfg.flexion_threshold
            if span <= 0:
                return 0.75
            prog = (angle - cfg.flexion_threshold) / span
            return min(1.0, max(0.5, 0.5 + prog * 0.5))
        
        return 0.0
    
    def get_feedback(self) -> Optional[str]:
        """
        Get form feedback based on current state and angles.
        
        Returns:
            String with feedback message or None if form is correct
        """
        # Return form warnings first (higher priority)
        if self._form_warnings:
            return self._form_warnings[0]
        
        angle = self._last_elbow_angle
        cfg = self.config
        
        # No feedback in IDLE state
        if self.state == BicepCurlState.IDLE:
            return "Stand with arms extended"
        
        # Feedback for DOWN state
        if self.state == BicepCurlState.DOWN:
            return "Ready - curl the weight up"
        
        # Feedback for ASCENDING
        if self.state == BicepCurlState.ASCENDING:
            if angle < cfg.flexion_threshold + 15:
                return "Squeeze at the top"
            return "Curl up - keep elbows pinned"
        
        # Feedback for UP
        if self.state == BicepCurlState.UP:
            if angle > cfg.flexion_threshold + 10:
                return "Curl higher - full range of motion"
            return "Good - now lower slowly"
        
        # Feedback for DESCENDING
        if self.state == BicepCurlState.DESCENDING:
            if angle < cfg.extension_threshold - 20:
                return "Control the descent"
            return "Lower all the way down"
        
        return None
    
    def get_rep_metrics(self) -> List[Dict[str, Any]]:
        """Get metrics for all completed repetitions."""
        return self._rep_metrics.copy()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the session."""
        if not self._rep_metrics:
            return {
                'exercise': 'bicep_curl',
                'total_reps': 0,
                'left_arm_reps': 0,
                'right_arm_reps': 0,
                'both_arms_reps': 0,
                'avg_range_of_motion': 0,
                'avg_duration': 0,
                'full_range_reps': 0,
                'partial_reps': 0,
                'very_partial_reps': 0,
                'reps_with_form_issues': 0,
                'detection_quality': 0
            }
        
        # Count by arm
        arm_counts = {'left': 0, 'right': 0, 'both': 0}
        quality_counts = {'full_range': 0, 'partial': 0, 'very_partial': 0}
        reps_with_issues = 0
        
        for rep in self._rep_metrics:
            arm_counts[rep['arm_used']] += 1
            quality_counts[rep['depth_quality']] += 1
            if rep['form_issues']:
                reps_with_issues += 1
        
        # Calculate averages
        avg_rom = np.mean([r['range_of_motion'] for r in self._rep_metrics])
        avg_duration = np.mean([r['duration'] for r in self._rep_metrics])
        
        detection_quality = (self._total_valid_frames / max(1, self._total_frames)) * 100
        
        return {
            'exercise': 'bicep_curl',
            'total_reps': len(self._rep_metrics),
            'left_arm_reps': arm_counts['left'],
            'right_arm_reps': arm_counts['right'],
            'both_arms_reps': arm_counts['both'],
            'avg_range_of_motion': round(avg_rom, 1),
            'avg_duration': round(avg_duration, 2),
            'full_range_reps': quality_counts['full_range'],
            'partial_reps': quality_counts['partial'],
            'very_partial_reps': quality_counts['very_partial'],
            'reps_with_form_issues': reps_with_issues,
            'detection_quality': round(detection_quality, 1)
        }