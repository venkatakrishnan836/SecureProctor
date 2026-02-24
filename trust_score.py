"""
Trust Score — Real-time integrity score that decays with violations
and slowly recovers during clean periods.

Starts at 100. Each violation type has a fixed penalty. If no violations
occur for 60 seconds, score recovers +1/tick (max 100).

The full timeline is recorded for the HTML report chart.
"""

import time
from datetime import datetime


# Penalty per violation type (points deducted from score)
PENALTIES = {
    "KEY_VIOLATION":     5,
    "GAZE_AWAY":         3,
    "NO_FACE":           5,
    "HEAD_TURN":         3,
    "LIP_MOVEMENT":      4,
    "BLINK_ANOMALY":     3,
    "HAND_NEAR_EAR":     5,
    "OBJECT_DETECTED":  15,
    "MULTIPLE_FACES":   15,
    "FACE_MISMATCH":    20,
    "LIVENESS_FAIL":    25,
    "BEHAVIOR_ANOMALY": 10,
    "APPEARANCE_CHANGE":12,
}

DEFAULT_PENALTY = 5


class TrustScore:
    """
    Tracks a 0-100 trust score that decays with violations.
    Records a timeline for report visualization.
    """

    def __init__(self):
        self.score = 100.0
        self.timeline = []
        self.start_time = time.time()
        self.last_violation_time = time.time()
        self.recovery_rate = 1.0       # points per recovery tick
        self.recovery_cooldown = 60    # seconds of no violations before recovery

        # Record initial state
        self._record("SESSION_START", "Exam started")

    def penalize(self, violation_type, message=""):
        """Deduct points for a violation."""
        penalty = PENALTIES.get(violation_type, DEFAULT_PENALTY)
        self.score = max(0.0, self.score - penalty)
        self.last_violation_time = time.time()
        self._record(violation_type, f"-{penalty} pts: {message}")

    def tick(self):
        """
        Call every AI tick. Handles gradual score recovery.
        """
        now = time.time()
        if now - self.last_violation_time >= self.recovery_cooldown:
            if self.score < 100.0:
                self.score = min(100.0, self.score + self.recovery_rate)
                self._record("RECOVERY", f"+{self.recovery_rate} (clean period)")

    def get_score(self):
        return round(self.score, 1)

    def get_risk_level(self):
        if self.score >= 85:
            return "CLEAN", "#10b981"
        if self.score >= 65:
            return "LOW", "#3b82f6"
        if self.score >= 40:
            return "MEDIUM", "#f59e0b"
        return "HIGH", "#ef4444"

    def get_timeline(self):
        """Return timeline data for report. List of dicts."""
        return list(self.timeline)

    def get_session_duration(self):
        """Return total session duration in seconds."""
        return time.time() - self.start_time

    def finalize(self):
        """Call at session end."""
        self._record("SESSION_END", "Exam ended")

    def _record(self, event, message):
        elapsed = time.time() - self.start_time
        self.timeline.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "elapsed": round(elapsed, 1),
            "score": round(self.score, 1),
            "event": event,
            "message": message,
        })
