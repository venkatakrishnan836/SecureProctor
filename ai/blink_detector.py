"""
Blink Detector — Tracks Eye Aspect Ratio (EAR) to detect blink anomalies.

Method: Compute EAR from MediaPipe eye landmarks each tick. Track EAR
statistics over a sliding window. Flag anomalies based on EAR patterns.

Honest limitations:
- At 2-second sampling, individual blinks (~300ms) CANNOT be reliably
  counted. Instead we track EAR statistics as a proxy:
  - Consistently high EAR + low variance → eyes always open → possible photo
  - Consistently low EAR → eyes frequently closed → drowsiness or looking down
  - Normal EAR with natural variance → healthy blinking pattern
- For accurate blink counting, a 30+ FPS stream is needed.

Reference: Soukupová & Čech, "Real-Time Eye Blink Detection using
Facial Landmarks" (CVWW 2016).
"""

import numpy as np
from collections import deque
import time

# MediaPipe FaceLandmarker eye landmark indices
# Left eye
L_EYE_OUTER = 33
L_EYE_INNER = 133
L_EYE_UPPER1 = 160
L_EYE_UPPER2 = 158
L_EYE_LOWER1 = 144
L_EYE_LOWER2 = 153

# Right eye
R_EYE_OUTER = 263
R_EYE_INNER = 362
R_EYE_UPPER1 = 387
R_EYE_UPPER2 = 385
R_EYE_LOWER1 = 373
R_EYE_LOWER2 = 380


def _dist(landmarks, i, j, w, h):
    dx = (landmarks[i].x - landmarks[j].x) * w
    dy = (landmarks[i].y - landmarks[j].y) * h
    return np.sqrt(dx * dx + dy * dy)


def _ear(landmarks, outer, inner, upper1, upper2, lower1, lower2, w, h):
    """Compute Eye Aspect Ratio for one eye."""
    vert1 = _dist(landmarks, upper1, lower1, w, h)
    vert2 = _dist(landmarks, upper2, lower2, w, h)
    horiz = _dist(landmarks, outer, inner, w, h)
    if horiz < 1:
        return 0.3  # default neutral
    return (vert1 + vert2) / (2.0 * horiz)


class BlinkDetector:
    """
    Tracks EAR over time to detect blink-related anomalies.
    Cannot count individual blinks at 2s sampling — tracks patterns instead.
    """

    # EAR thresholds (calibrated for MediaPipe landmarks)
    EAR_CLOSED = 0.18       # below this = eye closed
    EAR_NORMAL_LOW = 0.22
    EAR_NORMAL_HIGH = 0.35

    def __init__(self, window_size=30):
        """
        Args:
            window_size: ticks to track (~60s at 2s intervals)
        """
        self.ear_history = deque(maxlen=window_size)
        self.closed_count = 0      # ticks where EAR was below threshold
        self.last_anomaly_time = 0
        self.anomaly_cooldown = 30  # seconds between anomaly reports

    def analyze(self, landmarks, h, w):
        """
        Analyze eye state from landmarks.

        Returns:
            dict with 'ear', 'eyes_closed', 'anomaly' (str or None)
        """
        try:
            left = _ear(landmarks, L_EYE_OUTER, L_EYE_INNER,
                        L_EYE_UPPER1, L_EYE_UPPER2,
                        L_EYE_LOWER1, L_EYE_LOWER2, w, h)
            right = _ear(landmarks, R_EYE_OUTER, R_EYE_INNER,
                         R_EYE_UPPER1, R_EYE_UPPER2,
                         R_EYE_LOWER1, R_EYE_LOWER2, w, h)
            avg_ear = (left + right) / 2.0
            self.ear_history.append(avg_ear)

            eyes_closed = avg_ear < self.EAR_CLOSED
            if eyes_closed:
                self.closed_count += 1

            anomaly = self._check_anomaly(avg_ear)

            return {
                "ear": round(avg_ear, 4),
                "eyes_closed": eyes_closed,
                "anomaly": anomaly,
                "blink_seen": self.closed_count > 0,
            }
        except (IndexError, AttributeError):
            return None

    def _check_anomaly(self, current_ear):
        """Check for anomalous EAR patterns."""
        now = time.time()
        if now - self.last_anomaly_time < self.anomaly_cooldown:
            return None
        if len(self.ear_history) < 15:
            return None

        arr = np.array(self.ear_history)
        mean_ear = float(np.mean(arr))
        var_ear = float(np.var(arr))

        anomaly = None

        # Very low variance + high EAR → never blinking → possible photo/video
        if var_ear < 0.0003 and mean_ear > 0.28:
            anomaly = f"No blinking detected — EAR variance {var_ear:.5f} (possible static image)"

        # Eyes consistently closed → drowsiness or not paying attention
        elif mean_ear < self.EAR_CLOSED:
            anomaly = f"Eyes frequently closed — avg EAR {mean_ear:.3f}"

        if anomaly:
            self.last_anomaly_time = now
        return anomaly
