"""
Lip Movement Detection — Detects talking/whispering using Mouth Aspect
Ratio (MAR) from MediaPipe face landmarks.

Method: Track MAR variance over a sliding window. High variance means
rhythmic mouth opening/closing (talking). Sustained high MAR means
mouth held open (speaking or yawning).

Honest limitations:
- At 2-second sampling, rapid speech between samples is missed.
- Cannot distinguish talking from yawning or heavy breathing.
- Works best when face is directly facing camera.
"""

import numpy as np
from collections import deque

# MediaPipe FaceLandmarker mouth landmark indices
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_CORNER = 61
RIGHT_CORNER = 291


def _landmark_dist(landmarks, i, j, w, h):
    dx = (landmarks[i].x - landmarks[j].x) * w
    dy = (landmarks[i].y - landmarks[j].y) * h
    return np.sqrt(dx * dx + dy * dy)


class LipMovementDetector:
    """
    Detects sustained lip movement from face landmarks.
    Uses MAR variance over a sliding window — does NOT detect single words.
    """

    def __init__(self, variance_threshold=0.002, window_size=15):
        """
        Args:
            variance_threshold: MAR variance above this = talking.
            window_size: number of ticks in sliding window (~30s at 2s tick).
        """
        self.variance_threshold = variance_threshold
        self.mar_history = deque(maxlen=window_size)

    def analyze(self, landmarks, h, w):
        """
        Analyze lip movement from MediaPipe face landmarks.

        Args:
            landmarks: list of MediaPipe NormalizedLandmark objects
            h, w: frame dimensions

        Returns:
            dict with 'mar', 'variance', 'talking' or None on failure.
        """
        try:
            vertical = _landmark_dist(landmarks, UPPER_LIP, LOWER_LIP, w, h)
            horizontal = _landmark_dist(landmarks, LEFT_CORNER, RIGHT_CORNER, w, h)

            if horizontal < 1:
                return None

            mar = vertical / horizontal
            self.mar_history.append(mar)

            variance = float(np.var(self.mar_history)) if len(self.mar_history) >= 5 else 0.0
            talking = variance > self.variance_threshold and len(self.mar_history) >= 5

            return {
                "mar": round(mar, 4),
                "variance": round(variance, 6),
                "talking": talking,
            }
        except (IndexError, AttributeError):
            return None
