"""
Appearance Tracker — Lightweight person re-identification using color
histograms of the torso region.

This is NOT a deep ReID model (OSNet, MGN, etc.). It tracks the color
distribution of the exam-taker's clothing to detect if a different
person has replaced them.

Method: Crop the torso region (below the face bounding box), compute
an HSV color histogram, compare against the reference using correlation.

What it catches:
  ✅ Different person wearing clearly different clothing
  ✅ Major appearance changes (e.g., removing jacket)

What it does NOT catch:
  ❌ Two people wearing similar-colored clothing
  ❌ Subtle changes (rolling up sleeves)

Limitations:
  - Sensitive to lighting changes (can cause false positives)
  - Torso region estimation is approximate (depends on face bbox quality)
  - For production, use deep ReID embeddings (OSNet, torchreid)
"""

import cv2
import numpy as np
import time


class AppearanceTracker:
    """
    Tracks appearance consistency via torso color histograms.
    """

    def __init__(self, similarity_threshold=0.4, check_interval=30):
        """
        Args:
            similarity_threshold: histogram correlation below this = different person.
                Range: -1 to 1 (1=identical). 0.4 is permissive.
            check_interval: seconds between appearance checks.
        """
        self.similarity_threshold = similarity_threshold
        self.check_interval = check_interval
        self.reference_hist = None
        self.last_check_time = 0

    def _extract_torso(self, frame, face_bbox):
        """Estimate torso region below the face."""
        fh, fw = frame.shape[:2]
        fx, fy = face_bbox["x"], face_bbox["y"]
        face_w, face_h = face_bbox["w"], face_bbox["h"]

        # Torso: starts just below face, same width * 1.5, height = face_h * 1.5
        torso_x = max(0, fx - face_w // 4)
        torso_y = fy + face_h
        torso_w = min(fw - torso_x, int(face_w * 1.5))
        torso_h = min(fh - torso_y, int(face_h * 1.5))

        if torso_w < 20 or torso_h < 20 or torso_y >= fh:
            return None

        return frame[torso_y:torso_y + torso_h, torso_x:torso_x + torso_w]

    def _compute_hist(self, roi):
        """Compute normalized HSV histogram of a region."""
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist

    def set_reference(self, frame, face_bbox):
        """
        Capture reference appearance. Call once at exam start.
        Returns True if successful.
        """
        torso = self._extract_torso(frame, face_bbox)
        if torso is None:
            return False
        self.reference_hist = self._compute_hist(torso)
        return True

    def has_reference(self):
        return self.reference_hist is not None

    def check(self, frame, face_bbox):
        """
        Compare current appearance against reference.

        Returns:
            dict: {'consistent': bool, 'similarity': float} or None
        """
        now = time.time()
        if now - self.last_check_time < self.check_interval:
            return None  # skip this tick
        self.last_check_time = now

        if self.reference_hist is None or face_bbox is None:
            return None

        torso = self._extract_torso(frame, face_bbox)
        if torso is None:
            return None

        current_hist = self._compute_hist(torso)
        similarity = float(cv2.compareHist(
            self.reference_hist, current_hist, cv2.HISTCMP_CORREL
        ))

        return {
            "consistent": similarity >= self.similarity_threshold,
            "similarity": round(similarity, 3),
        }
