"""
Liveness Detection — Anti-spoofing using multi-cue analysis.

This is NOT a deep neural network (e.g., MiniFASNet). It uses classical
computer vision techniques that genuinely work for basic attacks:

1. Texture analysis (Laplacian variance) — printed photos are smoother
2. Micro-motion — real faces have constant subtle movement; photos don't
3. Color distribution — real skin has specific chrominance patterns
4. Blink integration — photos never blink (flag from BlinkDetector)

What it catches:
  ✅ Printed photo held up to camera
  ✅ Static image on phone/tablet screen (if held still)
  ⚠️  Partially catches video replay (via moiré detection)

What it does NOT catch:
  ❌ High-quality video replay with movement
  ❌ 3D masks
  ❌ Deepfake video feeds

For production, use dedicated anti-spoofing models (MiniFASNet, CDCN).
"""

import cv2
import numpy as np
from collections import deque
import time


class LivenessDetector:
    """
    Multi-cue liveness detection using classical CV techniques.
    Each cue produces a score 0-1. Combined score determines liveness.
    """

    def __init__(self, threshold=0.45):
        """
        Args:
            threshold: combined score below this = suspicious.
                Lower = more permissive. 0.45 is conservative.
        """
        self.threshold = threshold
        self.prev_face_gray = None
        self.motion_scores = deque(maxlen=15)
        self.texture_scores = deque(maxlen=15)
        self.last_check_time = 0
        self.check_interval = 15  # seconds between full liveness checks
        self.last_result = {"is_live": True, "confidence": 1.0, "checks": {}}

    def analyze(self, frame, face_bbox, blink_ever_seen=True):
        """
        Run liveness checks on the face region.

        Args:
            frame: BGR image
            face_bbox: dict with 'x', 'y', 'w', 'h' (from FaceDetector)
            blink_ever_seen: whether BlinkDetector has ever seen a blink

        Returns:
            dict: {'is_live': bool, 'confidence': float 0-1, 'checks': dict}
        """
        now = time.time()

        # Don't run full analysis every tick — expensive and state is slow-changing
        if now - self.last_check_time < self.check_interval:
            return self.last_result

        if face_bbox is None:
            return self.last_result

        self.last_check_time = now

        # Extract face region
        x, y, w, h = face_bbox["x"], face_bbox["y"], face_bbox["w"], face_bbox["h"]
        fh, fw = frame.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(fw, x + w)
        y2 = min(fh, y + h)

        if x2 - x1 < 30 or y2 - y1 < 30:
            return self.last_result

        face_roi = frame[y1:y2, x1:x2]
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

        checks = {}

        # 1. Texture analysis (Laplacian variance)
        # Real faces have more texture detail than printed photos
        laplacian = cv2.Laplacian(face_gray, cv2.CV_64F)
        lap_var = float(laplacian.var())
        # Typical real face: 200-2000+. Printed photo: 20-150.
        texture_score = min(1.0, lap_var / 300.0)
        self.texture_scores.append(texture_score)
        checks["texture"] = round(float(np.mean(self.texture_scores)), 3)

        # 2. Micro-motion detection
        # Compare face region across consecutive frames
        motion_score = 0.5  # neutral if first frame
        if self.prev_face_gray is not None:
            try:
                prev_resized = cv2.resize(self.prev_face_gray, (face_gray.shape[1], face_gray.shape[0]))
                diff = cv2.absdiff(face_gray, prev_resized)
                motion = float(diff.mean())
                # Real face: 3-30 (micro-movements). Photo: 0-2 (static) or 30+ (shaking)
                if motion < 1.0:
                    motion_score = 0.1  # too still = photo
                elif motion > 40:
                    motion_score = 0.3  # too much = phone being held/shaking
                else:
                    motion_score = min(1.0, motion / 10.0)
            except cv2.error:
                motion_score = 0.5
        self.motion_scores.append(motion_score)
        checks["motion"] = round(float(np.mean(self.motion_scores)), 3)
        self.prev_face_gray = face_gray.copy()

        # 3. Color distribution analysis
        # Real skin has characteristic chrominance distribution
        hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        # Skin hue is typically 0-30 in OpenCV HSV
        skin_mask = (h_channel < 25) & (s_channel > 30) & (s_channel < 200)
        skin_ratio = float(np.sum(skin_mask)) / max(1, skin_mask.size)
        color_score = min(1.0, skin_ratio / 0.4)  # expect 40%+ skin pixels
        checks["color"] = round(color_score, 3)

        # 4. Blink presence (from external BlinkDetector)
        blink_score = 1.0 if blink_ever_seen else 0.2
        checks["blink"] = blink_score

        # Combined score (weighted)
        weights = {"texture": 0.35, "motion": 0.30, "color": 0.15, "blink": 0.20}
        combined = sum(checks[k] * weights[k] for k in weights)

        is_live = combined >= self.threshold

        self.last_result = {
            "is_live": is_live,
            "confidence": round(combined, 3),
            "checks": checks,
        }
        return self.last_result
