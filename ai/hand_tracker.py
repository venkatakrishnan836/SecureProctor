"""
Hand Tracker — Detects hands near the ear (possible hidden earphone)
using MediaPipe HandLandmarker.

Method: Detect hand landmarks, compute palm center position, compare
with ear positions derived from face landmarks. Flag if hand stays
near ear for sustained periods.

Honest limitations:
- False positives: scratching face, adjusting hair, resting chin on hand.
- At 2-second sampling, brief hand-to-ear touches may be missed.
- MediaPipe HandLandmarker occasionally misdetects in low lighting.
"""

import os
import urllib.request
import numpy as np

from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import hand_landmarker as hand_landmarker_module
from mediapipe.tasks.python.vision.core import image as image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_module

BaseOptions = base_options_module.BaseOptions
HandLandmarker = hand_landmarker_module.HandLandmarker
HandLandmarkerOptions = hand_landmarker_module.HandLandmarkerOptions
VisionTaskRunningMode = running_mode_module.VisionTaskRunningMode
ImageFormat = image_module.ImageFormat

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Face landmark indices near ears
LEFT_EAR = 234
RIGHT_EAR = 454

# Hand landmark indices
WRIST = 0
MIDDLE_FINGER_MCP = 9


def _get_model_path():
    cache_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".mediapipe",
    )
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "hand_landmarker.task")
    if not os.path.isfile(path):
        print("📥 Downloading hand landmarker model...")
        urllib.request.urlretrieve(HAND_MODEL_URL, path)
    return path


class HandTracker:
    """
    Detects hands and checks proximity to ears.
    Requires face landmarks (from GazeTracker) to locate ear positions.
    """

    def __init__(self, proximity_ratio=0.15):
        """
        Args:
            proximity_ratio: hand-to-ear distance threshold as fraction
                of frame width. 0.15 = 15% of frame width.
        """
        model_path = _get_model_path()
        base_options = BaseOptions(model_asset_path=model_path)
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=VisionTaskRunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
        )
        self._detector = HandLandmarker.create_from_options(options)
        self.proximity_ratio = proximity_ratio

    def detect(self, frame, face_landmarks=None):
        """
        Detect hands and check ear proximity.

        Args:
            frame: BGR image
            face_landmarks: MediaPipe face landmarks (for ear positions)

        Returns:
            list of dicts: [{'position': (x,y), 'near_ear': bool, 'ear_side': str}]
        """
        h, w = frame.shape[:2]
        rgb = frame[:, :, ::-1].copy()
        mp_image = image_module.Image(image_format=ImageFormat.SRGB, data=rgb)

        try:
            results = self._detector.detect(mp_image)
        except Exception:
            return []

        if not results.hand_landmarks:
            return []

        # Get ear positions from face landmarks
        ear_positions = {}
        if face_landmarks:
            try:
                ear_positions["left"] = (
                    face_landmarks[LEFT_EAR].x * w,
                    face_landmarks[LEFT_EAR].y * h,
                )
                ear_positions["right"] = (
                    face_landmarks[RIGHT_EAR].x * w,
                    face_landmarks[RIGHT_EAR].y * h,
                )
            except (IndexError, AttributeError):
                pass

        threshold = w * self.proximity_ratio
        hands = []

        for hand_lms in results.hand_landmarks:
            # Palm center = midpoint between wrist and middle finger MCP
            palm_x = (hand_lms[WRIST].x + hand_lms[MIDDLE_FINGER_MCP].x) / 2 * w
            palm_y = (hand_lms[WRIST].y + hand_lms[MIDDLE_FINGER_MCP].y) / 2 * h

            near_ear = False
            ear_side = ""

            for side, (ex, ey) in ear_positions.items():
                dist = np.sqrt((palm_x - ex) ** 2 + (palm_y - ey) ** 2)
                if dist < threshold:
                    near_ear = True
                    ear_side = side
                    break

            hands.append({
                "position": (round(palm_x), round(palm_y)),
                "near_ear": near_ear,
                "ear_side": ear_side,
            })

        return hands

    def close(self):
        if hasattr(self._detector, "close"):
            self._detector.close()
