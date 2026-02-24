"""
Gaze Tracker — Tracks where the student is looking using MediaPipe FaceLandmarker Tasks API (iris landmarks).
"""

import os
import urllib.request
import numpy as np

from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import face_landmarker as face_landmarker_module
from mediapipe.tasks.python.vision.core import image as image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_module

BaseOptions = base_options_module.BaseOptions
FaceLandmarker = face_landmarker_module.FaceLandmarker
FaceLandmarkerOptions = face_landmarker_module.FaceLandmarkerOptions
VisionTaskRunningMode = running_mode_module.VisionTaskRunningMode
ImageFormat = image_module.ImageFormat

# Official face-landmarker model bundle with iris refinement
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def _get_model_path():
    """Download model to a cache file if needed; return local path."""
    cache_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".mediapipe",
    )
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "face_landmarker.task")
    if not os.path.isfile(path):
        print("📥 Downloading face landmarker model...")
        urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, path)
    return path


class GazeTracker:
    def __init__(self):
        model_path = _get_model_path()
        base_options = BaseOptions(model_asset_path=model_path)
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=VisionTaskRunningMode.IMAGE,
            num_faces=1,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

        # MediaPipe iris landmark indices (same as legacy face_mesh)
        self.LEFT_IRIS = [468, 469, 470, 471, 472]
        self.RIGHT_IRIS = [473, 474, 475, 476, 477]
        self.LEFT_EYE_INNER = 133
        self.LEFT_EYE_OUTER = 33
        self.RIGHT_EYE_INNER = 362
        self.RIGHT_EYE_OUTER = 263

    def track(self, frame):
        """
        Track gaze direction from a BGR frame.
        Returns dict with:
            'direction': 'center'|'left'|'right'|'down'
            'horizontal_ratio': float
            'landmarks': raw MediaPipe landmarks (for reuse by lip/blink/head_pose)
            'frame_dims': (h, w) tuple
        or None if no face detected.
        """
        rgb = frame[:, :, ::-1].copy()
        mp_image = image_module.Image(image_format=ImageFormat.SRGB, data=rgb)
        results = self._landmarker.detect(mp_image)

        if not results.face_landmarks:
            return None

        landmarks = results.face_landmarks[0]
        h, w = frame.shape[:2]

        # Get iris centers
        left_iris = np.mean(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in self.LEFT_IRIS],
            axis=0,
        )
        right_iris = np.mean(
            [(landmarks[i].x * w, landmarks[i].y * h) for i in self.RIGHT_IRIS],
            axis=0,
        )

        # Get eye corners for ratio calculation
        left_outer = (
            landmarks[self.LEFT_EYE_OUTER].x * w,
            landmarks[self.LEFT_EYE_OUTER].y * h,
        )
        left_inner = (
            landmarks[self.LEFT_EYE_INNER].x * w,
            landmarks[self.LEFT_EYE_INNER].y * h,
        )

        # Horizontal ratio: 0=left edge, 0.5=center, 1=right edge
        eye_width = abs(left_inner[0] - left_outer[0])
        if eye_width == 0:
            return None

        iris_ratio = (left_iris[0] - left_outer[0]) / eye_width

        # Determine horizontal direction (wide thresholds to avoid false positives)
        if iris_ratio < 0.25:
            direction = "right"  # Mirrored in webcam
        elif iris_ratio > 0.75:
            direction = "left"
        else:
            direction = "center"

        # Vertical check: nose tip vs eye level
        # Threshold is generous (0.18) because laptop users naturally look
        # slightly downward at the screen — 0.08 caused constant false alarms.
        nose_tip_y = landmarks[1].y
        eye_level_y = (landmarks[33].y + landmarks[263].y) / 2
        vertical_diff = nose_tip_y - eye_level_y

        if vertical_diff > 0.18:
            direction = "down"

        return {
            "direction": direction,
            "horizontal_ratio": round(iris_ratio, 3),
            "landmarks": landmarks,
            "frame_dims": (h, w),
        }

    def close(self):
        if hasattr(self._landmarker, "close"):
            self._landmarker.close()
