"""
Face Detection — Detects presence and count of faces using MediaPipe Tasks API.
Uses BlazeFace short-range model (compatible with mediapipe 0.10+ tasks API).
"""

import os
import urllib.request

from mediapipe.tasks.python.core import base_options as base_options_module
from mediapipe.tasks.python.vision import face_detector as face_detector_module
from mediapipe.tasks.python.vision.core import image as image_module
from mediapipe.tasks.python.vision.core import vision_task_running_mode as running_mode_module

BaseOptions = base_options_module.BaseOptions
MpFaceDetector = face_detector_module.FaceDetector
FaceDetectorOptions = face_detector_module.FaceDetectorOptions
VisionTaskRunningMode = running_mode_module.VisionTaskRunningMode
ImageFormat = image_module.ImageFormat

# Official short-range BlazeFace model (same as legacy solutions short-range)
FACE_DETECTION_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite"
)


def _get_model_path():
    """Download model to a cache file if needed; return local path."""
    cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".mediapipe")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "blaze_face_short_range.tflite")
    if not os.path.isfile(path):
        urllib.request.urlretrieve(FACE_DETECTION_MODEL_URL, path)
    return path


class FaceDetector:
    def __init__(self, min_confidence=0.7):
        model_path = _get_model_path()
        base_options = BaseOptions(model_asset_path=model_path)
        options = FaceDetectorOptions(
            base_options=base_options,
            running_mode=VisionTaskRunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self._detector = MpFaceDetector.create_from_options(options)

    def detect(self, frame):
        """
        Detect faces in a BGR frame.
        Returns list of dicts: [{'x', 'y', 'w', 'h', 'confidence'}]
        """
        rgb = frame[:, :, ::-1].copy()
        mp_image = image_module.Image(image_format=ImageFormat.SRGB, data=rgb)
        results = self._detector.detect(mp_image)

        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.bounding_box
                score = detection.categories[0].score if detection.categories else 0.0
                faces.append({
                    "x": bbox.origin_x,
                    "y": bbox.origin_y,
                    "w": bbox.width,
                    "h": bbox.height,
                    "confidence": round(float(score), 2),
                })
        return faces

    def close(self):
        if hasattr(self._detector, "close"):
            self._detector.close()
