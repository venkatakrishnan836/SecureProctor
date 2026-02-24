"""
Object Detection — Detects phones, books, and other cheating aids using YOLO26.
Uses the pretrained COCO model (no custom training needed).
Weights auto-download on first run (~6MB) via ultralytics.

YOLO26 improvements over YOLOv8:
  - End-to-end NMS-free inference (dual-head architecture)
  - Better small-object detection
  - Faster and more accurate at the same model size
"""

import os
from ultralytics import YOLO

# COCO class IDs we care about
# NOTE: laptop (63) intentionally excluded — always visible in webcam during exam
TARGET_OBJECTS = {
    67: "cell phone",
    73: "book",
}

# Auto-download location
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_DIR = os.path.join(_PROJECT_ROOT, ".models")


def _get_yolo_path():
    """Resolve YOLO model path. Uses bundled file or auto-downloads."""
    os.makedirs(_MODEL_DIR, exist_ok=True)
    # Check project root first (backward compat with bundled weights)
    bundled = os.path.join(_PROJECT_ROOT, "yolo26n.pt")
    if os.path.isfile(bundled):
        return bundled
    # Otherwise use cache dir — ultralytics auto-downloads if missing
    return os.path.join(_MODEL_DIR, "yolo26n.pt")


class ObjectDetector:
    def __init__(self, confidence=0.6):
        """
        Args:
            confidence: minimum detection confidence (0-1)
        """
        # yolo26n = nano model — fast, lightweight, ~6MB
        # Auto-downloads on first run if not present
        self.model = YOLO(_get_yolo_path())
        self.confidence = confidence

    def detect(self, frame):
        """
        Detect suspicious objects in a BGR frame.
        Returns list of {'label': str, 'confidence': float, 'bbox': [x1,y1,x2,y2]}
        """
        results = self.model(frame, verbose=False, conf=self.confidence)

        detected = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id in TARGET_OBJECTS:
                    detected.append({
                        'label': TARGET_OBJECTS[cls_id],
                        'confidence': round(float(box.conf[0]), 2),
                        'bbox': [int(x) for x in box.xyxy[0].tolist()]
                    })

        return detected
