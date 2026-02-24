"""
Face Verification — Verifies the exam taker is the same person throughout.
Uses dlib directly (via dlib-bin) to avoid face_recognition wrapper incompatibility.
"""

import dlib
import numpy as np

# Load model files supplied by face_recognition_models package
import face_recognition_models

_detector = dlib.get_frontal_face_detector()
_predictor = dlib.shape_predictor(
    face_recognition_models.pose_predictor_model_location()
)
_encoder = dlib.face_recognition_model_v1(
    face_recognition_models.face_recognition_model_location()
)


def _face_encodings(rgb):
    """
    Compute 128-D face encodings from an RGB numpy array using dlib directly.
    Returns a list of numpy arrays (one per detected face).
    """
    rects = _detector(rgb, 1)   # upsample once
    encodings = []
    for rect in rects:
        shape = _predictor(rgb, rect)
        # Call with keyword args for dlib-bin 20 compatibility
        descriptor = _encoder.compute_face_descriptor(
            img=rgb, face=shape, num_jitters=1, padding=0.25
        )
        encodings.append(np.array(descriptor))
    return encodings


def _face_distance(known, unknown):
    """Euclidean distance between two 128-D face encodings."""
    return float(np.linalg.norm(known - unknown))


class FaceVerifier:
    def __init__(self, threshold=0.6):
        """
        Args:
            threshold: face distance threshold. Lower = stricter matching.
                       0.6 is standard, 0.5 is strict.
        """
        self.reference_encoding = None
        self.threshold = threshold

    def has_reference(self):
        return self.reference_encoding is not None

    def set_reference(self, frame):
        """
        Capture reference face from the first webcam frame.
        Call this once at exam start.
        Returns True if a face was found and stored.
        """
        rgb = frame[:, :, ::-1].copy()  # BGR → RGB, contiguous
        encodings = _face_encodings(rgb)

        if encodings:
            self.reference_encoding = encodings[0]
            return True
        return False

    def verify(self, frame):
        """
        Compare current frame against reference face.
        Returns (is_match: bool, confidence: float 0-100)
        """
        if self.reference_encoding is None:
            return True, 100.0

        rgb = frame[:, :, ::-1].copy()
        encodings = _face_encodings(rgb)

        if not encodings:
            # dlib couldn't find a face to encode — don't flag as mismatch.
            # The NO_FACE violation from face_detect.py already handles this.
            return True, 100.0

        distance = _face_distance(self.reference_encoding, encodings[0])

        confidence = max(0, (1 - distance) * 100)
        is_match = distance <= self.threshold

        return is_match, round(confidence, 1)
