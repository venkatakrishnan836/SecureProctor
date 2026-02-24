"""
Head Pose Estimation — Detects if the student is turning their head
away from the screen using MediaPipe face landmarks + solvePnP.

Detects: head turned left/right, looking up/down, head tilted.
Uses 6-point facial landmark model for accurate 3D pose estimation.
"""

import cv2
import numpy as np


# 3D model points of a generic face (in arbitrary units)
# These correspond to: nose tip, chin, left eye corner, right eye corner,
# left mouth corner, right mouth corner
MODEL_POINTS = np.array([
    (0.0,    0.0,    0.0),      # Nose tip
    (0.0,   -330.0, -65.0),     # Chin
    (-225.0, 170.0, -135.0),    # Left eye left corner
    (225.0,  170.0, -135.0),    # Right eye right corner
    (-150.0, -150.0, -125.0),   # Left mouth corner
    (150.0,  -150.0, -125.0),   # Right mouth corner
], dtype=np.float64)

# MediaPipe landmark indices for the 6 points above
LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


class HeadPoseEstimator:
    """
    Estimates head orientation (yaw, pitch, roll) from face landmarks.
    Returns angles in degrees:
      - yaw:   negative = looking left, positive = looking right
      - pitch: negative = looking down, positive = looking up  
      - roll:  head tilt
    """

    def __init__(self, yaw_threshold=25, pitch_threshold=20):
        """
        Args:
            yaw_threshold: degrees of head turn before flagging (left/right)
            pitch_threshold: degrees of head tilt before flagging (up/down)
        """
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self._camera_matrix = None

    def _get_camera_matrix(self, h, w):
        """Approximate camera intrinsics from frame dimensions."""
        if self._camera_matrix is None or self._camera_matrix[0, 2] != w / 2:
            focal_length = w
            center = (w / 2, h / 2)
            self._camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float64)
        return self._camera_matrix

    def estimate(self, frame, landmarks):
        """
        Estimate head pose from MediaPipe face landmarks.

        Args:
            frame: BGR image (for dimensions only)
            landmarks: list of MediaPipe NormalizedLandmark objects

        Returns:
            dict with 'yaw', 'pitch', 'roll' (degrees),
            'direction' ('center', 'left', 'right', 'up', 'down'),
            or None if estimation fails.
        """
        h, w = frame.shape[:2]

        # Extract 2D image points from landmarks
        image_points = np.array([
            (landmarks[idx].x * w, landmarks[idx].y * h)
            for idx in LANDMARK_IDS
        ], dtype=np.float64)

        camera_matrix = self._get_camera_matrix(h, w)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vec, translation_vec = cv2.solvePnP(
            MODEL_POINTS, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            return None

        # Convert rotation vector to rotation matrix, then to Euler angles
        rotation_mat, _ = cv2.Rodrigues(rotation_vec)

        # RQDecomp3x3 extracts Euler angles directly from a 3x3 rotation matrix
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_mat)

        # angles = [pitch, yaw, roll] in degrees
        pitch = float(angles[0])
        yaw = float(angles[1])
        roll = float(angles[2])

        # Determine direction
        direction = "center"
        if abs(yaw) > self.yaw_threshold:
            direction = "right" if yaw > 0 else "left"
        elif abs(pitch) > self.pitch_threshold:
            direction = "up" if pitch > 0 else "down"

        return {
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
            "direction": direction,
        }
