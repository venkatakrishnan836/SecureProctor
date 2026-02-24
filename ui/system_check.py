"""
Pre-Exam System Check — Verifies camera, lighting, and face detection
before starting the exam. Shows live webcam preview with real-time
status indicators.

Checks:
  1. Camera: is webcam accessible and returning frames?
  2. Lighting: is frame brightness/contrast adequate?
  3. Face: is exactly one face detected and clearly visible?

On success, captures a reference frame for face verification.
"""

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QProgressBar,
)
from PyQt6.QtCore import Qt, QTimer, QSize
from PyQt6.QtGui import QFont, QImage, QPixmap, QColor

from ai.face_detect import FaceDetector


class SystemCheckDialog(QDialog):
    """
    Modal dialog that runs pre-exam system checks.
    Returns the reference frame on accept.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("System Check")
        self.setFixedSize(640, 560)
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint
        )
        self.reference_frame = None
        self.cap = None
        self.face_detector = FaceDetector(min_confidence=0.6)

        self._build_ui()
        self._start_camera()

    def _build_ui(self):
        self.setStyleSheet("""
            QDialog {
                background: #0f1628;
            }
            QLabel {
                color: #f1f5f9;
                font-family: 'Segoe UI', sans-serif;
                background: transparent;
            }
            QPushButton#startBtn {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #4f46e5, stop:1 #7c3aed);
                color: white; border: none; border-radius: 10px;
                padding: 12px 30px; font-size: 14px; font-weight: bold;
            }
            QPushButton#startBtn:hover {
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0,
                    stop:0 #6366f1, stop:1 #8b5cf6);
            }
            QPushButton#startBtn:disabled {
                background: #1e293b; color: #475569;
            }
            QPushButton#retryBtn {
                background: transparent; color: #94a3b8;
                border: 2px solid #334155; border-radius: 8px;
                padding: 10px 20px; font-size: 13px;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(24, 20, 24, 20)

        # Title
        title = QLabel("🔍 Pre-Exam System Check")
        title.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        subtitle = QLabel("Verifying camera, lighting, and face detection")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("color: #64748b; font-size: 12px;")
        layout.addWidget(subtitle)

        # Camera preview
        self.preview = QLabel()
        self.preview.setFixedSize(560, 320)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setStyleSheet(
            "background: #020617; border: 2px solid #1e293b; border-radius: 12px;"
        )
        layout.addWidget(self.preview, alignment=Qt.AlignmentFlag.AlignCenter)

        # Status indicators
        status_frame = QFrame()
        status_layout = QHBoxLayout(status_frame)
        status_layout.setSpacing(20)

        self.camera_status = self._make_status("📷 Camera")
        self.lighting_status = self._make_status("💡 Lighting")
        self.face_status = self._make_status("👤 Face")

        for label in [self.camera_status, self.lighting_status, self.face_status]:
            status_layout.addWidget(label)
        layout.addWidget(status_frame)

        # Buttons
        btn_layout = QHBoxLayout()
        retry = QPushButton("Retry")
        retry.setObjectName("retryBtn")
        retry.clicked.connect(self._restart_camera)
        btn_layout.addWidget(retry)

        self.start_btn = QPushButton("  Continue to Exam  🔒")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setEnabled(False)
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.accept)
        btn_layout.addWidget(self.start_btn)
        layout.addLayout(btn_layout)

    def _make_status(self, label_text):
        label = QLabel(f"⏳ {label_text}")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            "font-size: 13px; padding: 8px 12px;"
            "background: rgba(255,255,255,0.03);"
            "border: 1px solid rgba(255,255,255,0.06); border-radius: 8px;"
        )
        return label

    def _start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.camera_status.setText("❌ Camera — Not found")
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Warmup
        for _ in range(10):
            self.cap.read()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._update)
        self.timer.start(200)  # 5 FPS updates

    def _restart_camera(self):
        if self.cap:
            self.cap.release()
        self._start_camera()

    def _update(self):
        if not self.cap or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            self.camera_status.setText("❌ Camera — No frames")
            return

        self.camera_status.setText("✅ Camera — Working")

        # Lighting check
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())

        if brightness < 50:
            self.lighting_status.setText("❌ Lighting — Too dark")
            lighting_ok = False
        elif brightness > 230:
            self.lighting_status.setText("❌ Lighting — Too bright")
            lighting_ok = False
        elif contrast < 20:
            self.lighting_status.setText("⚠️ Lighting — Low contrast")
            lighting_ok = True  # still allow
        else:
            self.lighting_status.setText("✅ Lighting — Good")
            lighting_ok = True

        # Face detection
        faces = self.face_detector.detect(frame)
        face_ok = False

        if len(faces) == 0:
            self.face_status.setText("❌ Face — Not detected")
        elif len(faces) > 1:
            self.face_status.setText("⚠️ Face — Multiple faces")
        else:
            self.face_status.setText("✅ Face — Enrolled")
            self.reference_frame = frame.copy()
            face_ok = True

            # Draw green rectangle around detected face
            f = faces[0]
            cv2.rectangle(
                frame,
                (f["x"], f["y"]),
                (f["x"] + f["w"], f["y"] + f["h"]),
                (0, 255, 0), 2,
            )

        self.start_btn.setEnabled(lighting_ok and face_ok)

        # Show preview
        display = cv2.resize(frame, (560, 320))
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qi = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        self.preview.setPixmap(QPixmap.fromImage(qi))

    def closeEvent(self, event):
        self._cleanup()
        super().closeEvent(event)

    def reject(self):
        self._cleanup()
        super().reject()

    def accept(self):
        if hasattr(self, "timer"):
            self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.face_detector.close()
        super().accept()

    def _cleanup(self):
        if hasattr(self, "timer"):
            self.timer.stop()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.face_detector.close()
