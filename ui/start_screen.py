"""
Start Screen — Premium launch UI for SecureProctor.
Collects exam URL and admin password, runs system check,
then emits start_requested with reference frame.
"""

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QGraphicsDropShadowEffect, QFrame,
)
from PyQt6.QtCore import Qt, pyqtSignal, QSize
from PyQt6.QtGui import QFont, QColor, QLinearGradient, QPainter, QBrush

from ui.system_check import SystemCheckDialog


class GradientBackground(QWidget):
    """Full-window widget with a painted gradient background."""

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        grad = QLinearGradient(0, 0, self.width(), self.height())
        grad.setColorAt(0.0, QColor("#0a0e1a"))
        grad.setColorAt(0.4, QColor("#0f1628"))
        grad.setColorAt(1.0, QColor("#141b2d"))
        painter.fillRect(self.rect(), QBrush(grad))
        painter.end()


class StartScreen(GradientBackground):
    """
    Emits `start_requested(url: str, password: str, reference_frame)`
    when user passes system check and clicks Start.
    """

    # Signal now includes reference frame (object) from system check
    start_requested = pyqtSignal(str, str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SecureProctor")
        self.setMinimumSize(520, 620)
        self.resize(520, 620)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # ---- Central card ----
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(420)
        card_layout = QVBoxLayout(card)
        card_layout.setSpacing(0)
        card_layout.setContentsMargins(40, 36, 40, 36)

        # Glow shadow
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(60)
        shadow.setColor(QColor(79, 70, 229, 80))
        shadow.setOffset(0, 8)
        card.setGraphicsEffect(shadow)

        # Shield icon
        icon = QLabel("🛡️")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFont(QFont("Segoe UI Emoji", 42))
        icon.setStyleSheet("background:transparent;")
        card_layout.addWidget(icon)
        card_layout.addSpacing(6)

        # Title
        title = QLabel("SecureProctor")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        title.setStyleSheet("color:#f1f5f9; background:transparent;")
        card_layout.addWidget(title)

        # Subtitle
        sub = QLabel("AI-Powered Examination Security")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet("color:#64748b; font-size:13px; background:transparent; margin-bottom:8px;")
        card_layout.addWidget(sub)

        card_layout.addSpacing(20)

        # Exam URL
        url_label = QLabel("Exam URL")
        url_label.setStyleSheet("color:#94a3b8; font-size:12px; font-weight:600; background:transparent; margin-bottom:4px;")
        card_layout.addWidget(url_label)

        self.url_input = QLineEdit()
        self.url_input.setPlaceholderText("https://exam.example.com")
        self.url_input.setObjectName("field")
        card_layout.addWidget(self.url_input)

        card_layout.addSpacing(16)

        # Admin Password
        pw_label = QLabel("Admin Password")
        pw_label.setStyleSheet("color:#94a3b8; font-size:12px; font-weight:600; background:transparent; margin-bottom:4px;")
        card_layout.addWidget(pw_label)

        self.pw_input = QLineEdit()
        self.pw_input.setPlaceholderText("Password to unlock / end exam")
        self.pw_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.pw_input.setObjectName("field")
        self.pw_input.setText("proctor123")
        card_layout.addWidget(self.pw_input)

        card_layout.addSpacing(8)

        # Error label
        self.error_label = QLabel()
        self.error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error_label.setStyleSheet("color:#ef4444; font-size:12px; background:transparent;")
        card_layout.addWidget(self.error_label)

        card_layout.addSpacing(12)

        # Start Exam button
        self.start_btn = QPushButton("  Start Exam  🔒")
        self.start_btn.setObjectName("startBtn")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.setFixedHeight(48)
        self.start_btn.clicked.connect(self._on_start)
        card_layout.addWidget(self.start_btn)

        card_layout.addSpacing(20)

        # Info strip
        info = QLabel(
            "🔒 Fullscreen lockdown · 🎥 Webcam + Screen recording\n"
            "🧠 11 AI modules · 📊 Trust Score tracking\n"
            "🛡️ Anti-spoofing · 👄 Lip detection · 🖐️ Hand tracking"
        )
        info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info.setWordWrap(True)
        info.setStyleSheet("color:#475569; font-size:11px; line-height:1.6; background:transparent;")
        card_layout.addWidget(info)

        card_layout.addSpacing(10)

        exit_hint = QLabel("Press  Ctrl + Shift + Q  during exam to unlock")
        exit_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        exit_hint.setStyleSheet(
            "color:#334155; font-size:11px; background:rgba(255,255,255,0.03);"
            "border:1px solid rgba(255,255,255,0.06); border-radius:6px; padding:8px;"
        )
        card_layout.addWidget(exit_hint)

        root.addWidget(card)

        # Footer
        footer = QLabel("SecureProctor v2.0 — 11 AI Detection Modules")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet("color:#1e293b; font-size:11px; background:transparent; margin-top:16px;")
        root.addWidget(footer)

        # Global stylesheet
        self.setStyleSheet("""
            #card {
                background: rgba(15, 23, 42, 0.85);
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 16px;
            }
            #field {
                background: rgba(2, 6, 23, 0.7);
                color: #f1f5f9;
                border: 2px solid rgba(255, 255, 255, 0.08);
                border-radius: 10px;
                padding: 12px 16px;
                font-size: 14px;
                font-family: 'Segoe UI', sans-serif;
                selection-background-color: #4f46e5;
            }
            #field:focus {
                border-color: #4f46e5;
            }
            #field::placeholder {
                color: #334155;
            }
            #startBtn {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4f46e5, stop:1 #7c3aed);
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 15px;
                font-weight: bold;
                font-family: 'Segoe UI', sans-serif;
            }
            #startBtn:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #6366f1, stop:1 #8b5cf6);
            }
            #startBtn:pressed {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #4338ca, stop:1 #6d28d9);
            }
        """)

        self.url_input.returnPressed.connect(lambda: self.pw_input.setFocus())
        self.pw_input.returnPressed.connect(self._on_start)
        self.url_input.setFocus()

    def _on_start(self):
        url = self.url_input.text().strip()
        password = self.pw_input.text().strip()

        if not url:
            self.error_label.setText("⚠️  Please enter the exam URL")
            self.url_input.setFocus()
            return

        if not url.startswith(("http://", "https://")):
            self.error_label.setText("⚠️  URL must start with http:// or https://")
            self.url_input.setFocus()
            return

        if not password:
            self.error_label.setText("⚠️  Please set an admin password")
            self.pw_input.setFocus()
            return

        if len(password) < 4:
            self.error_label.setText("⚠️  Password must be at least 4 characters")
            self.pw_input.setFocus()
            return

        self.error_label.clear()

        # Run system check before starting
        check_dialog = SystemCheckDialog(self)
        if check_dialog.exec():
            reference_frame = check_dialog.reference_frame
            self.start_requested.emit(url, password, reference_frame)
        else:
            self.error_label.setText("⚠️  System check cancelled")
