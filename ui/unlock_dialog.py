"""
Unlock Dialog — Password-protected exit from kiosk mode.
"""

from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QLineEdit,
    QPushButton, QHBoxLayout
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont


class UnlockDialog(QDialog):
    def __init__(self, password, parent=None):
        super().__init__(parent)
        self.password = password

        self.setWindowTitle("Proctor Unlock")
        self.setFixedSize(400, 300)
        self.setWindowFlags(
            Qt.WindowType.Dialog | Qt.WindowType.WindowStaysOnTopHint
        )

        self.setStyleSheet("""
            QDialog {
                background: #1a1a2e;
                border: 2px solid #0f3460;
                border-radius: 12px;
            }
            QLabel { color: white; font-family: 'Segoe UI', sans-serif; }
            QLineEdit {
                background: #0a0a15; color: white;
                border: 2px solid #0f3460; border-radius: 8px;
                padding: 12px; font-size: 14px;
                font-family: 'Segoe UI', sans-serif;
            }
            QLineEdit:focus { border-color: #e94560; }
            QPushButton#unlock {
                background: #e94560; color: white; border: none;
                border-radius: 8px; padding: 12px 30px;
                font-weight: bold; font-size: 13px;
            }
            QPushButton#unlock:hover { background: #c73659; }
            QPushButton#cancel {
                background: transparent; color: #888;
                border: 2px solid #333; border-radius: 8px;
                padding: 12px 30px; font-size: 13px;
            }
            QPushButton#cancel:hover { border-color: #555; color: #aaa; }
        """)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(40, 30, 40, 30)

        icon = QLabel("🔐")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFont(QFont("Segoe UI Emoji", 36))
        layout.addWidget(icon)

        title = QLabel("Proctor Unlock")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI", 18, QFont.Weight.Bold))
        layout.addWidget(title)

        subtitle = QLabel("Enter admin password to end exam session")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setStyleSheet("color: #888; font-size: 12px;")
        layout.addWidget(subtitle)

        self.input = QLineEdit()
        self.input.setEchoMode(QLineEdit.EchoMode.Password)
        self.input.setPlaceholderText("Enter password")
        self.input.returnPressed.connect(self._attempt_unlock)
        layout.addWidget(self.input)

        self.error_label = QLabel()
        self.error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error_label.setStyleSheet("color: #e94560; font-size: 12px;")
        layout.addWidget(self.error_label)

        btn_layout = QHBoxLayout()

        cancel = QPushButton("Cancel")
        cancel.setObjectName("cancel")
        cancel.clicked.connect(self.reject)
        btn_layout.addWidget(cancel)

        unlock = QPushButton("End Exam")
        unlock.setObjectName("unlock")
        unlock.clicked.connect(self._attempt_unlock)
        btn_layout.addWidget(unlock)

        layout.addLayout(btn_layout)
        self.input.setFocus()

    def _attempt_unlock(self):
        if self.input.text() == self.password:
            self.accept()
        else:
            self.error_label.setText("❌ Invalid password!")
            self.input.clear()
            self.input.setFocus()
            QTimer.singleShot(2000, lambda: self.error_label.clear())
