"""
Kiosk Browser — Fullscreen locked-down Chromium browser using PyQt6 + QtWebEngine.
"""

import sys
from PyQt6.QtCore import Qt, QUrl, QTimer
from PyQt6.QtWidgets import QMainWindow, QVBoxLayout, QWidget, QApplication
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PyQt6.QtGui import QCloseEvent

from ui.unlock_dialog import UnlockDialog


class SecurePage(QWebEnginePage):
    """Custom page that blocks popups and suppresses console."""

    def javaScriptConsoleMessage(self, level, message, line, source):
        pass

    def createWindow(self, window_type):
        return None  # Block all popups


class KioskBrowser(QMainWindow):
    def __init__(self, url, password, on_close=None):
        super().__init__()

        self.password = password
        self.on_close_callback = on_close
        self.is_unlocked = False

        # Frameless, always-on-top, no window chrome
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.CustomizeWindowHint
        )

        # Create browser
        self.browser = QWebEngineView()
        page = SecurePage(QWebEngineProfile.defaultProfile(), self.browser)
        self.browser.setPage(page)

        # No right-click context menu
        self.browser.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

        # Load exam URL
        self.browser.setUrl(QUrl(url))

        # Inject lockdown JS after page loads
        self.browser.loadFinished.connect(self._inject_lockdown_js)

        # Layout
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.browser)
        self.setCentralWidget(central)

        # Periodic refocus
        self._refocus_timer = QTimer()
        self._refocus_timer.timeout.connect(self._ensure_focus)
        self._refocus_timer.start(500)

    def show(self):
        super().show()
        self.showFullScreen()
        self.activateWindow()
        self.raise_()

    def _inject_lockdown_js(self):
        """Inject JS to disable copy/paste/right-click/DevTools inside the page."""
        js = """
        (function() {
            // Block right-click, copy, cut, paste, select, drag
            ['contextmenu','copy','cut','paste','selectstart','dragstart']
                .forEach(e => document.addEventListener(e, ev => ev.preventDefault()));

            // Block DevTools shortcuts
            document.addEventListener('keydown', e => {
                if (e.key === 'F12') e.preventDefault();
                if (e.ctrlKey && e.shiftKey && (e.key === 'I' || e.key === 'J')) e.preventDefault();
                if (e.ctrlKey && e.key === 'u') e.preventDefault();
            });

            // Clear clipboard
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText('');
            }
        })();
        """
        self.browser.page().runJavaScript(js)

    def _ensure_focus(self):
        """Keep the window fullscreen and focused."""
        if not self.is_unlocked:
            self.showFullScreen()
            self.activateWindow()
            self.raise_()

    def keyPressEvent(self, event):
        # Ctrl+Shift+Q → show unlock dialog
        mods = event.modifiers()
        ctrl_shift = (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        )
        if mods == ctrl_shift and event.key() == Qt.Key.Key_Q:
            self._show_unlock()
            return

        # Block escape and F-keys at browser level
        blocked_keys = {
            Qt.Key.Key_Escape,
            Qt.Key.Key_F1, Qt.Key.Key_F2, Qt.Key.Key_F3, Qt.Key.Key_F4,
            Qt.Key.Key_F5, Qt.Key.Key_F6, Qt.Key.Key_F7, Qt.Key.Key_F8,
            Qt.Key.Key_F9, Qt.Key.Key_F10, Qt.Key.Key_F11, Qt.Key.Key_F12,
        }
        if event.key() in blocked_keys:
            event.ignore()
            return

        super().keyPressEvent(event)

    def _show_unlock(self):
        """Show the password dialog to exit."""
        self._refocus_timer.stop()
        dialog = UnlockDialog(self.password, self)
        if dialog.exec():
            self.is_unlocked = True
            if self.on_close_callback:
                self.on_close_callback()
            QApplication.quit()
        else:
            self._refocus_timer.start(500)

    def closeEvent(self, event: QCloseEvent):
        if not self.is_unlocked:
            event.ignore()
        else:
            event.accept()
