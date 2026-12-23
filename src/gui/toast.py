"""Short-lived on-screen toast for hotkey / status feedback."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QLabel, QWidget


class FloatingToast(QWidget):
    """Non-interactive, short-lived feedback outside the center of the screen."""

    def __init__(self) -> None:
        super().__init__(None)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        self._label = QLabel(self)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setWordWrap(True)
        font = QFont()
        font.setFamilies(["SF Pro Display", "PingFang SC", "Microsoft YaHei UI", "sans-serif"])
        font.setPixelSize(15)
        font.setWeight(QFont.Weight.DemiBold)
        self._label.setFont(font)
        self._label.setStyleSheet(
            "color: white; background: rgba(20,20,22,0.82); border-radius: 10px; padding: 9px 16px;"
        )
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

    def show_message(self, text: str, *, ms: int = 1400) -> None:
        text = text.strip()
        if not text or (self.isVisible() and self._label.text() == text):
            return
        self._label.setText(text)
        active = QApplication.activeWindow()
        screen = active.screen() if active is not None else QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            w = min(
                480,
                max(1, geo.width() - 32),
                self._label.fontMetrics().horizontalAdvance(text) + 40,
            )
            h = min(max(1, geo.height() - 32), max(40, self._label.heightForWidth(w)))
            self._label.setGeometry(0, 0, w, h)
            self.resize(w, h)
            self.move(geo.right() - w - 15, geo.top() + 16)
        self.show()
        self.raise_()
        self._timer.start(ms)


_toast: FloatingToast | None = None


def show_toast(text: str, *, ms: int = 1400) -> None:
    global _toast
    if _toast is None:
        _toast = FloatingToast()
    _toast.show_message(text, ms=ms)
