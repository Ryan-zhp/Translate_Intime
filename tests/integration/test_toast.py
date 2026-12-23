"""Transient feedback must not intercept clicks or obscure the playing area."""

from PyQt6.QtCore import Qt

from src.gui.toast import FloatingToast


def test_toast_is_plain_click_through_and_duplicates_do_not_extend_timeout(qtbot):
    toast = FloatingToast()
    qtbot.addWidget(toast)
    toast.show_message("  ")
    assert not toast.isVisible()
    toast.show_message("<b>test</b>", ms=90)
    assert toast._label.textFormat() == Qt.TextFormat.PlainText
    assert toast.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert toast.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    area = toast.screen().availableGeometry()
    assert area.contains(toast.geometry()) and not toast.geometry().contains(area.center())
    toast.show_message("<b>test</b>", ms=10000)
    assert toast._timer.interval() == 90
    qtbot.waitUntil(lambda: not toast.isVisible(), timeout=1500)
    toast.show_message("请检查设备。" * 15)
    assert toast.isVisible() and area.contains(toast.geometry())
    assert toast.height() >= toast._label.heightForWidth(toast.width())
