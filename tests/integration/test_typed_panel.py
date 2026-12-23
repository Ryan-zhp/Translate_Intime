"""Typed-translation panel input behaviour."""

from __future__ import annotations

from PyQt6.QtCore import QMimeData

from src.gui.typed_panel import TypedTranslatePanel


def test_paste_drops_source_colours(qtbot) -> None:
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    mime = QMimeData()
    mime.setHtml('<span style="color:#000000">黑色文字</span>')
    mime.setText("黑色文字")
    panel._input.insertFromMimeData(mime)
    assert panel._input.toPlainText() == "黑色文字"
    assert "color:#000000" not in panel._input.toHtml()
    panel.shutdown()


def test_audio_device_is_opened_only_for_playback_and_reused(qtbot, monkeypatch) -> None:
    from unittest.mock import MagicMock

    player, output = MagicMock(), MagicMock()
    monkeypatch.setattr("src.gui.typed_panel.QMediaPlayer", player)
    monkeypatch.setattr("src.gui.typed_panel.QAudioOutput", output)
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    panel._on_ok("text only", None)
    player.assert_not_called()
    output.assert_not_called()
    panel._on_ok("first", b"audio")
    panel._on_ok("second", b"audio")
    player.assert_called_once_with(panel)
    output.assert_called_once_with(player.return_value)
    panel.shutdown()
    panel._on_ok("late", b"audio")
    assert player.return_value.play.call_count == 2
    assert panel._audio_buffer is None
