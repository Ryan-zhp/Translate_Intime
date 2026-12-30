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
    panel._on_fail("late failure")
    assert player.return_value.play.call_count == 2
    assert panel._audio_buffer is None


def test_shutdown_cancels_inflight_translation_without_waiting_for_network(qtbot, monkeypatch):
    import asyncio
    import threading

    started, cancelled = threading.Event(), threading.Event()

    async def blocked(*args, **kwargs):
        started.set()
        try:
            await asyncio.sleep(3)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "late", None

    monkeypatch.setattr("src.gui.typed_panel.translate_and_synthesize", blocked)
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    panel._input.setPlainText("text")
    panel._on_run()
    worker = panel._worker_thread
    assert started.wait(2)
    panel.shutdown()
    panel.shutdown()
    assert cancelled.wait(1)
    worker.join(1)
    assert not worker.is_alive()
    assert not panel._busy and not panel._output.toPlainText()


def test_timeout_allows_retry_and_records_submitted_text(qtbot, monkeypatch):
    import threading

    release = threading.Event()

    async def translate(text, **kwargs):
        if text == "timeout":
            raise TimeoutError
        assert release.wait(2)
        return "result", None

    monkeypatch.setattr("src.gui.typed_panel.translate_and_synthesize", translate)
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    panel._input.setPlainText("timeout")
    panel._on_run()
    qtbot.waitUntil(lambda: not panel._busy)
    assert "超时" in panel._status.text() and panel._btn_run.isEnabled()
    panel._input.setPlainText("submitted")
    with qtbot.waitSignal(panel.translated, timeout=2000) as signal:
        panel._on_run()
        panel._input.setPlainText("next draft")
        release.set()
    assert signal.args == ["submitted", "result"]
    panel.shutdown()
    status = panel._status.text()
    panel._on_fail("late failure")
    assert panel._status.text() == status
