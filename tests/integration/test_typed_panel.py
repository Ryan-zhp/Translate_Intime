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


def test_auto_direction_translates_without_speech_or_network(qtbot, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    voice = AsyncMock()
    factory = Mock(side_effect=AssertionError("short chat should not load MT"))
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    monkeypatch.setattr("src.core.typed_translate.synthesize_edge_tts", voice)
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    for source, direction, expected in [
        ("Thk u!", "英语 → 中文", "谢谢你！"),
        ("请掩护我", "中文 → 英语", "Please cover me"),
        ("我真的服了", "中文 → 英语", "I'm so done"),
        ("这波操作太强了，我真的服了！", "中文 → 英语", "What a play. Respect!"),
    ]:
        panel._input.setPlainText(source)
        assert panel._status.text() == direction
        with qtbot.waitSignal(panel.translated, timeout=2000) as signal:
            panel._btn_run.click()
        assert signal.args == [source, expected]
        assert panel._output.toPlainText() == expected
    factory.assert_not_called()
    voice.assert_not_awaited()
    panel.shutdown()


def test_manual_override_and_saved_config_changes(qtbot, monkeypatch):
    from unittest.mock import Mock

    from src.models.config import AppConfigModel

    cfg = AppConfigModel(source_language="zh", target_language="ja")
    mt = Mock(warming_up=False)
    mt.translate.return_value = "数字"
    factory = Mock(return_value=mt)
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    panel = TypedTranslatePanel(config_provider=lambda: cfg)
    qtbot.addWidget(panel)
    panel._input.setPlainText("开团")
    assert panel._status.text() == "中文 → 日语"
    panel._input.setPlainText("123")
    panel._btn_run.click()
    assert "手动" in panel._status.text()
    factory.assert_not_called()
    panel.set_languages("ja", "zh")
    with qtbot.waitSignal(panel.translated, timeout=2000):
        panel._btn_run.click()
    mt.translate.assert_called_once_with("123", source_lang="ja", target_lang="zh")
    cfg.glossary = {"123": "集合"}
    with qtbot.waitSignal(panel.translated, timeout=2000):
        panel._btn_run.click()
    assert panel._output.toPlainText() == "集合"
    qtbot.waitUntil(lambda: mt.stop.called)
    panel.shutdown()


def test_speech_button_keeps_result_when_voice_fails(qtbot, monkeypatch):
    from unittest.mock import AsyncMock

    voice = AsyncMock(side_effect=RuntimeError("unavailable"))
    monkeypatch.setattr("src.core.typed_translate.synthesize_edge_tts", voice)
    panel = TypedTranslatePanel()
    qtbot.addWidget(panel)
    panel._input.setPlainText("gg wp")
    with qtbot.waitSignal(panel.translated, timeout=2000):
        panel._btn_speak.click()
    voice.assert_awaited_once_with("这局打得漂亮", "zh")
    assert panel._output.toPlainText() == "这局打得漂亮"
    assert "朗读失败" in panel._status.text()
    panel.shutdown()


def test_preferences_table_edit_save_delete_and_cancel(qtbot):
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QDialogButtonBox, QLineEdit, QWidget

    from src.gui.typed_preferences import TypedPreferencesDialog
    from src.models.config import SavedTranslation, TypedPreferences

    parent = QWidget()
    qtbot.addWidget(parent)
    parent.show()
    current = SavedTranslation(
        source="zh", target="en", original="我真的服了", translation="I'm so done"
    )
    original = TypedPreferences()
    dialog = TypedPreferencesDialog(original, current, parent)
    dialog.show()
    qtbot.waitUntil(dialog.isActiveWindow)
    dialog.remember.click()
    editor = dialog.table.findChild(QLineEdit)
    assert editor is not None
    editor.setText("I can't even.")
    save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
    qtbot.mouseClick(save, Qt.MouseButton.LeftButton)
    assert dialog.result() == dialog.DialogCode.Accepted
    updated = dialog.preferences()
    assert not original.saved
    assert updated.lookup("zh", "en", "我真的服了") == "I can't even."
    dialog = TypedPreferencesDialog(updated, current, parent)
    dialog.show()
    qtbot.waitUntil(dialog.isActiveWindow)
    dialog.remember.click()
    assert dialog.table.rowCount() == 1
    editor = dialog.table.findChild(QLineEdit)
    editor.setText(" ")
    save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
    qtbot.mouseClick(save, Qt.MouseButton.LeftButton)
    assert dialog.isVisible()
    dialog.remove.click()
    assert not dialog.preferences().saved
    dialog.reject()
    assert len(updated.saved) == 1


def test_panel_corrections_apply_immediately_and_style_releases_session(qtbot, monkeypatch):
    from unittest.mock import AsyncMock, Mock

    from src.gui.typed_preferences import TypedPreferencesDialog
    from src.models.config import AppConfigModel

    cfg = AppConfigModel()
    voice = AsyncMock()
    monkeypatch.setattr("src.core.typed_translate.synthesize_edge_tts", voice)
    factory = Mock(side_effect=AssertionError("no model needed"))
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)

    def save(value):
        cfg.typed_preferences = value
        return True

    panel = TypedTranslatePanel(config_provider=lambda: cfg, save_preferences=save)
    qtbot.addWidget(panel)
    panel._input.setPlainText("我真的服了")
    with qtbot.waitSignal(panel.translated, timeout=2000):
        panel._btn_run.click()
    session = panel._session
    assert panel._current_result() is not None
    panel._input.setPlainText("下一句")
    assert panel._current_result() is None
    panel._input.setPlainText("我真的服了")
    panel.set_languages("zh", "ja")
    assert panel._current_result() is None
    panel.set_languages("zh", "en")

    def edit(dialog):
        dialog._edit_current()
        dialog.table.item(0, 2).setText("I can't even.")
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TypedPreferencesDialog, "exec", edit)
    panel._btn_preferences.click()
    assert panel._output.toPlainText() == "I can't even."
    assert panel._session is session
    panel._input.setPlainText("我真的服了！")
    with qtbot.waitSignal(panel.translated, timeout=2000) as signal:
        panel._btn_run.click()
    assert signal.args == ["我真的服了！", "I can't even."]

    def switch(dialog):
        dialog.style_box.setCurrentIndex(dialog.style_box.findData("standard"))
        return dialog.DialogCode.Accepted

    monkeypatch.setattr(TypedPreferencesDialog, "exec", switch)
    panel._btn_preferences.click()
    assert panel._session is None and cfg.typed_preferences.style == "standard"
    assert panel._output.toPlainText() == "I can't even."
    factory.assert_not_called()
    voice.assert_not_awaited()
    panel.shutdown()
