"""Settings take effect only after 保存; overlay interactions stay immediate."""

from __future__ import annotations

import pytest

from src.models.config import HotkeyConfig
from src.utils.hold_key import HoldKeyListener


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    from src.audio import stream
    from src.gui import main_window as mw
    from src.utils import config_manager

    monkeypatch.setattr(config_manager, "_config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(mw, "resolve_log_dir", lambda _value: tmp_path / "logs")
    monkeypatch.setattr(mw.AudioCapture, "list_input_devices", staticmethod(lambda: []))
    monkeypatch.setattr(mw.AudioPlayer, "list_devices", staticmethod(lambda: []))
    monkeypatch.setattr(stream, "list_audio_devices", lambda: {"input": [], "output": []})
    monkeypatch.setattr(mw.GlobalHotkeys, "start", lambda self, *a, **k: None, raising=False)
    monkeypatch.setattr(HoldKeyListener, "_start_global", lambda self: None)
    monkeypatch.setattr(mw.MainWindow, "_start_resource_monitor", lambda self: None)
    monkeypatch.setattr(mw.MainWindow, "_ask_unsaved", lambda self, _action: "discard")
    win = mw.MainWindow()
    qtbot.addWidget(win)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    monkeypatch.setattr(win._phrase_translator, "request", lambda _request: False)
    yield win
    win._closing = True
    win._channel_ops.shutdown(wait=True)


def _saved():
    from src.utils.config_manager import load_config

    return load_config()


def test_theme_applies_only_on_save(window) -> None:
    before = window._theme
    other = next(
        window._cmb_theme.itemData(i)
        for i in range(window._cmb_theme.count())
        if window._cmb_theme.itemData(i) != before
    )
    window._cmb_theme.setCurrentIndex(window._cmb_theme.findData(other))
    assert window._theme == before and window._config.theme_mode == before
    assert window._is_dirty()
    window._on_save()
    assert window._theme == other and window._config.theme_mode == other
    assert not window._is_dirty()


def test_phrases_wait_for_save_and_discard_restores(window) -> None:
    window._phrase_panel.add_phrase("集合打龙")
    saved_texts = [p.text for p in window._config.quick_phrases.active_group().phrases]
    assert "集合打龙" not in saved_texts
    assert window._is_dirty()

    window._load_config_into_ui()  # what 放弃修改 does
    assert not window._is_dirty()
    assert all(p.text != "集合打龙" for p in window._phrase_panel.settings.active_group().phrases)

    window._phrase_panel.add_phrase("撤退")
    window._on_save()
    assert any(p.text == "撤退" for p in _saved().quick_phrases.active_group().phrases)


def test_phrase_overlay_toggle_is_immediate_and_keeps_draft(window, monkeypatch) -> None:
    monkeypatch.setattr(window, "_sync_phrase_overlay", lambda: None)
    window._phrase_panel.add_phrase("推中")
    window._toggle_phrase_overlay()
    assert window._config.quick_phrases.show_overlay is True
    assert window._phrase_panel.settings.show_overlay is True
    assert any(p.text == "推中" for p in window._phrase_panel.settings.active_group().phrases)
    assert window._is_dirty()  # the new phrase itself still waits for 保存


def test_engine_model_change_waits_for_save(window, monkeypatch) -> None:
    resets: list[dict] = []
    monkeypatch.setattr(window, "_reset_economy_engine", lambda update: resets.append(update))
    combo = window._cmb_hymt_model
    current = window._config.economy_hymt_model
    other = next(combo.itemData(i) for i in range(combo.count()) if combo.itemData(i) != current)
    combo.setCurrentIndex(combo.findData(other))
    assert window._config.economy_hymt_model == current and resets == []
    window._on_save()
    assert window._config.economy_hymt_model == other
    assert resets == [{"economy_hymt_model": other}]


def test_hotkeys_and_corpus_wait_for_save(window, monkeypatch) -> None:
    applied: list[bool] = []
    monkeypatch.setattr(window, "_apply_hotkeys", lambda: applied.append(True))
    window._hotkeys_draft = HotkeyConfig(enabled=False)
    window._corpus_hotwords = ["Roshan"]
    assert window._config.hotkeys.enabled is True
    assert "Roshan" not in window._config.hotwords
    window._on_save()
    assert window._config.hotkeys.enabled is False and applied == [True]
    assert window._config.hotwords == ["Roshan"]


def test_overlay_wheel_tweaks_save_at_once(window) -> None:
    window._on_overlay_font_requested(31)
    assert window._config.subtitle_font_size == 31
    assert window._spn_font.value() == 31
    assert not window._is_dirty()


def test_model_dir_and_mirror_apply_on_save(window, tmp_path) -> None:
    from src.utils import model_fetch, resource_paths

    models = tmp_path / "models"
    window._txt_model_dir.setText(str(models))
    window._cmb_model_mirror.setCurrentIndex(window._cmb_model_mirror.findData("global"))
    assert resource_paths.model_resource_root() != models
    assert window._is_dirty()
    try:
        window._on_save()
        assert resource_paths.model_resource_root() == models
        assert model_fetch.mirror_preference() == "global"
        assert _saved().model_dir == str(models) and _saved().model_mirror == "global"
        assert models.is_dir()
    finally:
        resource_paths.set_model_dir(None)
        model_fetch.set_mirror_preference("china")


def test_unwritable_model_dir_is_rejected(window, tmp_path, monkeypatch) -> None:
    from src.gui import main_window as mw

    blocker = tmp_path / "file"
    blocker.write_text("not a folder")
    errors: list[str] = []
    monkeypatch.setattr(mw.QMessageBox, "critical", lambda _p, _t, text: errors.append(text))
    window._txt_model_dir.setText(str(blocker / "models"))

    window._on_save()

    assert errors and "模型目录无法写入" in errors[0]
    assert window._config.model_dir == ""


def test_offline_preference_is_persisted_but_not_switched_live(window):
    from src.utils import offline

    assert not offline.enabled()
    window._chk_offline.setChecked(True)
    assert window._is_dirty()
    window._on_save()
    assert _saved().offline_on_start
    assert not offline.enabled()
    assert "重启" in window._status_label.text()
    window._chk_offline.setChecked(False)
    window._load_config_into_ui()
    assert window._chk_offline.isChecked()
    window._chk_offline.setChecked(False)
    window._on_save()
    assert not _saved().offline_on_start


def test_application_picker_is_explicit_async_and_session_only(window, qtbot, monkeypatch):
    import threading

    from src.audio.application_capture import ApplicationTarget
    from src.gui import main_window as mw

    target = ApplicationTarget("pipewire", 41234, 99999, "Private Game")
    threads = []

    def scan():
        threads.append(threading.current_thread())
        return [target]

    monkeypatch.setattr(mw, "list_applications", scan)
    messages = []
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *args: messages.append(args[-1]))
    window._cmb_capture_backend.setCurrentIndex(window._cmb_capture_backend.findData("application"))
    assert window._cmb_loopback.isHidden() and not window._application_row.isHidden()
    window._chk_play_game.setChecked(False)
    window._on_save()
    assert _saved().capture_backend == "application"
    window._btn_app_refresh.click()
    qtbot.waitUntil(lambda: window._cmb_application.count() == 2)
    assert threads and threads[0] != threading.current_thread()
    assert window._cmb_application.currentData() is None
    assert not window._validate_devices_for_start("game") and "系统混音" in messages[-1]
    window._cmb_application.setCurrentIndex(1)
    assert window._cmb_application.currentData() == target
    assert window._validate_devices_for_start("game")
    assert not window._is_dirty()
    window._on_save()
    assert "Private Game" not in _saved().model_dump_json()
    assert _saved().loopback_device is None
    window._cmb_capture_backend.setCurrentIndex(window._cmb_capture_backend.findData("auto"))
    assert not window._cmb_loopback.isHidden() and window._application_row.isHidden()


def test_mic_mode_monitor_and_hold_key_wait_for_save(window, monkeypatch, qtbot):
    from src.gui import main_window as mw

    monkeypatch.setattr(
        mw.AudioPlayer,
        "list_devices",
        staticmethod(
            lambda: [{"index": 8, "name": "CABLE Input"}, {"index": 4, "name": "Headphones"}]
        ),
    )
    window._scan_devices(rescan=False)
    qtbot.waitUntil(lambda: not window._scanning_devices)
    window._cmb_output.setCurrentIndex(window._cmb_output.findData(8))
    window._cmb_mic_mode.setCurrentIndex(window._cmb_mic_mode.findData("hold"))
    window._edt_mic_hold.set_combo("<f11>")
    assert not window._edt_mic_hold.isHidden()
    assert window._cmb_monitor.findData(8) < 0
    window._cmb_monitor.setCurrentIndex(window._cmb_monitor.findData(4))
    window._chk_play_mic.setChecked(True)
    assert window._config.mic_mode == "continuous" and window._is_dirty()
    window._on_save()
    cfg = _saved()
    assert (cfg.mic_mode, cfg.mic_hold_key, cfg.monitor_device, cfg.monitor_device_name) == (
        "hold",
        "<f11>",
        4,
        "Headphones",
    )
    window._cmb_mic_mode.setCurrentIndex(window._cmb_mic_mode.findData("direct"))
    assert window._cmb_monitor.isHidden() and window._cmb_monitor.currentData() is None
    window._load_config_into_ui()
    assert window._cmb_monitor.currentData() == 4 and not window._is_dirty()


def test_header_and_preview_follow_real_state(window):
    from src.models.enums import Direction

    assert window._page_title.text() == "同传字幕"
    assert window._log_panel.isHidden() and not window._btn_status_panel.isChecked()
    assert not window._btn_save.isEnabled() and window._game_preview.isHidden()
    window._btn_status_panel.click()
    window._set_latency(123)
    assert window._metric_latency.text() == "123 ms" and not window._log_panel.isHidden()
    assert _saved().status_panel_visible and not window._is_dirty()
    window._config = _saved()
    window._log_panel.hide()
    window._load_config_into_ui(refresh_devices=False)
    assert not window._log_panel.isHidden() and window._btn_status_panel.isChecked()
    window._chk_play_game.toggle()
    window._update_save_button()
    assert window._btn_save.isEnabled()
    window._set_preview(window._game_preview, "<b>test</b>", "正在翻译…")
    assert window._game_preview._text_label.text() == "<b>test</b>"
    assert not window._game_preview.isHidden()
    window._clear_channel_preview(Direction.INBOUND)
    assert window._game_preview.isHidden()


def test_preview_cancel_and_stop_through_pipeline_signals(window, monkeypatch):
    from unittest.mock import Mock

    from src.core.pipeline import DirectionState
    from src.models.enums import Direction

    game, mic = Direction.INBOUND, Direction.OUTBOUND
    p = window._ensure_pipeline()
    monkeypatch.setattr(p, "_subtitle_logger", Mock())
    p._directions = {d: DirectionState(direction=d) for d in Direction}
    window._on_preview_overlays()
    w = window._overlays[game]
    assert w.isVisible() and not w._lanes
    p._inbound_active = p._outbound_active = True
    try:
        window._sync_overlays_visibility()
        assert not w.isVisible()
        p._on_engine_source(game, "Push mid", False)
        p._on_engine_translated(game, "进攻中路", False)
        p._on_engine_source(game, "Do not push mid", True)
        assert "进攻中路" not in w._live.text()
        assert window._game_preview._text_label.text() == "Do not push mid"
        p._on_engine_source(mic, "掩护", False)
        p._on_engine_translated(mic, "Cover", True)
        p._on_engine_source(game, "", True)
        assert window._game_preview.isHidden() and not w._live.text()
        window._on_preview_overlays()
        assert w._sample is None and not w._history and "Cover" in w._translated.text()
        window._channel_busy["game"] = 1
        window._drop_overlay(game)
        p._on_engine_source(game, "late", False)
        assert game not in window._overlays and window._game_preview.isHidden()
        p._inbound_active = False
        window._channel_busy.clear()
        p._on_engine_translated(game, "late", True)
        assert game not in window._overlays and w.isVisible()
    finally:
        p._inbound_active = p._outbound_active = False
        window._channel_busy.clear()
        window._close_overlays()


def test_adjusting_while_hidden_does_not_change_visibility_preference(window):
    window._chk_show_game.setChecked(False)
    window._on_preview_overlays()
    assert window._overlay_windows()[0].isVisible()
    assert not window._chk_show_game.isChecked() and not _saved().show_mic_subtitle
    window._overlay_windows()[0].set_locked(True)
    assert not window._overlay_windows()[0].isVisible()
    window._close_overlays()


def test_adjust_button_exits_preview_and_keeps_legacy_preferences(window):
    from PyQt6.QtCore import Qt

    from src.models.config import AppConfigModel
    from src.models.enums import Direction

    defaults = AppConfigModel()
    assert not defaults.show_original_in_overlay and defaults.subtitle_history_lines == 0
    window._config = defaults.model_copy(
        update={
            "show_original_in_overlay": True,
            "subtitle_history_lines": 3,
            "overlay_locked": {"merged": False},
        }
    )
    w = window._ensure_overlay(Direction.INBOUND)
    assert w.is_locked() and w._show_original and w._history_cap == 3
    window._btn_adjust.click()
    assert "完成调整" in window._btn_adjust.text() and w.isVisible()
    window._btn_adjust.click()
    assert not w.isVisible() and "调整字幕" in window._btn_adjust.text()
    assert w.windowFlags() & Qt.WindowType.WindowTransparentForInput
    assert window._config.overlay_locked == {"merged": False}


def test_hidden_live_channel_keeps_adjustment_frame_empty(window, monkeypatch):
    from unittest.mock import Mock

    from src.core.pipeline import DirectionState
    from src.models.enums import Direction

    game = Direction.INBOUND
    window._chk_show_game.setChecked(False)
    pipeline = window._ensure_pipeline()
    monkeypatch.setattr(pipeline, "_subtitle_logger", Mock())
    pipeline._directions = {game: DirectionState(direction=game)}
    pipeline._inbound_active = True
    try:
        window._btn_adjust.click()
        overlay = window._overlays[game]
        pipeline._on_engine_source(game, "Fall back", True)
        pipeline._on_engine_translated(game, "撤退！", True)
        assert overlay.isVisible() and not overlay.is_locked()
        assert not overlay._lanes and overlay._plate.isEmpty()
        window._btn_adjust.click()
        assert not overlay.isVisible() and not window._chk_show_game.isChecked()
    finally:
        pipeline._inbound_active = False
        window._close_overlays()


def test_disclosures_preserve_draft_without_changing_settings(window):
    window.show()
    window._show_page(3)
    window._show_settings_tab(3)
    advanced = window._sections["audio"]
    assert not advanced.isChecked() and not window._chk_vad.isVisible()
    advanced.click()
    assert window._chk_vad.isVisible() and not window._is_dirty()
    window._chk_vad.toggle()
    choice = window._chk_vad.isChecked()
    advanced.click()
    assert window._is_dirty() and not window._chk_vad.isVisible()
    window._on_save()
    assert _saved().vad_enabled == choice
    assert not window._is_dirty()
    window._show_settings_tab(1)
    llm = window._sections["llm"]
    assert not llm.isChecked()
    llm.click()
    assert window._txt_llm_model.isVisible()
    window._txt_llm_model.setText("draft-model")
    window._refresh_settings_usage()
    assert llm.isChecked()
    llm.click()
    assert not window._txt_llm_model.isVisible()
    assert window._collect_config_from_ui().economy_llm_model == "draft-model"
    assert window._config.economy_llm_model != "draft-model"


def test_engine_changes_open_relevant_sections_and_show_network_risks(window):
    def choose(box, value):
        box.setCurrentIndex(box.findData(value))

    choose(window._cmb_translation_mode, "volc")
    assert window._sections["volc"].isChecked() and "计费" in window._lbl_engine_hint.text()
    assert not window._sections["quota"].isChecked()
    choose(window._cmb_translation_mode, "economy")
    choose(window._cmb_asr_backend, "local")
    choose(window._cmb_mt_backend, "nllb")
    choose(window._cmb_tts_backend, "kokoro")
    assert not window._sections["volc"].isChecked()
    assert window._sections["local_asr"].isChecked()
    assert window._lbl_engine_hint.isHidden()
    choose(window._cmb_asr_backend, "dashscope")
    choose(window._cmb_mt_backend, "auto")
    choose(window._cmb_tts_backend, "auto")
    assert window._sections["dashscope"].isChecked()
    assert not window._sections["local_asr"].isChecked()
    note = window._lbl_engine_hint.text()
    assert "音频" in note and "MyMemory" in note and "朗读" in note
    window._chk_offline.setChecked(True)
    assert (
        "离线需" in window._lbl_engine_hint.text() and "当前允许联网" in window._network_note.text()
    )
    choose(window._cmb_original_audio, "mix")
    assert window._spn_duck_gain.isHidden()
    choose(window._cmb_original_audio, "duck")
    assert not window._spn_duck_gain.isHidden()


def test_save_only_notifies_when_engine_change_stops_channel(window, monkeypatch):
    from unittest.mock import Mock

    from src.gui import main_window as mw

    toast = Mock()
    monkeypatch.setattr(mw, "show_toast", toast)
    stopped = Mock(side_effect=[False, True])
    monkeypatch.setattr(window, "_reset_economy_engine", stopped)
    for i in (1, 0):
        window._cmb_hymt_model.setCurrentIndex(i)
        window._on_save()
        if i == 1:
            toast.assert_not_called()
    toast.assert_called_once()
    assert "停止" in toast.call_args.args[0]


def test_coach_rejection_does_not_report_success_or_echo_text(window, monkeypatch):
    from unittest.mock import Mock

    from src.gui import main_window as mw

    toast = Mock()
    monkeypatch.setattr(mw, "show_toast", toast)
    monkeypatch.setattr(window._dota_bridge, "ask", Mock(return_value=False))
    window._send_dota_coach("private question")
    toast.assert_called_once()
    assert "失败" in toast.call_args.args[0] and "private question" not in toast.call_args.args[0]


def test_music_shortcut_notifies_only_on_result(window, monkeypatch):
    from unittest.mock import Mock

    from src.gui import main_window as mw

    toast = Mock()
    monkeypatch.setattr(mw, "show_toast", toast)
    monkeypatch.setattr(window, "isActiveWindow", lambda: False)
    monkeypatch.setattr(window, "_show_music_sidebar", Mock())
    music = Mock(is_playing=False, is_loaded=True)
    monkeypatch.setattr(window, "_music", music)
    window._on_hotkey("music_play_pause")
    music.resume.assert_called_once()
    toast.assert_called_once_with("音乐分享中")
    toast.reset_mock()
    window._hotkey_guard.clear()
    music.is_playing = True
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    window._on_hotkey("music_play_pause")
    music.pause.assert_called_once()
    toast.assert_not_called()


def test_model_picker_follows_input_and_retains_explicit_choice(window):
    from src.engines.pipeline.model_catalog import SENSEVOICE, ZIPFORMER_EN

    game = window._cmb_game_asr_model
    row = window._asr_rows["economy_asr_game_model"]
    window._select_combo_data(game, "auto")
    window._select_lang(window._cmb_game_source, "en")
    assert row.source.path.name == ZIPFORMER_EN
    assert "自动" in game.currentText() and f"{row.source.size_mb} MB" in game.currentText()
    window._select_lang(window._cmb_mic_target, "ja")
    assert game.currentData() == "auto" and row.source.path.name == SENSEVOICE
    assert "SenseVoice" in game.currentText()
    window._select_combo_data(game, "faster-whisper-medium")
    window._select_lang(window._cmb_game_source, "ko")
    assert row.source.path.name == "faster-whisper-medium"
    window._load_config_into_ui(refresh_devices=False)
    assert row.source.path.name == ZIPFORMER_EN and not window._is_dirty()


def test_economy_switch_saves_current_picker_once_and_never_persists_on_failure(
    window, monkeypatch
):
    from unittest.mock import Mock

    from src.gui import main_window as mw

    window._config = window._config.model_copy(
        update={"translation_mode": "volc", "economy_offline_setup_done": False}
    )
    window._load_config_into_ui(refresh_devices=False)
    old = window._config
    window._select_combo_data(window._cmb_translation_mode, "economy")
    window._select_combo_data(window._cmb_asr_backend, "local")
    window._cmb_nllb_model.setCurrentIndex(1)
    selected = window._cmb_nllb_model.currentData()
    save = Mock(side_effect=OSError("storage unavailable"))
    monkeypatch.setattr(mw, "save_config", save)
    monkeypatch.setattr(mw.QMessageBox, "critical", Mock())
    assert not window._commit_from_ui()
    assert save.call_count == 1 and window._config == old and window._is_dirty()
    save.reset_mock(side_effect=True)
    assert window._commit_from_ui()
    assert save.call_count == 1 and save.call_args.args[0].economy_nllb_model == selected
    assert window._config.economy_nllb_model == selected and not window._is_dirty()


def test_model_check_is_background_only_and_stale_results_are_ignored(
    window, monkeypatch, qtbot, tmp_path
):
    import threading

    from src.gui import model_source_row

    row = window._asr_rows["economy_asr_game_model"]
    started, release = threading.Event(), threading.Event()

    def slow(source):
        assert threading.current_thread() is not threading.main_thread()
        started.set()
        release.wait(4)
        return "文件已校验"

    monkeypatch.setattr(model_source_row, "check_model_files", slow)
    row.check.click()
    first = row._pending
    try:
        qtbot.waitUntil(started.is_set)
        window._select_lang(window._cmb_game_source, "ja")
        assert row.check.isEnabled() and row.check.text() == "校验文件"
    finally:
        release.set()
    qtbot.waitUntil(first.done)
    assert row.check.text() == "校验文件"
    row.check.click()
    qtbot.waitUntil(lambda: row.check.text() == "文件已校验")
    window._txt_model_dir.setText(str(tmp_path / "draft"))
    assert row.source is None and row.isHidden() and not (tmp_path / "draft").exists()
    window._txt_model_dir.clear()
    assert row.source and row.check.text() == "校验文件"


def test_subtitle_only_collapses_voice_and_inactive_model_details(window):
    window._select_combo_data(window._cmb_translation_mode, "economy")
    window._select_combo_data(window._cmb_tts_backend, "kokoro")
    window._select_combo_data(window._cmb_mt_backend, "nllb")
    window._chk_enable_mic.setChecked(False)
    window._chk_play_mic.setChecked(True)
    window._chk_play_game.setChecked(False)
    assert not window._sections["kokoro"].isChecked()
    assert window._asr_rows["economy_asr_mic_model"].isHidden()
    assert window._sections["local_mt"].isChecked() and not window._sections["hymt"].isChecked()
    window._chk_play_game.setChecked(True)
    assert window._sections["kokoro"].isChecked()
    window._select_combo_data(window._cmb_mt_backend, "hymt")
    assert window._sections["hymt"].isChecked() and not window._sections["local_mt"].isChecked()


def test_new_model_choices_follow_language_and_roundtrip_without_download(window, monkeypatch):
    from src.engines.pipeline.model_catalog import XASR
    from src.engines.pipeline.model_sources import asr_source
    from src.utils import model_fetch

    monkeypatch.setattr(
        model_fetch, "fetch_resumable", lambda *a, **kw: pytest.fail("unexpected download")
    )
    game = window._cmb_game_asr_model
    window._select_combo_data(game, XASR)
    window._select_combo_data(window._cmb_hymt_model, "hy-mt3-7b")
    assert window._asr_rows["economy_asr_game_model"].source == asr_source(XASR)
    window._select_lang(window._cmb_game_source, "ja")
    assert game.currentData() == XASR and not game.model().item(game.findData(XASR)).isEnabled()
    assert game.model().item(game.findData("faster-whisper-large-v3-turbo")).isEnabled()
    window._select_lang(window._cmb_game_source, "en")
    assert game.model().item(game.findData(XASR)).isEnabled()
    window._on_save()
    assert _saved().economy_asr_game_model == XASR and _saved().economy_hymt_model == "hy-mt3-7b"


def _show_profiles(window, qtbot, monkeypatch):
    monkeypatch.setattr(window, "_profile_ram", 16)
    monkeypatch.setattr(window, "_profile_llama", False)
    monkeypatch.setattr(window, "_profile_missing", frozenset())
    window._chk_enable_game.setChecked(True)
    window._select_lang(window._cmb_game_source, "en")
    window._sync_local_profiles()
    window.show()
    window._show_page(3)
    window._show_settings_tab(2)
    qtbot.waitUntil(lambda: window._profiles._pending is None)
    return [controls for controls in window._profiles._controls if controls[0].isVisible()]


def test_profile_changes_only_draft_and_preserves_direct_mic(window, qtbot, monkeypatch):
    from src.engines.pipeline.model_catalog import SENSEVOICE, ZIPFORMER_EN

    window._chk_enable_mic.setChecked(True)
    window._select_combo_data(window._cmb_mic_mode, "direct")
    window._select_combo_data(window._cmb_mic_asr_model, "auto")
    daily, short = _show_profiles(window, qtbot, monkeypatch)
    assert not window._sections["model_details"].isChecked()
    old = window._config.model_copy(deep=True)
    assert "NLLB" in daily[1].text() and "NLLB" in short[1].text()
    short[0].click()
    assert short[0].isChecked() and window._cmb_game_asr_model.currentData() == ZIPFORMER_EN
    daily[0].click()
    assert daily[0].isChecked() and not short[0].isChecked()
    assert window._config == old and window._is_dirty()
    assert window._cmb_mic_asr_model.currentData() == "auto"
    assert window._cmb_game_asr_model.currentData() == SENSEVOICE
    window._sections["model_details"].click()
    window._select_combo_data(window._cmb_game_asr_model, "auto")
    assert window._profiles.current.text() == "自定义"
    short[0].click()
    window._on_save()
    assert _saved().economy_asr_game_model == ZIPFORMER_EN and not window._is_dirty()
    assert _saved().economy_asr_mic_model == "auto"


def test_daily_duplex_uses_one_model_only_after_save(window, qtbot, monkeypatch):
    from src.engines.pipeline.model_catalog import SENSEVOICE

    window._chk_enable_mic.setChecked(True)
    window._select_combo_data(window._cmb_mic_mode, "continuous")
    window._select_combo_data(window._cmb_game_asr_model, "auto")
    daily, short = _show_profiles(window, qtbot, monkeypatch)
    old = window._config.model_copy(deep=True)
    assert daily[1].text().count("SenseVoice") == 1
    assert short[0].isEnabled() and "Zipformer EN" in short[1].text()
    daily[0].click()
    assert window._config == old and window._is_dirty()
    assert window._cmb_game_asr_model.currentData() == SENSEVOICE
    assert window._cmb_mic_asr_model.currentData() == SENSEVOICE
    window._on_save()
    saved = _saved()
    assert saved.economy_asr_game_model == saved.economy_asr_mic_model == SENSEVOICE


def test_profile_cloud_draft_rollback_and_discard(window, monkeypatch, qtbot):
    from unittest.mock import Mock

    from src.gui import main_window as mw

    window._config = window._config.model_copy(update={"translation_mode": "volc"})
    window._load_config_into_ui(refresh_devices=False)
    old = window._config.model_copy(deep=True)
    daily, _ = _show_profiles(window, qtbot, monkeypatch)
    assert "切换" in window._profiles.current.text()
    daily[0].click()
    assert window._cmb_translation_mode.currentData() == "economy"
    save = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(mw, "save_config", save)
    monkeypatch.setattr(mw.QMessageBox, "critical", Mock())
    assert not window._commit_from_ui() and save.call_count == 1
    assert window._config == old and window._is_dirty()
    window._load_config_into_ui(refresh_devices=False)
    assert window._cmb_translation_mode.currentData() == "volc" and not daily[0].isChecked()


def test_profile_rejects_stale_inspection_on_directory_or_offline_change(
    window, qtbot, monkeypatch, tmp_path
):
    import threading

    from src.gui import local_profiles as gui

    daily, _ = _show_profiles(window, qtbot, monkeypatch)
    started, release = threading.Event(), threading.Event()

    def inspect(rows, offline):
        assert threading.current_thread() is not threading.main_thread()
        started.set()
        release.wait(4)
        return tuple(gui.FileStatus("offline" if offline else "online", offline) for _ in rows)

    monkeypatch.setattr(gui, "inspect_profiles", inspect)
    window._profiles.refresh()
    first = window._profiles._pending
    try:
        qtbot.waitUntil(started.is_set)
        window._txt_model_dir.setText(str(tmp_path / "draft"))
        assert not daily[0].isEnabled() and "保存目录" in daily[2].text()
        window._chk_offline.setChecked(True)
        window._txt_model_dir.clear()
    finally:
        release.set()
    qtbot.waitUntil(first.done)
    qtbot.waitUntil(lambda: window._profiles._pending is None)
    assert daily[2].text() == "offline" and not daily[0].isEnabled()
    assert not (tmp_path / "draft").exists()


@pytest.fixture
def llama_runtime(monkeypatch):
    import sys
    from types import SimpleNamespace

    from src.gui import main_window as mw

    monkeypatch.setattr(mw, "_module_available", lambda name: True)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=object))


def test_profile_full_runtime_keeps_heavy_models_manual(request, qtbot, monkeypatch, llama_runtime):
    from unittest.mock import Mock

    from src.core.local_profiles import HY2, SENSEVOICE, ZIPFORMER_EN
    from src.gui import main_window as mw

    monkeypatch.setattr(mw, "_qwen_dependency_problem", lambda: "")
    win = request.getfixturevalue("window")
    win._chk_enable_mic.setChecked(True)
    win._chk_enable_game.setChecked(True)
    win._select_combo_data(win._cmb_mic_mode, "continuous")
    win._select_lang(win._cmb_game_source, "en")
    win._select_lang(win._cmb_game_target, "zh")
    win._sync_local_profiles()
    win.show()
    win._show_page(3)
    win._show_settings_tab(2)
    qtbot.waitUntil(lambda: win._profiles._pending is None)
    daily, short, alternate = win._profiles._controls
    before = win._collect_config_from_ui()
    save = Mock()
    monkeypatch.setattr(mw, "save_config", save)
    short[0].click()
    assert win._cmb_game_asr_model.currentData() == ZIPFORMER_EN
    assert win._cmb_mic_asr_model.currentData() == SENSEVOICE
    alternate[0].click()
    assert alternate[0].isChecked() and not daily[0].isChecked() and not save.called
    assert win._commit_from_ui() and save.call_count == 1
    cfg = save.call_args.args[0]
    assert cfg.economy_mt_backend == "hymt" and cfg.economy_hymt_model == HY2
    assert cfg.economy_asr_game_model == cfg.economy_asr_mic_model == SENSEVOICE
    assert cfg.quality_preset == before.quality_preset
    assert cfg.economy_tts_backend == before.economy_tts_backend
    assert cfg.economy_nllb_model == before.economy_nllb_model
    # A former quality preset remains editable without being silently reassigned.
    legacy = cfg.model_copy(
        update={"economy_asr_game_model": "qwen3-asr-0.6b", "economy_hymt_model": "hy-mt3-1.8b"}
    )
    win._config = legacy
    win._load_config_into_ui(refresh_devices=False)
    assert win._profiles.current.text() == "自定义"
    assert not any(button.isChecked() for button, _, _ in win._profiles._controls)
    loaded = win._collect_config_from_ui()
    assert loaded.economy_asr_game_model == legacy.economy_asr_game_model
    assert loaded.economy_hymt_model == legacy.economy_hymt_model


def test_profile_list_shrinks_and_restores_without_stale_selection(window, qtbot, monkeypatch):
    window._chk_enable_mic.setChecked(False)
    daily, short = _show_profiles(window, qtbot, monkeypatch)
    short[0].click()
    assert short[0].isChecked()
    window._select_lang(window._cmb_game_source, "ja")
    qtbot.waitUntil(daily[0].isEnabled)
    assert not short[0].isVisible() and not short[0].isChecked() and not short[0].isEnabled()
    assert window._profiles.current.text() == "自定义"
    window._chk_enable_game.setChecked(False)
    assert not daily[0].isVisible() and window._profiles._pending is None
    assert window._profiles.current.text() == "未启用翻译通道"
    window._chk_enable_game.setChecked(True)
    window._select_lang(window._cmb_game_source, "en")
    qtbot.waitUntil(short[0].isEnabled)
    assert short[0].isVisible() and short[0].isChecked()


def test_hymt_shortcut_reuses_the_correct_row_after_language_change(request, qtbot, llama_runtime):
    from src.core.local_profiles import HY2, SENSEVOICE

    win = request.getfixturevalue("window")
    win._chk_enable_game.setChecked(True)
    win._chk_enable_mic.setChecked(False)
    win._select_lang(win._cmb_game_source, "en")
    win.show()
    win._show_page(3)
    win._show_settings_tab(2)
    qtbot.waitUntil(lambda: win._profiles._pending is None)
    _, second, third = win._profiles._controls
    assert second[0].text() == "英语短词" and third[0].isVisible()
    win._select_lang(win._cmb_game_source, "ja")
    qtbot.waitUntil(second[0].isEnabled)
    assert second[0].text() == "Hy-MT2" and not third[0].isVisible()
    second[0].click()
    assert win._cmb_game_asr_model.currentData() == SENSEVOICE
    assert win._cmb_hymt_model.currentData() == HY2
    assert win._cmb_mt_backend.currentData() == "hymt"
    win._select_lang(win._cmb_game_source, "en")
    qtbot.waitUntil(third[0].isEnabled)
    assert third[0].isChecked() and not second[0].isChecked()


def test_management_download_draft_cancel_retry_and_selection_change(window, qtbot, monkeypatch):
    import threading

    from src.gui import main_window as mw
    from src.gui import model_actions
    from src.utils import download_progress
    from src.utils.http_download import DownloadCancelledError

    download_progress.clear()
    calls = []

    def download(sources, cancel):
        assert threading.current_thread() is not threading.main_thread()
        calls.append(sources)
        if len(calls) in (1, 3):
            assert cancel.wait(5)
            raise DownloadCancelledError("cancelled")

    monkeypatch.setattr(model_actions, "download_models", download)
    monkeypatch.setattr(mw, "show_toast", lambda *a, **k: None)
    # English alone has two distinct ASR choices even without llama.cpp.
    window._chk_enable_mic.setChecked(False)
    daily, short = _show_profiles(window, qtbot, monkeypatch)
    assert daily[0].isEnabled() and short[0].isEnabled()
    daily[0].click()
    before = window._config.model_copy(deep=True)
    actions = window._model_actions
    actions.download.click()
    qtbot.waitUntil(lambda: len(calls) == 1)
    window._start_one_channel("game")
    assert window._pipeline is None
    actions.download.click()
    qtbot.waitUntil(lambda: not actions.busy)
    assert actions.download.text() == "重试下载"
    actions.download.click()
    qtbot.waitUntil(lambda: not actions.busy)
    assert calls[1] == calls[0] and "已就绪" in actions.status.text()
    actions.download.click()
    qtbot.waitUntil(lambda: len(calls) == 3)
    qtbot.waitUntil(short[0].isEnabled)
    short[0].click()
    actions.download.click()
    qtbot.waitUntil(lambda: not actions.busy)
    assert not actions.retry and not actions.status.text() and window._config == before


def test_management_delete_requires_confirmation_and_idle(window, qtbot, monkeypatch):
    from unittest.mock import Mock

    from src.gui import main_window as mw
    from src.utils import download_progress

    download_progress.clear()
    monkeypatch.setattr(mw, "show_toast", lambda *a, **k: None)
    remove = Mock(return_value=1)
    monkeypatch.setattr(mw, "remove_model", remove)
    row = window._nllb_row
    question = Mock(return_value=mw.QMessageBox.StandardButton.Cancel)
    monkeypatch.setattr(mw.QMessageBox, "question", question)
    row.remove.trigger()
    remove.assert_not_called()
    assert question.call_count == 1
    question.return_value = mw.QMessageBox.StandardButton.Yes
    window._channel_busy["mic"] = 1
    row.remove.trigger()
    assert question.call_count == 1
    window._channel_busy.clear()
    row.remove.trigger()
    qtbot.waitUntil(lambda: not window._channel_busy)
    remove.assert_called_once_with(row.source)


def test_management_idle_release_resets_during_use(window, qtbot, monkeypatch):
    import time
    from unittest.mock import Mock

    from src.models.enums import Direction

    pipeline = window._ensure_pipeline()
    engine = Mock(engine_id="economy", active_directions=frozenset(), loading_models=())
    pipeline._engine = engine
    window._model_idle_since = time.monotonic() - 305
    pipeline._inbound_active = True
    window._poll_local_runtime()
    assert window._model_idle_since is None
    pipeline._inbound_active = False
    window._poll_local_runtime()
    assert pipeline.local_engine and not window._channel_busy
    window._model_idle_since = time.monotonic() - 305
    window._poll_local_runtime()
    qtbot.waitUntil(lambda: not window._channel_busy)
    engine.close.assert_called_once()
    assert not pipeline.local_engine and not pipeline.is_channel_active(Direction.INBOUND)


def test_management_warm_requires_save_and_waits_for_actual_readiness(window, qtbot, monkeypatch):
    from unittest.mock import Mock

    from src.gui import main_window as mw
    from src.utils import download_progress

    download_progress.clear()
    monkeypatch.setattr(mw, "show_toast", lambda *a, **k: None)
    daily, _ = _show_profiles(window, qtbot, monkeypatch)
    assert daily[0].isEnabled()
    daily[0].click()
    actions = window._model_actions
    actions.warm.click()
    assert window._pipeline is None
    window._on_save()
    pipeline = window._ensure_pipeline()
    engine = Mock(
        engine_id="economy",
        loading_models=("本地 ASR",),
        preloaded=False,
        active_directions=frozenset(),
    )
    engine.inference.summary.return_value = ""

    def preload(cfg):
        pipeline._engine = engine

    monkeypatch.setattr(pipeline, "preload_local", preload)
    actions.warm.click()
    qtbot.waitUntil(lambda: not window._channel_busy)
    assert actions.status.text() == "预加载中…" and not pipeline.active_channels()
    engine.loading_models = ()
    window._poll_local_runtime()
    assert "失败" in actions.status.text()
    engine.preloaded = True
    window._poll_local_runtime()
    actions.warm.click()
    qtbot.waitUntil(lambda: not window._channel_busy)
    assert actions.status.text() == "已预加载"
    actions.release.click()
    qtbot.waitUntil(lambda: not window._channel_busy)
    assert not pipeline.local_engine


def test_game_gate_override_is_independent_and_survives_disable_and_save(window):
    game = window._cmb_game_vad_sens
    mic = window._cmb_vad_sens
    preroll = window._spn_game_preroll
    assert game.currentData() == "" and preroll.value() == -1
    game.setCurrentIndex(game.findData("low"))
    preroll.setValue(600)
    assert window._is_dirty() and window._config.vad_game_sensitivity is None
    window._load_config_into_ui()
    assert game.currentData() == "" and preroll.value() == -1
    game.setCurrentIndex(game.findData("high"))
    preroll.setValue(0)
    window._chk_vad_game.setChecked(False)
    assert not game.isEnabled() and not preroll.isEnabled()
    window._on_save()
    saved = _saved()
    assert saved.vad_game_preroll_ms == 0 and saved.vad_game_sensitivity == "high"
    assert saved.vad_sensitivity == mic.currentData() == "medium"
    window._load_config_into_ui()
    window._chk_vad_game.setChecked(True)
    assert game.isEnabled() and preroll.isEnabled() and preroll.value() == 0
    assert game.currentData() == "high"
    game.setCurrentIndex(0)
    preroll.setValue(-1)
    window._on_save()
    assert _saved().vad_game_sensitivity is None and _saved().vad_game_preroll_ms is None


def test_paired_caption_keeps_newer_draft_in_both_views(window, monkeypatch):
    from unittest.mock import Mock

    from src.core.pipeline import DirectionState
    from src.engines.base import CaptionUpdate
    from src.models.enums import Direction

    game = Direction.INBOUND
    p = window._ensure_pipeline()
    monkeypatch.setattr(p, "_subtitle_logger", Mock())
    p._directions[game] = DirectionState(game)
    p._inbound_active = True
    session = p.write_metrics.session(game)
    entries = []
    p.subtitle_ready.connect(entries.append)
    try:
        p._on_engine_caption(game, CaptionUpdate(session, 1, "one"))
        p._on_engine_caption(game, CaptionUpdate(session, 2, "two", "第二句"))
        w = window._overlays[game]
        draft = w._lanes[game].draft
        assert draft is not None and draft.translated == "第二句"
        p._on_engine_caption(game, CaptionUpdate(session, 1, "old correction"))
        p._on_engine_caption(game, CaptionUpdate(session, 1, "", final=True))
        p._on_engine_caption(game, CaptionUpdate(session, 1, "one", "第一句", True))
        assert len(entries) == 3
        assert w._lanes[game].draft is draft
        assert "第一句" in w._translated.text()
        assert "第二句" in window._game_preview._text_label.text()
        assert "preserve_draft" not in entries[-1].model_dump()
        p._on_engine_caption(game, CaptionUpdate(session, 2, "two", "第二句", True))
        assert w._lanes[game].draft is None
        assert p._subtitle_logger.log.call_count == 2
        p.write_metrics.reset(game)
        window._clear_channel_preview(game)
        window._on_subtitle_ready(entries[-1])  # Queued before restart, delivered afterwards.
        assert window._game_preview.isHidden()
        p._on_engine_caption(game, CaptionUpdate(session, 3, "late", "过期", True))
        assert len(entries) == 4
    finally:
        p._inbound_active = False
        window._close_overlays()


def test_retracted_preview_keeps_last_final_in_overlay(window, monkeypatch):
    from unittest.mock import Mock

    from src.core.pipeline import DirectionState
    from src.engines.base import CaptionUpdate
    from src.models.enums import Direction

    d = Direction.INBOUND
    pipe = window._ensure_pipeline()
    monkeypatch.setattr(pipe, "_subtitle_logger", Mock())
    pipe._directions[d] = DirectionState(d)
    pipe._inbound_active = True
    session = pipe.write_metrics.session(d)
    try:
        pipe._on_engine_caption(d, CaptionUpdate(session, 1, "Stay", "留下", True))
        pipe._on_engine_caption(d, CaptionUpdate(session, 2, "Go", "出发"))
        overlay = window._overlays[d]
        assert overlay._lanes[d].draft is not None
        pipe._on_engine_caption(d, CaptionUpdate(session, 2, "", final=True))
        assert overlay._lanes[d].draft is None
        assert "留下" in overlay._translated.text()
        assert window._game_preview.isHidden()
        pipe._subtitle_logger.log.assert_called_once()
    finally:
        pipe._inbound_active = False
        window._close_overlays()


def test_game_preset_and_settings_navigation_preserve_drafts(window, qtbot, monkeypatch):
    resets = []
    monkeypatch.setattr(window, "_reset_engine_for_setting", lambda update: resets.append(update))
    window.resize(940, 600)
    window.show()
    window._show_page(3)
    assert window._cmb_game_vocabulary.isVisible()
    assert not window._spn_font.isVisible() and not window._cmb_quality.isVisible()
    window._select_combo_data(window._cmb_game_vocabulary, "DOTA2")
    assert window._is_dirty() and not window._config.game_vocabulary and not resets
    window._show_settings_tab(4)
    assert window._spn_font.isVisible() and window._chk_transcript_logging.isVisible()
    window._show_settings_tab(0)
    assert window._cmb_game_vocabulary.currentData() == "DOTA2"
    window._load_config_into_ui()
    assert not window._is_dirty() and not window._cmb_game_vocabulary.currentData()
    window._select_combo_data(window._cmb_game_vocabulary, "CS2")
    window._on_save()
    assert _saved().game_vocabulary == "CS2" and not _saved().glossary
    assert resets == [{"game_vocabulary": "CS2"}]
    assert not window._is_dirty()
    window._select_combo_data(window._cmb_translation_mode, "economy")
    window._select_combo_data(window._cmb_mt_backend, "hymt")
    window._btn_mt_model.click()
    assert window._settings_stack.currentIndex() == 2
    assert window._sections["model_details"].isChecked()
    qtbot.waitUntil(lambda: not window._cmb_hymt_model.visibleRegion().isEmpty())
    assert window._settings_tab_group.button(0).isVisible()


def test_custom_word_import_preserves_order_and_personal_translations(qtbot):
    from src.gui.corpus_dialog import CorpusDialog

    dialog = CorpusDialog(hotwords=["Zed", "Dire"], glossary={"Dire": "自定译法"})
    qtbot.addWidget(dialog)
    index = dialog._cmb_file.findText("DOTA2 · 英语 → 中文")
    assert index > 0
    for _ in range(2):
        dialog._cmb_file.setCurrentIndex(index)
        dialog._on_import()
    words, terms = dialog.result_corpus()
    assert words[:2] == ["Zed", "Dire"] and words.count("Dire") == 1
    assert terms["Dire"] == "自定译法" and terms["Radiant"] == "天辉"


def test_typed_preferences_persist_without_applying_drafts_or_restarting(window, monkeypatch):
    from src.models.config import TypedPreferences

    monkeypatch.setattr(window, "_reset_economy_engine", lambda *_: pytest.fail("engine reset"))
    monkeypatch.setattr(window, "_reset_engine_for_setting", lambda *_: pytest.fail("engine reset"))
    original_hotkeys = window._config.hotkeys
    draft = HotkeyConfig(enabled=not original_hotkeys.enabled)
    window._hotkeys_draft = draft
    window._phrase_panel.add_phrase("新草稿")
    prefs = TypedPreferences(
        style="standard",
        saved=[
            {
                "source": "zh",
                "target": "en",
                "original": "我真的服了",
                "translation": "I can't even.",
            }
        ],
    )
    assert window._save_typed_preferences(prefs)
    saved = _saved()
    assert saved.typed_preferences == prefs
    assert saved.hotkeys == original_hotkeys and window._hotkeys_draft == draft
    assert all(p.text != "新草稿" for p in saved.quick_phrases.active_group().phrases)
    assert window._is_dirty()
    window._on_save()
    assert _saved().typed_preferences == prefs and _saved().hotkeys == draft
    assert not window._is_dirty()


def test_simultaneous_subtitles_use_consistent_labels(window):
    from PyQt6.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget

    from src.gui.main_window import _PAGE_TITLES

    assert _PAGE_TITLES[0] == "同传字幕"
    assert window._chk_enable_game.text() == "启用同传字幕"
    for widget in window.findChildren(QWidget):
        assert "游戏" not in widget.toolTip()
        if isinstance(widget, (QLabel, QAbstractButton)):
            assert "游戏" not in widget.text()
        if isinstance(widget, QComboBox):
            assert all("游戏" not in widget.itemText(i) for i in range(widget.count()))
