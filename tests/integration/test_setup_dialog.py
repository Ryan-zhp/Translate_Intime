"""Use normal main-window editors and persistence, without touching hardware."""

import threading
from unittest.mock import Mock

import pytest

from src.audio import diagnostics, stream
from src.gui import main_window as mw
from src.utils import config_manager, offline
from src.utils.hold_key import HoldKeyListener


@pytest.fixture
def panel(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(config_manager, "_config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(mw, "resolve_log_dir", lambda _: tmp_path)
    monkeypatch.setattr(mw, "show_toast", Mock())
    monkeypatch.setattr(mw.GlobalHotkeys, "start", Mock())
    monkeypatch.setattr(HoldKeyListener, "_start_global", Mock())
    monkeypatch.setattr(mw.MainWindow, "_start_resource_monitor", Mock())
    monkeypatch.setattr(mw.MainWindow, "_ask_unsaved", Mock(return_value="discard"))
    monkeypatch.setattr(
        mw.AudioCapture,
        "list_input_devices",
        staticmethod(
            lambda: [{"index": 0, "name": "USB Mic"}, {"index": 6, "name": "CABLE Output"}]
        ),
    )
    monkeypatch.setattr(
        mw.AudioPlayer,
        "list_devices",
        staticmethod(
            lambda: [{"index": 7, "name": "CABLE Input"}, {"index": 8, "name": "USB Headphones"}]
        ),
    )
    monkeypatch.setattr(
        stream,
        "list_audio_devices",
        lambda: {"input": [{"id": "speaker.monitor", "name": "Monitor of Speaker"}], "output": []},
    )
    win = mw.MainWindow()
    qtbot.addWidget(win)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    win.show()
    yield win
    win.close()


def test_first_run_cancel_never_starts_or_saves(panel, monkeypatch):
    start = Mock()
    monkeypatch.setattr(panel, "_start_one_channel", start)
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    assert d.engine.currentData() == "local" and d.scene.currentData() == "listen"
    d.profile.setCurrentIndex(2)
    d.next.click()
    panel._on_hotkey("toggle_mic")
    d.reject()
    start.assert_not_called()
    assert panel._setup_dialog is None and config_manager.is_first_launch()
    assert not panel._config.offline_on_start and not panel._is_dirty()


def test_subtitles_only_saves_without_mic_or_model_download(panel):
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.theirs.setCurrentIndex(0)
    assert not d.next.isEnabled() and not d.file_test.isEnabled()
    d.theirs.setCurrentIndex(1)
    d.next.click()
    assert d.mic.isHidden() and d.next.isEnabled()
    d.next.click()
    cfg = config_manager.load_config()
    assert cfg.enable_game and not cfg.enable_mic and not cfg.play_mic_voice
    assert cfg.loopback_device == "speaker.monitor" and cfg.translation_mode == "economy"
    assert not panel._is_dirty() and not config_manager.is_first_launch()
    assert panel._pipeline is None and panel._current_tab_index == 0
    assert panel._cmb_game_target.currentData() == cfg.source_language


def test_duplex_does_not_select_real_mic_until_confirmed(panel):
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.scene.setCurrentIndex(1)
    d.profile.setCurrentIndex(1)
    d.next.click()
    assert not d.next.isEnabled() and d.mic.count() == 2
    assert d.monitor.count() == 2 and d.output.currentData().device == 7
    assert "CABLE Output" in d.route.text()
    d.mic.setCurrentIndex(1)
    d.monitor.setCurrentIndex(1)
    d.backend.setCurrentIndex(1)
    d.next.click()
    cfg = config_manager.load_config()
    assert cfg.enable_mic and cfg.mic_mode == "hold" and cfg.input_device == 0
    assert cfg.play_mic_voice and cfg.output_device_name == "CABLE Input"
    assert cfg.monitor_device == 8 and cfg.quality_preset == "turbo"
    assert cfg.capture_backend == "application" and panel._cmb_application.currentData() is None
    assert not panel._is_dirty() and panel._pipeline is None


def test_offline_save_does_not_claim_current_session_is_offline(panel, monkeypatch):
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.engine.setCurrentIndex(1)
    d.profile.setCurrentIndex(2)
    assert not d.engine.isEnabled() and d.engine.currentData() == "local"
    d.next.click()
    d.next.click()
    cfg = config_manager.load_config()
    assert cfg.offline_on_start and not cfg.transcript_logging_enabled and not offline.enabled()
    assert "重启" in panel._status_label.text()
    notice = Mock()
    monkeypatch.setattr(panel, "_show_error_once", notice)
    panel._on_channel_toggle("game")
    notice.assert_called_once()
    assert panel._pipeline is None


def test_save_failure_preserves_dialog_and_configuration(panel, monkeypatch):
    previous = panel._config
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.next.click()
    monkeypatch.setattr(mw, "save_config", Mock(side_effect=OSError("disk full")))
    d.next.click()
    assert panel._config is previous and config_manager.is_first_launch()
    assert panel._setup_dialog is d and "disk full" in d.feedback.text()
    d.reject()


def test_diagnostics_is_temporary_and_can_cancel_worker(panel, monkeypatch, qtbot):
    started = threading.Event()
    ended = threading.Event()
    release = threading.Event()
    rescan = Mock()
    monkeypatch.setattr("src.audio.device_listing.rescan_portaudio", rescan)
    threads = []

    def probe(endpoint, cancel):
        threads.append(threading.get_ident())
        started.set()
        if cancel.wait(3):
            ended.set()
            release.wait(3)
        return "done"

    monkeypatch.setattr(diagnostics, "test_microphone", probe)
    panel.open_quick_setup(diagnostics_only=True)
    d = panel._setup_dialog
    assert d.next.isHidden() and not started.is_set()
    d.mic.setCurrentIndex(1)
    d.mic_test.click()
    qtbot.waitUntil(started.is_set)
    assert threads != [threading.get_ident()] and not d.pages.isEnabled()
    d.reject()
    qtbot.waitUntil(ended.is_set)
    try:
        panel._on_refresh_devices()
        rescan.assert_not_called()
    finally:
        release.set()
    qtbot.waitUntil(panel._pending_setup.done)
    panel._on_refresh_devices()
    qtbot.waitUntil(lambda: not panel._scanning_devices)
    rescan.assert_called_once()
    assert config_manager.is_first_launch() and panel._pipeline is None


def test_check_models_only_checks_requested_directions(panel, monkeypatch, qtbot):
    from src.engines.pipeline import offline_resources

    check = Mock()
    monkeypatch.setattr(offline_resources, "check_channel", check)
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.file_test.click()
    qtbot.waitUntil(lambda: d._future is None)
    assert "校验通过" in d.feedback.text() and check.call_count == 1
    assert check.call_args.args[2] is False
    d.scene.setCurrentIndex(1)
    d.file_test.click()
    qtbot.waitUntil(lambda: d._future is None)
    assert check.call_count == 3 and check.call_args.args[2] is True
    assert config_manager.is_first_launch()
    d.reject()


def test_inflight_channel_or_unsaved_draft_does_not_get_replaced(panel, monkeypatch):
    warning = Mock()
    monkeypatch.setattr(panel, "_show_error_once", warning)
    panel._channel_busy["game"] += 1
    panel.open_quick_setup(diagnostics_only=True)
    warning.assert_called_once()
    panel._channel_busy.clear()
    panel._cmb_mic_mode.setCurrentIndex(1)
    monkeypatch.setattr(panel, "_ask_unsaved", lambda _: "cancel")
    panel.open_quick_setup()
    assert panel._setup_dialog is None and panel._is_dirty()
    assert panel._cmb_mic_mode.currentData() == "hold"
    monkeypatch.setattr(panel, "_ask_unsaved", lambda _: "discard")


def test_local_voice_limit_is_explained_before_devices(panel):
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.theirs.setCurrentIndex(d.theirs.findData("ja"))
    d.scene.setCurrentIndex(1)
    assert not d.next.isEnabled() and not d.file_test.isEnabled()
    assert "只看字幕" in d.feedback.text()
    d.scene.setCurrentIndex(0)
    assert d.next.isEnabled() and d.file_test.isEnabled()
    d.reject()


def test_successful_probe_keeps_blocking_reason(panel, monkeypatch, qtbot):
    monkeypatch.setattr(diagnostics, "test_headphones", lambda *_: "短音已写入")
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.scene.setCurrentIndex(1)
    d.next.click()
    d.monitor.setCurrentIndex(1)
    d.ear_test.click()
    qtbot.waitUntil(lambda: d.pending is None)
    assert "短音已写入" in d.feedback.text() and "真实麦克风" in d.feedback.text()
    assert not d.next.isEnabled()
    d.reject()


def test_private_preset_turns_off_existing_session_logger(panel, tmp_path):
    panel._config.log_dir = str(tmp_path)
    pipeline = panel._ensure_pipeline()
    assert pipeline._subtitle_logger.enabled
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.profile.setCurrentIndex(2)
    d.next.click()
    d.next.click()
    assert not pipeline._subtitle_logger.enabled


def test_setup_shows_only_relevant_warnings_and_no_success_toast(panel):
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    assert d.feedback.isHidden() and "联网下载" in d.description.text()
    assert "记录保存在本机" in d.description.text()
    d.engine.setCurrentIndex(1)
    assert "音频" in d.description.text() and "计费" in d.description.text()
    d.profile.setCurrentIndex(2)
    assert "重启" in d.description.text() and "关闭翻译记录" in d.description.text()
    assert "计费" not in d.description.text()
    d.profile.setCurrentIndex(0)
    d.theirs.setCurrentIndex(d.mine.currentIndex())
    assert d.feedback.isVisible() and not d.next.isEnabled()
    d.theirs.setCurrentIndex(1)
    assert d.feedback.isHidden() and d.next.isEnabled()
    scene_height = d.height()
    d.next.click()
    assert d.height() < scene_height
    assert d.route.isHidden() and d.feedback.isHidden()
    compact_height = d.pages.height()
    d.backend.setCurrentIndex(1)
    assert d.route.isVisible() and "选择应用" in d.route.text()
    d.back.click()
    d.scene.setCurrentIndex(1)
    d.next.click()
    assert d.pages.height() > compact_height
    assert "队友" in d.route.text() and "不保存" in d.route.text()
    assert not d.next.isEnabled()
    d.mic.setCurrentIndex(1)
    assert d.feedback.isHidden()
    d.next.click()
    assert panel._setup_dialog is None and panel._pipeline is None
    mw.show_toast.assert_not_called()


def test_cloud_setup_missing_key_keeps_actionable_notice(panel, monkeypatch):
    monkeypatch.setattr(
        "src.core.volc_engine.resolve_volc_credentials", lambda *_: ("", "", "api_key")
    )
    panel.open_quick_setup(first_run=True)
    d = panel._setup_dialog
    d.engine.setCurrentIndex(1)
    d.next.click()
    d.next.click()
    mw.show_toast.assert_called_once()
    assert "云端服务" in mw.show_toast.call_args.args[0]
    assert panel._pipeline is None
