"""Saved audio devices are re-identified by name when their index changes."""

from __future__ import annotations

import pytest


@pytest.fixture
def make_window(qtbot, tmp_path, monkeypatch):
    from src.audio import stream
    from src.gui import main_window as mw
    from src.utils import config_manager

    devices: dict[str, list[dict]] = {"in": [], "out": []}
    monkeypatch.setattr(config_manager, "_config_path", lambda: tmp_path / "config.json")
    monkeypatch.setattr(mw, "resolve_log_dir", lambda _value: tmp_path / "logs")
    monkeypatch.setattr(mw.GlobalHotkeys, "start", lambda self, *a, **k: None, raising=False)
    monkeypatch.setattr(mw.MainWindow, "_start_resource_monitor", lambda self: None)
    monkeypatch.setattr(mw.MainWindow, "_ask_unsaved", lambda self, _action: "discard")
    monkeypatch.setattr(mw.AudioCapture, "list_input_devices", staticmethod(lambda: devices["in"]))
    monkeypatch.setattr(mw.AudioPlayer, "list_devices", staticmethod(lambda: devices["out"]))
    monkeypatch.setattr(stream, "list_audio_devices", lambda: {"input": [], "output": []})
    windows = []

    def make(cfg_updates: dict, inputs: list[dict], *, wait=True):
        devices["in"] = inputs
        devices["out"] = [{"index": 9, "name": "Headphones"}]
        cfg = config_manager.AppConfigModel(log_dir=str(tmp_path)).model_copy(update=cfg_updates)
        config_manager.save_config(cfg)
        win = mw.MainWindow()
        qtbot.addWidget(win)
        if wait:
            qtbot.waitUntil(lambda: not win._scanning_devices)
        windows.append(win)
        return win

    yield make
    for win in windows:
        win._closing = True
        win._channel_ops.shutdown(wait=True)


def test_replugged_mic_is_found_by_name(make_window) -> None:
    win = make_window(
        {"input_device": 3, "input_device_name": "USB Mic"},
        [{"index": 2, "name": "Built-in Mic"}, {"index": 5, "name": "USB Mic"}],
    )

    assert win._cmb_input.currentData() == 5
    assert win._config.input_device == 5
    assert not win._is_dirty()


def test_unplugged_device_keeps_setting_and_blocks_start(make_window) -> None:
    win = make_window(
        {"input_device": 3, "input_device_name": "USB Mic"},
        [{"index": 2, "name": "Built-in Mic"}],
    )

    assert "未连接" in win._cmb_input.currentText()
    assert win._config.input_device == 3
    assert not win._is_dirty()
    assert win._missing_devices("mic") == ["USB Mic"]


def test_legacy_index_only_config_gains_the_device_name(make_window) -> None:
    win = make_window({"input_device": 2}, [{"index": 2, "name": "Built-in Mic"}])

    assert win._config.input_device_name == "Built-in Mic"
    assert not win._is_dirty()


def test_same_name_entries_keep_the_saved_index(make_window) -> None:
    win = make_window(
        {"loopback_device": 7, "loopback_device_name": "CABLE Output"},
        [{"index": 4, "name": "CABLE Output"}, {"index": 7, "name": "CABLE Output"}],
    )

    assert win._cmb_loopback.currentData() == 7
    assert win._config.loopback_device == 7


def test_refresh_does_not_reinit_audio_while_a_channel_runs(
    make_window, monkeypatch, qtbot
) -> None:
    from src.audio import device_listing

    calls: list[int] = []
    monkeypatch.setattr(device_listing, "rescan_portaudio", lambda: calls.append(1) or True)
    win = make_window({}, [{"index": 2, "name": "Built-in Mic"}])

    win._channel_busy["game"] += 1
    win._on_refresh_devices()
    assert calls == []

    win._channel_busy.clear()
    win._on_refresh_devices()
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert calls == [1]


def test_fresh_config_is_not_reported_as_unsaved(make_window) -> None:
    win = make_window({}, [{"index": 2, "name": "Built-in Mic"}])

    assert not win._is_dirty()


def test_ambiguous_replug_never_picks_first_and_keeps_saved_setting(
    make_window, monkeypatch, qtbot
):
    from src.gui import main_window as mw

    devices = [{"index": n, "name": "USB Mic"} for n in (2, 4)]
    win = make_window({"input_device": 3, "input_device_name": "USB Mic"}, devices)
    assert win._missing_devices("mic") == ["USB Mic"]
    assert win._cmb_input.currentData() == win._config.input_device == 3
    assert win._cmb_input.itemText(1) != win._cmb_input.itemText(2)
    assert not win._is_dirty()
    assert len(win._setup_devices().microphones) == 2
    monkeypatch.setattr(mw.QMessageBox, "warning", lambda *args: None)
    assert not win._validate_devices_for_start("mic")
    devices.reverse()
    win._scan_devices(rescan=False)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._missing_devices("mic") == ["USB Mic"]
    devices.append({"index": 3, "name": "USB Mic"})
    win._scan_devices(rescan=False)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._missing_devices("mic") == [] and win._cmb_input.currentData() == 3


def test_named_output_never_migrates_to_another_sink_with_same_label(
    make_window, monkeypatch, qtbot
):
    from src.gui import main_window as mw

    win = make_window(
        {"output_device": "old", "output_device_name": "Headphones", "play_game_voice": True}, []
    )
    assert win._config.output_device == "old" and win._missing_devices("game") == ["Headphones"]
    devices = [{"index": "new", "name": "Headphones"}]
    monkeypatch.setattr(mw.AudioPlayer, "list_devices", staticmethod(lambda: devices))
    win._scan_devices(rescan=False)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._missing_devices("game") == ["Headphones"]
    assert win._config.output_device == "old" and not win._is_dirty()
    devices.append({"index": "old", "name": "Headphones"})
    win._scan_devices(rescan=False)
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._missing_devices("game") == []
    assert win._cmb_output.currentData() == "old"
    assert win._cmb_output.itemText(1) != win._cmb_output.itemText(2)


def test_setup_distinguishes_duplicates_without_changing_endpoint(qtbot):
    from src.core.quick_setup import Endpoint
    from src.gui.quick_setup import _devices

    devices = [Endpoint(key, "USB") for key in (2, 3)]
    combo = _devices(devices, 1, "USB", "选择设备")
    qtbot.addWidget(combo)
    assert combo.currentData() is None
    assert combo.itemText(1) != combo.itemText(2)
    assert combo.itemData(2) == devices[1]
    single = _devices(devices[:1], 1, "USB", "选择设备")
    qtbot.addWidget(single)
    assert single.currentData() == devices[0] and single.currentText() == "USB"


def test_refresh_preserves_open_audio_streams(make_window, monkeypatch):
    from types import SimpleNamespace

    from src.audio import device_listing

    win = make_window({}, [])
    calls = []
    monkeypatch.setattr(device_listing, "rescan_portaudio", lambda: calls.append(1) or True)
    stream = SimpleNamespace(active=True)
    monkeypatch.setattr(win._music, "_stream", stream)
    win._on_refresh_devices()
    win._music.pause()
    win._on_refresh_devices()
    win._music._stream = None
    monkeypatch.setattr(win, "_preview_thread", SimpleNamespace(is_alive=lambda: True))
    win._on_refresh_devices()
    win._preview_thread = None
    assert calls == []


def test_offline_scan_and_retry_preserve_selection(make_window, monkeypatch, qtbot):
    import threading

    from src.audio import device_listing
    from src.audio.portaudio import AudioUnavailableError
    from src.gui import main_window as mw

    entered, release = threading.Event(), threading.Event()
    worker_ids = []
    online = False

    def inputs():
        worker_ids.append(threading.get_ident())
        if not online:
            entered.set()
            release.wait(5)
            raise AudioUnavailableError("offline")
        return [{"index": 5, "name": "USB Mic"}]

    monkeypatch.setattr(mw.AudioCapture, "list_input_devices", staticmethod(inputs))
    monkeypatch.setattr(mw.AudioPlayer, "list_devices", staticmethod(lambda: []))
    monkeypatch.setattr(device_listing, "rescan_portaudio", lambda: online)
    win = make_window(
        {"input_device": 3, "input_device_name": "USB Mic", "play_mic_voice": False}, [], wait=False
    )
    try:
        win.show()
        win.open_quick_setup(first_run=True)
        qtbot.waitUntil(entered.is_set)
        assert win.isVisible() and win._setup_dialog is None and win._scanning_devices
        assert len(worker_ids) == 1 and worker_ids[0] != threading.get_ident()
        win._on_refresh_devices()
        assert not win._start_music_playback()
    finally:
        release.set()
    qtbot.waitUntil(lambda: win._setup_dialog is not None)
    win._setup_dialog.reject()
    assert not win._setup_devices().microphones and not win._setup_devices().outputs
    assert win._cmb_input.currentData() == 3 and not win._is_dirty()
    logs = []
    monkeypatch.setattr(win, "_append_log", logs.append)
    win._on_refresh_devices()
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._devices.failed and "未完成" in logs[-1]
    assert "USB Mic" in win._missing_devices("mic")
    assert "不可用" in win._cmb_output.currentText()
    assert win._cmb_output.currentData(win._DEVICE_MISSING_ROLE)
    assert win._cmb_loopback.currentData(win._DEVICE_MISSING_ROLE)
    assert win._config.input_device == 3 and not win._is_dirty()
    online = True
    win._on_refresh_devices()
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert not win._devices.failed and "已重新扫描" in logs[-1]
    assert win._cmb_input.currentData() == win._config.input_device == 5
    assert not win._is_dirty() and len(worker_ids) == 2


def test_refresh_keeps_unsaved_device_draft(make_window, monkeypatch, qtbot):
    from src.audio import device_listing

    items = [{"index": 1, "name": "Desk"}, {"index": 2, "name": "USB"}]
    win = make_window({"input_device": 1, "input_device_name": "Desk"}, items)
    win._cmb_input.setCurrentIndex(win._cmb_input.findData(2))
    items[1] = {"index": 7, "name": "USB"}
    monkeypatch.setattr(device_listing, "rescan_portaudio", lambda: True)
    win._on_refresh_devices()
    qtbot.waitUntil(lambda: not win._scanning_devices)
    assert win._cmb_input.currentData() == 7 and win._is_dirty()
    assert win._config.input_device == 1 and win._config.input_device_name == "Desk"
