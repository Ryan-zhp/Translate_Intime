"""Linux output-device filtering and sink routing."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from src.audio import device_listing
from src.audio.pulse_env import temporary_pulse_sink

_PACTL = """Sink #55
\tState: RUNNING
\tName: alsa_output.usb-Generic-00.analog-stereo
\tDescription: USB2.0 Device Analog Stereo
Sink #56
\tName: alsa_output.pci-0000_00_1f.3.hdmi-stereo
\tDescription: Built-in Audio Digital Stereo (HDMI)
"""


def _dev(index: int, name: str) -> dict[str, object]:
    return {"index": index, "name": name, "channels": 2, "sample_rate": 48000, "hostapi": "ALSA"}


def test_linux_outputs_keep_only_named_sinks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        device_listing.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=_PACTL)
    )
    alsa = [
        _dev(1, "a52"),
        _dev(2, "lavrate"),
        _dev(3, "HDA Intel PCH: HDMI 0 (hw:0,3)"),
        _dev(4, "Default Sink"),
        _dev(5, "alsa_output.pci-0000_00_1f.3.hdmi-stereo"),
        _dev(6, "default"),
    ]

    result = device_listing._linux_output_devices(alsa)

    assert [(d["index"], d["name"]) for d in result] == [
        ("alsa_output.usb-Generic-00.analog-stereo", "USB2.0 Device Analog Stereo"),
        ("alsa_output.pci-0000_00_1f.3.hdmi-stereo", "Built-in Audio Digital Stereo (HDMI)"),
    ]


def test_linux_outputs_without_pactl_drop_pseudo_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    def _missing(*_a: object, **_k: object) -> None:
        raise FileNotFoundError("pactl")

    monkeypatch.setattr(device_listing.subprocess, "run", _missing)

    result = device_listing._linux_output_devices(
        [_dev(1, "a52"), _dev(2, "HDA Intel PCH: ALC897 Analog (hw:0,0)")]
    )

    assert [d["index"] for d in result] == [2]


def test_temporary_sink_sets_pulse_and_pipewire(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PULSE_SINK", raising=False)
    monkeypatch.setenv("PIPEWIRE_NODE", "previous")

    with temporary_pulse_sink("my_sink"):
        assert os.environ["PULSE_SINK"] == "my_sink"
        assert os.environ["PIPEWIRE_NODE"] == "my_sink"

    assert "PULSE_SINK" not in os.environ
    assert os.environ["PIPEWIRE_NODE"] == "previous"


def test_default_stream_cannot_inherit_concurrent_temporary_sink(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, RLock

    from src.audio import pulse_env

    attempting = Event()
    lock = RLock()

    class ObservedLock:
        def __enter__(self):
            attempting.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    monkeypatch.setattr(pulse_env, "_PULSE_ENV_LOCK", ObservedLock())
    monkeypatch.delenv("PULSE_SINK", raising=False)
    monkeypatch.setenv("PIPEWIRE_NODE", "original")

    def open_default():
        with temporary_pulse_sink(None):
            route = os.getenv("PULSE_SINK"), os.getenv("PIPEWIRE_NODE")
            attempting.set()  # A caller bypassing the lock also reaches the barrier.
            return route

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(OSError, match="open failed"), temporary_pulse_sink("private"):
            attempting.clear()
            default = pool.submit(open_default)
            assert attempting.wait(3)
            raise OSError("open failed")
        assert default.result(timeout=3) == (None, "original")


@pytest.mark.parametrize("direction", ["input", "output"])
def test_portaudio_keeps_distinct_prefixes_and_same_api_duplicates(monkeypatch, direction):
    devices = [
        {"name": name, "hostapi": api, f"max_{direction}_channels": 2}
        for name, api in [
            ("USB", 0),
            ("USB Pro", 1),
            ("Twin", 1),
            ("Twin", 1),
            ("Twin", 0),
            ("Solo", 0),
            ("Solo", 1),
        ]
    ]
    monkeypatch.setattr(
        device_listing, "sounddevice", lambda: SimpleNamespace(query_devices=lambda: devices)
    )
    monkeypatch.setattr(device_listing, "_hostapi_name", lambda api: ["MME", "Windows WASAPI"][api])
    monkeypatch.setattr(device_listing, "list_pulse_sinks", lambda: [])
    listed = getattr(device_listing, f"list_{direction}_devices")()
    assert {(d["index"], d["name"]) for d in listed} == {
        (0, "USB"),
        (1, "USB Pro"),
        (2, "Twin"),
        (3, "Twin"),
        (4, "Twin"),
        (6, "Solo"),
    }


@pytest.mark.parametrize(
    "choices,saved,name,row",
    [
        ([(2, "Mic"), (3, "Mic")], 1, "Mic", None),
        ([(2, "Mic"), (3, "Mic")], 3, "Mic", 1),
        ([(0, "Mic")], 0, "", 0),
        ([(0, "Mic")], 1, "Mic", 0),
        ([(0, "Mic")], 0, "Other", None),
        ([(0, "Mic")], "0", "Mic", None),
        ([("0", "Mic")], 0, "Mic", None),
        ([("sink2", "USB")], "sink1", "USB", None),
        ([("sink1", "USB")], "sink1", "USB", 0),
        ([("sink1", "USB")], "sink1", "Other", None),
        ([(2, "Mic")], None, "", None),
    ],
)
def test_device_matching_never_guesses_across_backends(choices, saved, name, row):
    from src.audio.device_guard import saved_device_index

    assert saved_device_index(choices, saved, name) == row


def test_main_import_does_not_load_portaudio(tmp_path):
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['sounddevice'] = None; import src.main"],
        env={**os.environ, "HOME": str(tmp_path), "QT_QPA_PLATFORM": "offscreen"},
        check=True,
        timeout=20,
    )


def test_failed_linux_probe_is_bounded_and_only_refresh_retries(monkeypatch):
    import subprocess
    import sys
    from unittest.mock import Mock

    from src.audio import portaudio, stream
    from src.core.audio_capture import AudioCapture
    from src.core.audio_player import AudioPlayer

    fake = SimpleNamespace(query_devices=lambda: [])
    probe = Mock(side_effect=[subprocess.TimeoutExpired("probe", 4), None])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    monkeypatch.setitem(sys.modules, "pyaudio", None)
    monkeypatch.setattr(portaudio, "_backend", None)
    monkeypatch.setattr(portaudio, "_failed", False)
    monkeypatch.setattr(portaudio.subprocess, "run", probe)
    monkeypatch.setattr(
        device_listing, "list_pulse_sinks", lambda: [{"name": "sink", "description": "Output"}]
    )
    monkeypatch.setattr(stream, "IS_WINDOWS", False)
    monkeypatch.setattr(
        stream,
        "_add_pulse_devices",
        lambda result, seen: result["input"].append({"id": "sink.monitor"}),
    )
    with pytest.raises(portaudio.AudioUnavailableError):
        AudioCapture.list_input_devices()
    assert AudioPlayer.list_devices()[0]["index"] == "sink"
    assert stream.list_audio_devices()["input"] == [{"id": "sink.monitor"}]
    assert portaudio._backend is None and probe.call_count == 1
    assert 0 < probe.call_args.kwargs["timeout"] <= 5
    assert device_listing.rescan_portaudio()
    assert portaudio.sounddevice() is fake and probe.call_count == 2


def test_failed_reinitialization_does_not_terminate_twice(monkeypatch):
    from unittest.mock import Mock

    from src.audio import portaudio

    fake = SimpleNamespace(_initialized=1)
    fake._terminate = Mock(side_effect=lambda: setattr(fake, "_initialized", 0))
    fake._initialize = Mock(side_effect=[RuntimeError("offline"), None])
    monkeypatch.setattr(portaudio, "_backend", fake)
    monkeypatch.setattr(portaudio, "_failed", False)
    monkeypatch.setattr(portaudio, "_probe_linux", lambda: None)
    assert not device_listing.rescan_portaudio()
    with pytest.raises(portaudio.AudioUnavailableError):
        portaudio.sounddevice()
    assert device_listing.rescan_portaudio()
    assert portaudio.sounddevice() is fake
    fake._terminate.assert_called_once()
    assert fake._initialize.call_count == 2
