"""PyAudio capture: native-rate fallback, off-callback delivery, stall detection."""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest

from src.core import audio_capture
from src.core.audio_capture import AudioCapture
from src.core.mic_control import MicControl
from src.models.enums import Direction
from src.utils.audio_utils import StreamResampler


def test_chunked_resampling_matches_a_single_pass() -> None:
    sr = 44100
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    whole = StreamResampler(sr, 16000).process(tone)
    stream = StreamResampler(sr, 16000)
    step = 1771
    parts = [stream.process(tone[i : i + step]) for i in range(0, len(tone), step)]

    np.testing.assert_array_equal(np.concatenate(parts), whole)


class _FakeStream:
    def __init__(self, callback) -> None:
        self.callback = callback

    def get_time(self) -> float:
        return 5.0

    def start_stream(self) -> None:
        return None

    def stop_stream(self) -> None:
        return None

    def close(self) -> None:
        return None


@pytest.fixture
def fake_pyaudio(monkeypatch, tmp_path):
    monkeypatch.setenv("PIPEWIRE_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("PIPEWIRE_REMOTE", "pipewire-0")
    opened: list[dict] = []

    class PyAudio:
        def open(self, **kw):
            opened.append(kw)
            if kw["rate"] == 16000:
                raise OSError("[Errno -9997] Invalid sample rate")
            return _FakeStream(kw["stream_callback"])

        def get_device_info_by_index(self, _i):
            return {"defaultSampleRate": 48000.0, "maxInputChannels": 2}

        def terminate(self) -> None:
            return None

    module = types.SimpleNamespace(PyAudio=PyAudio, paInt16=8, paContinue=0)
    monkeypatch.setitem(sys.modules, "pyaudio", module)
    return opened


def test_wasapi_style_device_opens_at_native_rate_and_is_downmixed(fake_pyaudio) -> None:
    capture = AudioCapture(Direction.OUTBOUND, 3)
    got: list[bytes] = []
    callback_thread: list[str] = []
    capture.on_pcm = lambda pcm: (
        got.append(pcm),
        callback_thread.append(threading.current_thread().name),
    )
    capture.start()
    try:
        assert [o["rate"] for o in fake_pyaudio] == [16000, 48000]
        stereo = np.full((1920, 2), 8000, dtype=np.int16).tobytes()  # 40 ms @ 48 kHz
        cb = fake_pyaudio[-1]["stream_callback"]
        for _ in range(5):
            cb(stereo, 1920, {}, 0)
        deadline = time.monotonic() + 2
        while sum(len(p) for p in got) < 4 * 640 * 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        capture.stop()

    samples = np.frombuffer(b"".join(got), dtype=np.int16)
    assert 4 * 640 <= len(samples) <= 5 * 640
    assert callback_thread[0].startswith("capture-")


def test_device_that_stops_delivering_reports_an_error(fake_pyaudio, monkeypatch) -> None:
    monkeypatch.setattr(audio_capture, "_STALL_SECONDS", 0.2)
    capture = AudioCapture(Direction.INBOUND, 3)
    errors: list[Exception] = []
    capture.on_error = errors.append
    capture.start()
    deadline = time.monotonic() + 3
    while not errors and time.monotonic() < deadline:
        time.sleep(0.05)
    capture.stop()

    assert errors and "无数据" in str(errors[0])


def test_reopened_capture_rejects_previous_driver_callback(fake_pyaudio):
    capture = AudioCapture(Direction.INBOUND, 3)
    got = []
    capture.on_pcm = got.append
    for _ in range(10):
        capture.start()
        old = fake_pyaudio[-1]["stream_callback"]
        pump = capture._thread
        capture.stop()
        assert not pump.is_alive()
        capture.start()
        try:
            old(bytes(1920 * 4), 1920, {}, 0)
            assert capture._raw.empty()
        finally:
            capture.stop()
    assert not got


@pytest.mark.parametrize("rate,channels", [(16000, 1), (48000, 2)])
@pytest.mark.parametrize("delay", [0.08, 0.02])
def test_hold_rejects_whole_long_block_crossing_press(
    monkeypatch, fake_pyaudio, rate, channels, delay
):
    now = 10.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    capture._pyaudio = sys.modules["pyaudio"].PyAudio()
    capture._running = True
    control = capture.mic_control = MicControl("hold")
    control.hold(True)
    capture._hold_clock.synchronize(lambda: 6.94)
    cb = capture._callback if rate == 16000 else capture._open_pyaudio(rate, channels, 3).callback
    timing = {"current_time": 7.0, "input_buffer_adc_time": 7.0 - delay}
    frames = rate * 80 // 1000
    block = b"\x00\x11" * frames * channels
    now += 0.06
    cb(block, frames, timing, 0)
    stamp, data = capture._raw.get_nowait()
    assert stamp == 0 and not any(data)
    now += 0.08
    cb(block, frames, {"current_time": 7.08, "input_buffer_adc_time": 7.0}, 0)
    assert capture._raw.get_nowait() == (control.stamp(), block)


def test_hold_callback_keeps_minimum_guard_for_short_blocks(monkeypatch, fake_pyaudio):
    now = 10.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    control.hold(True)
    data = b"\x00\x11" * 320
    capture._hold_clock.synchronize(lambda: 8.93)
    now += 0.03
    capture._callback(data, 320, {"current_time": 8.96, "input_buffer_adc_time": 8.94}, 0)
    assert capture._raw.get_nowait() == (0, bytes(len(data)))
    assert not capture._hold_clock.failed


def test_hold_clock_uses_adc_age_even_when_callback_is_punctual(monkeypatch, fake_pyaudio):
    now = 10.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    capture._hold_clock.synchronize(lambda: 8.93)
    control.hold(True)
    now += 0.07
    capture._callback(
        bytes([11]) * 640, 320, {"current_time": 9.0, "input_buffer_adc_time": 8.9}, 0
    )
    assert capture._raw.get_nowait() == (0, bytes(640))
    assert not capture._hold_clock.failed


@pytest.mark.parametrize("rate", [44100, 48000])
def test_resampler_keeps_same_press_tail_but_never_carries_it_into_next_press(rate):
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    capture._resampler = StreamResampler(rate, 16000)
    got = []
    capture.on_held_pcm = lambda pcm, stamp: got.append((stamp, pcm))
    loud = b"\x00\x40" * (rate // 25)
    silence = bytes(len(loud))
    control.hold(True)
    first = control.stamp()
    for block in (loud, silence, loud):
        capture._deliver_input(first, block)
    assert got[1][0] == first and any(got[1][1])
    # If the worker misses all the zero-stamped blocks, the next press is still independent.
    control.hold(False)
    control.hold(True)
    capture._deliver_input(control.stamp(), silence)
    assert got[-1][0] != first
    assert got[-1][1] == bytes(1280)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"current_time": 5.12},
        {"input_buffer_adc_time": 5.08},
        {"input_buffer_adc_time": None, "current_time": 5.12},
        {"input_buffer_adc_time": 5.12, "current_time": 5.12},
        {"input_buffer_adc_time": 5.08, "current_time": float("inf")},
        {"current_time": 5.12, "input_buffer_adc_time": 0.0},
        {"current_time": 5.12, "input_buffer_adc_time": float("nan")},
        {"current_time": float("nan"), "input_buffer_adc_time": 5.08},
        {"current_time": 5.12, "input_buffer_adc_time": float("inf")},
        {"current_time": 5.12, "input_buffer_adc_time": 5.13},
        {"current_time": 5.12, "input_buffer_adc_time": 4.96},  # duplicate ADC
        {"current_time": 5.12, "input_buffer_adc_time": 4.95},  # reversed ADC
        {"current_time": 4.99, "input_buffer_adc_time": 4.97},  # reversed callback
        {"current_time": 15.12, "input_buffer_adc_time": 15.08},  # clock jumped ahead
    ],
)
def test_bad_hold_clock_never_forwards_pcm_or_reopens_on_a_later_frame(
    fake_pyaudio, monkeypatch, bad
):
    now = 12.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    errors = []
    got = []
    failed = threading.Event()
    capture.on_held_pcm = lambda pcm, stamp: got.append(pcm) if pcm else None
    capture.on_error = lambda exc: (errors.append(str(exc)), failed.set())
    capture.start()
    try:
        cb = fake_pyaudio[-1]["stream_callback"]
        pcm = b"\x00\x10" * 3840
        cb(pcm, 1920, {"current_time": 5.0, "input_buffer_adc_time": 4.96}, 0)
        control.hold(True)
        now += 0.25
        cb(pcm, 1920, bad, 0)
        cb(pcm, 1920, {"current_time": 5.24, "input_buffer_adc_time": 5.20}, 0)
        assert failed.wait(2)
        assert not capture.is_running() and not got
        assert len(errors) == 1 and "采集时间" in errors[0]
    finally:
        capture.stop()


def test_delayed_native_callback_is_not_rebased_to_python_arrival(fake_pyaudio, monkeypatch):
    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    got = []
    ready = threading.Event()
    capture.on_held_pcm = lambda pcm, stamp: (got.append(pcm), ready.set()) if pcm else None
    capture.start()
    try:
        cb = fake_pyaudio[-1]["stream_callback"]
        now += 0.1
        control.hold(True)
        now += 0.25
        # Both timestamps arrive 230 ms late; their *difference* is only 40 ms.
        cb(b"\x00\x10" * 3840, 1920, {"current_time": 5.12, "input_buffer_adc_time": 5.08}, 0)
        cb(bytes(7680), 1920, {"current_time": 5.16, "input_buffer_adc_time": 5.12}, 0)
        assert ready.wait(1)
        assert got == [bytes(1280)]
    finally:
        capture.stop()


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), OSError("failed")])
def test_invalid_native_clock_fails_start_and_releases_stream(fake_pyaudio, monkeypatch, value):
    from src.core.exceptions import EngineRuntimeError

    def clock(_self):
        if isinstance(value, Exception):
            raise value
        return value

    closed = []
    monkeypatch.setattr(_FakeStream, "get_time", clock)
    monkeypatch.setattr(_FakeStream, "close", lambda self: closed.append(self))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    capture.mic_control = MicControl("hold")
    with pytest.raises(EngineRuntimeError, match="采集时间"):
        capture.start()
    assert not capture.is_running() and capture._thread is None
    assert len(closed) == 1 and capture._pyaudio is None and capture._stream is None


def test_hold_reopen_starts_a_new_clock_and_ignores_retired_callback(monkeypatch, fake_pyaudio):
    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    capture.mic_control = MicControl("hold")
    capture.mic_control.hold(True)
    capture.start()
    old = fake_pyaudio[-1]["stream_callback"]
    failed = threading.Event()
    capture.on_error = lambda exc: failed.set()
    old(bytes(7680), 1920, {}, 0)
    assert failed.wait(2)
    capture.stop()
    ready = threading.Event()
    capture.on_held_pcm = lambda pcm, stamp: ready.set() if pcm else None
    now += 1
    control = capture.mic_control = MicControl("hold")
    capture.start()
    try:
        control.hold(True)
        now += 0.1
        old(bytes(7680), 1920, {}, 0)
        cb = fake_pyaudio[-1]["stream_callback"]
        cb(bytes(7680), 1920, {"current_time": 5.1, "input_buffer_adc_time": 5.06}, 0)
        assert ready.wait(2) and not capture._hold_clock.failed
    finally:
        capture.stop()


@pytest.mark.parametrize("second", [5.0, 4.8, float("nan"), 6.10])
def test_hold_refresh_reads_clock_on_worker_and_stops_on_bad_refresh(
    fake_pyaudio, monkeypatch, second
):
    now = 10.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    calls = []

    def read_time(_stream):
        calls.append(threading.current_thread())
        return 5.0 if len(calls) == 1 else second

    monkeypatch.setattr(_FakeStream, "get_time", read_time)
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    ready = threading.Event()
    events = []
    capture.on_error = lambda exc: (events.append("error"), ready.set())
    capture.on_held_pcm = lambda pcm, stamp: (events.append("audio"), ready.set())
    capture.start()
    try:
        control.hold(True)
        now += 1.1
        cb = fake_pyaudio[-1]["stream_callback"]
        cb(bytes(7680), 1920, {"current_time": 6.10, "input_buffer_adc_time": 6.06}, 0)
        assert ready.wait(2)
        assert calls == [threading.current_thread(), capture._thread]
        assert events == (["audio"] if second == 6.10 else ["error"])
    finally:
        capture.stop()


def test_expired_clock_rejects_a_frame_even_if_timestamp_looks_recent(monkeypatch, fake_pyaudio):
    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    capture = AudioCapture(Direction.OUTBOUND, 3)
    control = capture.mic_control = MicControl("hold")
    capture._hold_clock.synchronize(lambda: 5.0)
    control.hold(True)
    now += 2.1
    capture._callback(
        bytes([11]) * 1280, 640, {"current_time": 7.1, "input_buffer_adc_time": 7.06}, 0
    )
    assert capture._raw.get_nowait() == (0, bytes(1280))
    assert capture._hold_clock.failed


@pytest.mark.parametrize("rate", [16000, 44100, 48000])
@pytest.mark.parametrize("ms", [20, 40, 80])
def test_retimestamped_backlog_must_advance_by_samples_not_wall_time(
    monkeypatch, fake_pyaudio, rate, ms
):
    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    cap = AudioCapture(Direction.OUTBOUND, 1)
    control = cap.mic_control = MicControl("hold")
    cap._hold_clock.synchronize(lambda: 5.0)
    frames = rate * ms // 1000
    block = b"\x00\x20" * frames

    def feed(current):
        info = {"input_buffer_adc_time": current - ms / 1000, "current_time": current}
        cap._callback(block, frames, info, 0, device_rate=rate)
        return cap._raw.get_nowait()

    assert feed(5.0)[0] == 0
    # Stream stalls. At resumption it labels old PCM as newly captured and
    # reports no input overflow. Even the second block predates this press.
    now += ms * 1.5 / 1000
    control.hold(True)
    for i in range(3):
        now = 100.24 + i * ms / 1000
        stamp, data = feed(5.24 + i * ms / 1000)
        if i < 2:
            assert stamp == 0 and not any(data)
        else:
            assert stamp == 1 and data == block
    assert not cap._hold_clock.failed


@pytest.fixture
def native_pulse(monkeypatch, fake_pyaudio):
    api = sys.modules["pyaudio"].PyAudio
    info = {"hostApi": 2, "defaultSampleRate": 48000, "maxInputChannels": 2}
    monkeypatch.setattr(api, "get_device_info_by_index", lambda self, i: info)
    monkeypatch.setattr(api, "get_default_input_device_info", lambda self: info, raising=False)
    monkeypatch.setattr(
        api, "get_host_api_info_by_index", lambda self, i: {"type": 16}, raising=False
    )
    return fake_pyaudio


@pytest.mark.parametrize("index", [None, 3])
def test_native_pulse_waits_for_data_before_querying_clock(monkeypatch, native_pulse, index):
    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", types.SimpleNamespace(monotonic=lambda: now))
    calls = []

    def get_time(_self):
        calls.append(threading.current_thread())
        return 5.0

    monkeypatch.setattr(_FakeStream, "get_time", get_time)
    cap = AudioCapture(Direction.OUTBOUND, index)
    control = cap.mic_control = MicControl("hold")
    delivered = []
    ready = threading.Event()
    cap.on_held_pcm = lambda pcm, seq: (delivered.append(seq), ready.set())
    cap.start()
    try:
        assert not calls
        cb = native_pulse[-1]["stream_callback"]

        def feed(current, adc):
            ready.clear()
            cb(b"\x00\x20" * 3840, 1920, {"current_time": current, "input_buffer_adc_time": adc}, 0)
            assert ready.wait(1)

        feed(5.0, 4.999)
        assert calls == [cap._thread] and delivered == [0]
        control.hold(True)
        now += 0.12
        # The native Pulse host reports a time close to the END of a buffer.
        feed(5.12, 5.025)
        feed(5.12, 5.065)
        assert delivered == [0, 0, 1]
    finally:
        cap.stop()


def test_native_pulse_failed_initial_sync_never_delivers_audio(monkeypatch, native_pulse):
    from src.core.mic_control import CaptureTimingError

    monkeypatch.setattr(_FakeStream, "get_time", lambda _: 0.0)
    cap = AudioCapture(Direction.OUTBOUND, 3)
    control = cap.mic_control = MicControl("hold")
    control.hold(True)
    events = []
    failed = threading.Event()
    cap.on_held_pcm = lambda pcm, seq: events.append(pcm)
    cap.on_error = lambda exc: (events.append(exc), failed.set())
    cap.start()
    try:
        cb = native_pulse[-1]["stream_callback"]
        cb(bytes(7680), 1920, {"current_time": 5.0, "input_buffer_adc_time": 4.999}, 0)
        assert failed.wait(1)
        assert len(events) == 1 and isinstance(events[0], CaptureTimingError)
        assert not cap.is_running()
    finally:
        cap.stop()


@pytest.mark.parametrize("mode", ["direct", "continuous"])
def test_non_hold_pulse_never_queries_stream_clock(monkeypatch, native_pulse, mode):
    def unexpected_clock(_stream):
        pytest.fail("continuous capture must not wait for clock calibration")

    monkeypatch.setattr(_FakeStream, "get_time", unexpected_clock)
    cap = AudioCapture(Direction.OUTBOUND, 3)
    cap.mic_control = MicControl(mode)
    delivered = threading.Event()
    cap.on_pcm = lambda pcm: delivered.set() if pcm else None
    cap.start()
    try:
        native_pulse[-1]["stream_callback"](bytes(7680), 1920, {}, 0)
        assert delivered.wait(1)
    finally:
        cap.stop()


@pytest.mark.parametrize("index", [None, 2])
@pytest.mark.parametrize(
    "name", ["sink.monitor", "Stereo Mix", "CABLE Output", "[Loopback] Speakers"]
)
def test_hold_rejects_loopback_resolved_by_driver_before_open(
    fake_pyaudio, monkeypatch, index, name
):
    from src.core.exceptions import EngineRuntimeError

    api = sys.modules["pyaudio"].PyAudio
    info = {"name": name, "maxInputChannels": 2, "defaultSampleRate": 48000}
    monkeypatch.setattr(api, "get_device_info_by_index", lambda self, i: info)
    monkeypatch.setattr(api, "get_default_input_device_info", lambda self: info, raising=False)
    cap = AudioCapture(Direction.OUTBOUND, index)
    cap.mic_control = MicControl("hold")
    try:
        with pytest.raises(EngineRuntimeError, match="真实麦克风"):
            cap.start()
        assert not fake_pyaudio and not cap.is_running() and cap._pyaudio is None
    finally:
        cap.stop()


@pytest.mark.parametrize("action", ["release", "reject", "retire"])
def test_hold_rechecks_authorization_after_route_probe(fake_pyaudio, monkeypatch, action):
    from unittest.mock import Mock

    from src.audio.hold_input import HoldRouteError

    cap = AudioCapture(Direction.OUTBOUND, 3)
    control = cap.mic_control = MicControl("hold")
    route = Mock()
    monkeypatch.setattr(audio_capture.HoldInputRoute, "prepare", lambda *args: route)
    checked = threading.Event()
    delivered, errors = [], []

    def emitted(pcm, seq):
        delivered.append((pcm, seq))
        checked.set()

    def failed(exc):
        errors.append(exc)
        checked.set()

    cap.on_held_pcm = emitted
    cap.on_error = failed

    def verify(seq):
        assert seq == 1 and threading.current_thread() is cap._thread
        if action == "release":
            control.hold(False)
        elif action == "retire":
            cap._running = False
            checked.set()
        if action != "release":
            raise HoldRouteError("changed")

    route.verify.side_effect = verify
    cap.start()
    try:
        control.hold(True)
        cap._raw.put((control.stamp(), b"\x00\x10" * 3840))
        assert checked.wait(1)
    finally:
        cap.stop()
    route.close.assert_called_once_with()
    assert delivered == ([(b"", 0)] if action == "release" else [])
    assert [str(e) for e in errors] == (["changed"] if action == "reject" else [])
