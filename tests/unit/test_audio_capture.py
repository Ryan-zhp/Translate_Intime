"""Audio capture lifecycle tests without real hardware."""

from unittest.mock import MagicMock

import pytest

from src.core.audio_capture import AudioCapture
from src.models.enums import Direction


def test_stream_read_failure_stops_capture_and_notifies() -> None:
    capture = AudioCapture(Direction.INBOUND, "fake-loopback")
    capture._audio_stream = MagicMock()
    capture._audio_stream.read_chunk.side_effect = RuntimeError("device removed")
    capture._running = True
    on_error = MagicMock()
    capture.on_error = on_error

    capture._poll_stream_loop()

    assert capture.is_running() is False
    on_error.assert_called_once()
    assert "device removed" in str(on_error.call_args.args[0])


def test_stop_closes_stream_even_if_device_already_disconnected():
    capture = AudioCapture(Direction.INBOUND, 1)
    stream = capture._stream = MagicMock()
    stream.stop_stream.side_effect = OSError("removed")
    backend = capture._pyaudio = MagicMock()
    capture.stop()
    capture.stop()
    stream.close.assert_called_once()
    backend.terminate.assert_called_once()


@pytest.mark.parametrize("fail", [True, False])
def test_retired_read_does_not_deliver_or_report_to_replacement(fail):
    capture = AudioCapture(Direction.INBOUND, "test")
    capture.on_pcm = MagicMock()
    capture.on_error = MagicMock()
    capture._running = True
    old = capture._audio_stream = MagicMock()
    replacement = MagicMock()
    replacement.read_chunk.side_effect = RuntimeError("unexpected second read")

    def read():
        capture._audio_stream = replacement
        if fail:
            raise OSError("old device removed")
        import numpy as np

        return np.zeros(320)

    old.read_chunk.side_effect = read
    capture._poll_stream_loop()
    assert capture.is_running()
    replacement.read_chunk.assert_not_called()
    capture.on_pcm.assert_not_called()
    capture.on_error.assert_not_called()
    capture.stop()


@pytest.mark.parametrize("name,channels", [("Other Mic", 1), ("USB Mic", 0)])
def test_reused_input_index_is_rejected_by_actual_capture_backend(monkeypatch, name, channels):
    import sys

    from src.core.exceptions import EngineRuntimeError

    module = MagicMock()
    backend = module.PyAudio.return_value
    backend.get_device_info_by_index.return_value = {"name": name, "maxInputChannels": channels}
    monkeypatch.setitem(sys.modules, "pyaudio", module)
    capture = AudioCapture(Direction.OUTBOUND, 0)
    capture.expected_device_name = "USB Mic"
    with pytest.raises(EngineRuntimeError, match="输入设备已变化"):
        capture.start()
    backend.get_device_info_by_index.assert_called_once_with(0)
    backend.open.assert_not_called()
    backend.terminate.assert_called_once()
    assert not capture.is_running()


def test_named_capture_requests_realtime_blocks_and_keeps_explicit_device(monkeypatch):
    from src.audio.stream import AudioStream

    spawn = MagicMock()
    monkeypatch.setattr("src.audio.stream.subprocess.Popen", spawn)
    stream = AudioStream("selected.monitor", chunk_size=640)
    stream._open_pulse_input("selected.monitor")
    assert spawn.call_args.kwargs["bufsize"] == 0
    cmd = spawn.call_args.args[0]
    assert "--device=selected.monitor" in cmd
    assert "--latency-msec=40" in cmd
    proc = spawn.return_value
    proc.poll.return_value = None
    proc.stdout.read.return_value = b"\x00\x20" * 640
    assert stream.capture_pid == proc.pid
    assert (stream.read_chunk() == 0.25).all()
    stream.close()
    assert stream.capture_pid is None
    proc.stdout.close.assert_called_once()


@pytest.mark.parametrize("tail", [b"", b"\x00\x01", b"\x01"])
def test_parec_closed_pipe_is_not_silence_or_a_partial_chunk(tail):
    from src.audio.stream import AudioStream

    stream = AudioStream("selected.monitor", chunk_size=640)
    proc = stream._pulse_process = MagicMock()
    stream._active = True
    proc.stdout.read.side_effect = [tail, b""]
    with pytest.raises(OSError):
        stream.read_chunk()
    proc.stderr.read.assert_not_called()


def test_parec_interrupted_before_join_and_reaped_after_timeout():
    import subprocess

    from src.audio.stream import AudioStream

    capture = AudioCapture(Direction.INBOUND, "source.monitor")
    stream = capture._audio_stream = AudioStream("source.monitor")
    proc = stream._pulse_process = MagicMock()
    proc.poll.return_value = None
    proc.wait.side_effect = [subprocess.TimeoutExpired("parec", 1), 0]
    worker = capture._thread = MagicMock()
    worker.join.side_effect = lambda **kw: proc.terminate.assert_called()
    capture.stop()
    proc.kill.assert_called_once()
    assert proc.wait.call_count == 2
    assert stream.capture_pid is None


def test_held_blocking_read_cannot_authorize_even_an_empty_queue():
    from src.core.mic_control import MicControl

    capture = AudioCapture(Direction.OUTBOUND, "named mic")
    capture._running = True
    control = capture.mic_control = MicControl("hold")
    control.hold(True)
    stream = capture._audio_stream = MagicMock()
    stream.read_available = 0
    stream.read_chunk.side_effect = RuntimeError("unexpected read")
    capture.on_error = MagicMock()
    capture.on_held_pcm = MagicMock()
    capture._poll_stream_loop()
    stream.read_chunk.assert_not_called()
    capture.on_held_pcm.assert_not_called()
    assert not capture.is_running()
    assert "采集时间" in str(capture.on_error.call_args.args[0])


def test_parec_combines_short_reads_without_consuming_the_next_chunk():
    from src.audio.stream import AudioStream

    stream = AudioStream("source", chunk_size=2)
    proc = stream._pulse_process = MagicMock()
    stream._active = True
    proc.stdout.read.side_effect = [b"\x00", b"\x20\x00", b"\x20"]
    assert (stream.read_chunk() == 0.25).all()
    assert [entry.args[0] for entry in proc.stdout.read.call_args_list] == [4, 3, 1]


def test_pulse_pipe_preserves_frame_boundaries_with_partial_stereo_chunk():
    import os

    from src.audio.stream import AudioStream

    stream = AudioStream("source", channels=2, chunk_size=4)
    proc = stream._pulse_process = MagicMock()
    stream._active = True
    reader, writer = os.pipe()
    with (
        os.fdopen(reader, "rb", buffering=0) as proc.stdout,
        os.fdopen(writer, "wb", buffering=0) as out,
    ):
        out.write(bytes(33))
        assert stream.read_chunk().size == 4
        out.write(bytes(15))
        assert stream.read_chunk().size == 4
        assert stream.read_chunk().size == 4


@pytest.mark.parametrize("mode", ["direct", "continuous"])
def test_non_hold_blocking_input_still_delivers_the_first_block(mode):
    import numpy as np

    from src.core.mic_control import MicControl

    capture = AudioCapture(Direction.OUTBOUND, "named mic")
    capture._running = True
    capture.mic_control = MicControl(mode)
    stream = capture._audio_stream = MagicMock()
    stream.read_chunk.return_value = np.zeros(640)
    received = []

    def receive(pcm):
        received.append(pcm)
        capture._running = False

    capture.on_pcm = receive
    capture._poll_stream_loop()
    assert received == [bytes(1280)]
    stream.read_chunk.assert_called_once_with()


@pytest.mark.parametrize("device", ["named mic", "source.monitor", "wasapi_loopback:Speakers"])
def test_named_hold_input_refused_before_opening_untimed_backend(monkeypatch, device):
    from src.core.exceptions import EngineRuntimeError
    from src.core.mic_control import MicControl

    capture = AudioCapture(Direction.OUTBOUND, device)
    capture.mic_control = MicControl("hold")
    open_backend = MagicMock()
    monkeypatch.setattr(capture, "_start_stream_backend", open_backend)
    with pytest.raises(EngineRuntimeError, match="采集时间"):
        capture.start()
    open_backend.assert_not_called()
    assert not capture.is_running()


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_linux_input_never_waits_for_another_callback_to_drain(monkeypatch, platform):
    import sys

    monkeypatch.setattr(sys, "platform", platform)
    cap = AudioCapture(Direction.OUTBOUND, 1)
    stream = cap._stream = MagicMock()
    backend = cap._pyaudio = MagicMock()
    order = []
    stream.stop_stream.side_effect = lambda: order.append("stop")
    stream.close.side_effect = lambda: order.append("close")
    backend.terminate.side_effect = lambda: order.append("terminate")
    cap.stop()
    cap.stop()
    assert order == ([] if platform == "linux" else ["stop"]) + ["close", "terminate"]
