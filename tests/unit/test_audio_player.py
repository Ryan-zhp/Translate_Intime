"""Audio player state and queue concurrency regressions."""

from unittest.mock import MagicMock

import pytest

from src.core.audio_player import _MAX_QUEUED_SECONDS, _TTS_BYTES_PER_SEC, AudioPlayer


def _player_without_device_query(monkeypatch) -> AudioPlayer:  # noqa: ANN001
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer()
    player._running = True  # started, but without a playback thread
    return player


def test_idle_open_stream_is_not_reported_as_playing(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    player._stream = MagicMock(active=True)

    assert player.is_playing is False


def test_active_segment_is_reported_as_playing(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    player._active_segment = True

    assert player.is_playing is True


def test_clear_queue_uses_non_blocking_drain(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    player.play(b"first")
    player.play(b"second")
    closed = MagicMock()
    monkeypatch.setattr(player, "_close_stream", closed)

    player.clear_queue()

    assert player.queue_size == 0
    assert player.queued_seconds == 0
    closed.assert_called_once_with()


def test_queue_keeps_many_sentences_and_reports_duration(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    one_second = b"\x00\x00" * (_TTS_BYTES_PER_SEC // 2)
    for _ in range(8):
        player.play(one_second)

    assert player.queue_size == 8
    assert player.queued_seconds == 8.0


def test_queue_drops_oldest_only_past_duration_cap(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    ten_seconds = b"\x00\x00" * (_TTS_BYTES_PER_SEC // 2) * 10
    count = int(_MAX_QUEUED_SECONDS // 10) + 1
    for index in range(count):
        player.play(ten_seconds[:-1] + bytes([index]))

    queued = [player._queue.get_nowait()[1][-1] for _ in range(player.queue_size)]

    assert queued == list(range(1, count))


def test_clear_queue_interrupts_segment_between_write_chunks(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    writes: list[int] = []

    class _Stream:
        active = True

        def write(self, frames) -> None:  # noqa: ANN001
            writes.append(len(frames))
            if len(writes) == 2:
                # clear_queue() from another thread: bumps the generation.
                player._generation += 1

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(player, "_ensure_stream_locked", lambda: _Stream())
    player._device_ch = 1
    finished = MagicMock()
    player.on_segment_finished = finished
    one_second = b"\x00\x10" * 16000

    player.play(one_second)
    generation, data, _ = player._queue.get_nowait()
    completed = player._play_immediate(data, generation)

    assert completed is False
    assert len(writes) == 2
    finished.assert_not_called()


def test_stale_queued_segment_is_skipped_by_playback_loop(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    played = MagicMock(return_value=True)
    monkeypatch.setattr(player, "_play_immediate", played)
    monkeypatch.setattr(player, "_close_stream", lambda: None)
    player.play(b"\x00\x00")
    player._generation += 1
    player.play(b"\x01\x01")
    played.side_effect = lambda *_: setattr(player, "_running", False)
    player._playback_loop()

    played.assert_called_once()
    assert played.call_args.args[0] == b"\x01\x01"


def test_audio_queued_after_stop_is_dropped(monkeypatch) -> None:  # noqa: ANN001
    player = _player_without_device_query(monkeypatch)
    monkeypatch.setattr(player, "_close_stream", lambda: None)
    player.stop()

    player.play(b"\x00\x00" * 160)

    assert player.queue_size == 0
    assert player.is_playing is False


def test_idle_player_keeps_echo_reference_continuous(monkeypatch) -> None:  # noqa: ANN001
    import time

    import numpy as np

    from src.core.echo_canceller import PlaybackReference

    player = _player_without_device_query(monkeypatch)
    player._device_sr = 16000
    player._device_ch = 2
    reference = PlaybackReference(sample_rate=16000)
    clock = {"now": 100.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    writes: list[tuple[int, ...]] = []

    class _Stream:
        active = True
        latency = 0.05

        def write(self, frames) -> bool:  # noqa: ANN001
            writes.append(frames.shape)
            clock["now"] += len(frames) / 16000
            return False

    player._stream = _Stream()
    player.on_reference = reference.push
    player.on_reference(np.ones(960, dtype=np.float32) * 0.1, 100.05, False)
    anchors = reference.anchors

    for _ in range(20):
        player._write_silence()
    player.on_reference(np.ones(960, dtype=np.float32) * 0.1, clock["now"] + 0.05, False)

    assert writes[0] == (960, 2)
    assert reference.anchors == anchors

    # Without the idle writes the next segment lands after a gap and re-anchors.
    clock["now"] += 1.2
    player.on_reference(np.ones(960, dtype=np.float32) * 0.1, clock["now"] + 0.05, False)
    assert reference.anchors == anchors + 1


@pytest.mark.parametrize("device", [7, "selected-sink", None])
def test_lost_stream_only_reopens_for_system_default(monkeypatch, device):
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    sd = MagicMock()
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)
    player = AudioPlayer(device)
    opened = player._ensure_stream_locked()
    opened.active = False
    if device is None:
        player._ensure_stream_locked()
        assert sd.OutputStream.call_count == 2
    else:
        with pytest.raises(OSError, match="断开"):
            player._ensure_stream_locked()
        sd.OutputStream.assert_called_once()
    player.stop()


def test_explicit_device_is_not_replaced_with_same_name_on_another_api(monkeypatch):
    sd = MagicMock()
    devices = [
        {"name": "USB", "hostapi": 0, "max_output_channels": 6},
        {"name": "USB", "hostapi": 1, "max_output_channels": 2},
    ]
    sd.query_devices.side_effect = lambda i=None: devices if i is None else devices[i]
    sd.query_hostapis.side_effect = lambda i: {"name": ["MME", "Windows WASAPI"][i]}
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)
    player = AudioPlayer(0)
    player.pin_output()
    assert sd.OutputStream.call_args.kwargs["device"] == 0
    player.stop()


def test_separate_players_do_not_redirect_pcm_when_one_disconnects(monkeypatch):
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    streams = {index: MagicMock(active=True, latency=0.0) for index in (4, 8, 9)}
    sd = MagicMock()
    sd.OutputStream.side_effect = lambda **kwargs: streams[kwargs["device"]]
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)
    local, remote, reconnected = (AudioPlayer(i) for i in streams)
    for player in (local, remote):
        player.pin_output()
        player._running = True
    try:
        assert local._play_immediate(b"\x00\x20" * 32)
        assert remote._play_immediate(b"\x00\x40" * 32)
        remote.play(b"queued")
        streams[8].active = False
        with pytest.raises(OSError, match="断开"):
            remote._play_immediate(b"\x00\x40" * 32)
        assert local._play_immediate(b"\x00\x20" * 32)
        remote.stop()
        assert remote.queue_size == 0
        reconnected.pin_output()
        reconnected._running = True
        streams[9].write.assert_not_called()
        assert reconnected._play_immediate(b"\x00\x60" * 32)
        assert [c.kwargs["device"] for c in sd.OutputStream.call_args_list] == [4, 8, 9]
        for index, expected, count in ((4, 0.25, 2), (8, 0.5, 1), (9, 0.75, 1)):
            calls = streams[index].write.call_args_list
            assert len(calls) == count and all((c.args[0] == expected).all() for c in calls)
    finally:
        for player in (local, remote, reconnected):
            player.stop()


def test_named_stream_start_uses_selected_sink_and_restores_env_on_error(monkeypatch):
    import os

    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    monkeypatch.setenv("PIPEWIRE_NODE", "original")
    monkeypatch.delenv("PULSE_SINK", raising=False)
    sd = MagicMock()
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)

    def fail_start():
        assert os.getenv("PULSE_SINK") == os.getenv("PIPEWIRE_NODE") == "selected"
        raise OSError("startup")

    sd.OutputStream.return_value.start.side_effect = fail_start
    player = AudioPlayer("selected")
    with pytest.raises(OSError, match="startup"):
        player._ensure_stream_locked()
    assert os.getenv("PULSE_SINK") is None and os.getenv("PIPEWIRE_NODE") == "original"
    player.stop()
    sd.OutputStream.return_value.close.assert_called_once()


@pytest.mark.parametrize("pin", [True, False])
@pytest.mark.parametrize("name,channels", [("Other", 2), ("Headphones", 0)])
def test_output_is_rechecked_at_open_not_only_at_selection(monkeypatch, pin, name, channels):
    sd = MagicMock()
    sd.query_devices.return_value = {"name": "Headphones", "max_output_channels": 2}
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)
    player = AudioPlayer(0)
    player.expected_device_name = "Headphones"
    sd.query_devices.return_value = {"name": name, "max_output_channels": channels}
    with pytest.raises(OSError, match="输出设备已变化"):
        if pin:
            player.pin_output()
        else:
            player._ensure_stream_locked()
    sd.OutputStream.assert_not_called()
    player.stop()


def test_matching_output_zero_opens_selected_index(monkeypatch):
    sd = MagicMock()
    sd.query_devices.return_value = {"name": "Headphones", "max_output_channels": 2}
    monkeypatch.setattr("src.core.audio_player._sounddevice", lambda: sd)
    player = AudioPlayer(0)
    player.expected_device_name = "Headphones"
    try:
        player.pin_output()
        assert sd.OutputStream.call_args.kwargs["device"] == 0
        sd.OutputStream.return_value.start.assert_called_once()
    finally:
        player.stop()


def test_last_driver_write_cancelled_mid_write_cannot_report_completion(monkeypatch):
    player = _player_without_device_query(monkeypatch)
    stream = MagicMock()
    stream.write.side_effect = lambda _: player.discard_pending()
    monkeypatch.setattr(player, "_ensure_stream_locked", lambda: stream)
    player.on_reference = MagicMock()
    first = MagicMock()
    player.play(b"\x01\x00" * 160, on_first_write=first)
    generation, data, callback = player._queue.get_nowait()
    assert not player._play_immediate(data, generation, callback)
    first.assert_not_called()
    player.on_reference.assert_not_called()


@pytest.mark.parametrize("silence", [False, True])
def test_reference_replaced_during_write_does_not_receive_old_block(monkeypatch, silence):
    player = _player_without_device_query(monkeypatch)
    stream = player._stream = MagicMock(active=True)
    old = player.on_reference = MagicMock()
    new = MagicMock()
    stream.write.side_effect = lambda _: setattr(player, "on_reference", new)
    monkeypatch.setattr(player, "_ensure_stream_locked", lambda: stream)
    if silence:
        player._write_silence()
    else:
        assert player._play_immediate(b"\x01\x00" * 160)
    new.assert_not_called()
    old.assert_not_called()


def test_failed_thread_start_does_not_prevent_pinned_stream_cleanup(monkeypatch):
    player = _player_without_device_query(monkeypatch)
    player._running = False
    player._pinned = True
    stream = player._stream = MagicMock()
    monkeypatch.setattr("threading.Thread.start", MagicMock(side_effect=RuntimeError("worker")))
    with pytest.raises(RuntimeError, match="worker"):
        player.start()
    player.stop()
    stream.close.assert_called_once()
    assert player.released


def test_failed_stream_close_is_not_evidence_of_release(monkeypatch):
    player = _player_without_device_query(monkeypatch)
    player._pinned = True
    stream = player._stream = MagicMock()
    stream.close.side_effect = OSError("unconfirmed close")
    player.stop()
    assert not player.released
