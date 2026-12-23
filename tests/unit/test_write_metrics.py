"""No device, network, wall-clock sleeps or actual speech needed."""

from unittest.mock import MagicMock, patch

import pytest

from src.core.audio_player import AudioPlayer
from src.core.latency import AudioTrace, WriteMetrics
from src.core.pipeline import TranslationPipeline
from src.engines.pipeline.utterance import UtteranceBuffer
from src.models.config import AppConfigModel
from src.models.enums import Direction

OUT = Direction.OUTBOUND
IN = Direction.INBOUND


def test_distinct_bounded_samples_and_session_reset():
    metrics = WriteMetrics()
    with patch("src.core.latency.time") as clock:
        for i in range(1, 202):
            clock.monotonic.return_value = 1 + i / 1000
            trace = AudioTrace(OUT, 0, i, 1, 1, 1)
            metrics.record(trace, 50)
            metrics.record(trace, 80)
        assert len(metrics.snapshot(OUT)) == 200
        assert "P50/P95 101/191 ms" in metrics.summary()
        assert metrics.snapshot(OUT)[-1].backlog_ms == 50
        metrics.record(AudioTrace(IN, 0, 1, 1, 1, 1), 0)
        metrics.reset(OUT)
        metrics.record(trace, 50)
        metrics.record(AudioTrace(OUT, 1, 1, 5, 4, 3), 0)
        assert not metrics.snapshot(OUT)
        assert len(metrics.snapshot(IN)) == 1


def test_gap_flush_measures_from_real_pcm_not_keepalive():
    buf = UtteranceBuffer(min_ms=50, end_silence_ms=200)
    pcm = bytes(3200)
    with patch("src.engines.pipeline.utterance.time") as clock:
        clock.monotonic.return_value = 10
        buf.push(pcm)
        clock.monotonic.return_value = 11
        buf.mark_capture_active()
        assert buf.poll_timed() is None
        clock.monotonic.return_value = 12
        assert buf.poll_timed() == (pcm, 10, False)


def test_only_first_successful_write_counts(monkeypatch):
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer()
    player._running = True
    stream = MagicMock(latency=0.0)
    monkeypatch.setattr(player, "_ensure_stream_locked", lambda: stream)
    callback = MagicMock()
    player.play(bytes(6400), on_first_write=callback)
    generation, data, written = player._queue.get_nowait()
    assert player._play_immediate(data, generation, written)
    assert stream.write.call_count > 1
    callback.assert_called_once_with()
    callback.reset_mock()
    player.discard_pending()
    assert not player._play_immediate(bytes(3200), generation, callback)
    player.play(bytes(3200), on_first_write=callback)
    current, data, written = player._queue.get_nowait()
    stream.write.side_effect = OSError("write failed")
    with pytest.raises(OSError):
        player._play_immediate(data, current, written)
    callback.assert_not_called()


def test_old_callback_cannot_pollute_restarted_channel(tmp_path):
    pipeline = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path)))
    pipeline._play_outbound_voice = True
    pipeline._player = MagicMock(queued_seconds=0.125)
    trace = AudioTrace(OUT, 0, 1, 0, 0, 0)
    pipeline._on_engine_audio(OUT, b"aa", trace)
    callback = pipeline._player.play.call_args.kwargs["on_first_write"]
    assert not pipeline.write_metrics.snapshot(OUT)
    pipeline.write_metrics.reset(OUT)
    callback()
    pipeline._on_engine_audio(OUT, b"bb", trace)
    assert not pipeline.write_metrics.snapshot(OUT)
    assert pipeline._player.play.call_count == 1


def test_caption_samples_skip_stale_or_invalid_events_and_bound_history():
    from src.core.latency import CaptionSample, CaptionTrace

    metrics = WriteMetrics()
    metrics.reset(IN)
    metrics.record_caption(IN, 0, CaptionTrace(1, 2), 3)
    metrics.record_caption(IN, 1, CaptionTrace(1), 3)
    metrics.record_caption(IN, 1, CaptionTrace(1, 2, 1.5), 3)
    assert not metrics.captions(IN)
    for i in range(205):
        metrics.record_caption(IN, 1, CaptionTrace(1, 2), 3 + i)
    assert len(metrics.captions(IN)) == 200
    assert metrics.captions(IN)[0] == CaptionSample(1000, 7000, 7000)
    assert not metrics.captions(OUT)


def test_inference_profile_separates_wait_and_execution_without_retaining_content():
    import threading

    from src.core.latency import InferenceMetrics, InferenceStage

    metrics = InferenceMetrics()
    lock = threading.Lock()
    with (
        patch(
            "src.core.latency.time.perf_counter_ns",
            side_effect=[0, 1_000_000, 2_000_000, 6_000_000],
        ),
        pytest.raises(ValueError, match="private"),
        metrics.acquire(IN, InferenceStage.FINAL_MT_WAIT, lock),
        metrics.measure(IN, InferenceStage.FINAL_MT),
    ):
        raise ValueError("private")
    assert not lock.locked()
    snapshot = metrics.profile(IN)
    assert "private" not in str(snapshot)
    assert snapshot["stages"]["final_mt_wait"] == {"calls": 1, "total_ms": 1.0}
    assert snapshot["stages"]["final_mt"] == {"calls": 1, "total_ms": 4.0}
    assert metrics.profile(OUT)["stages"]["final_mt"]["calls"] == 0
    assert not metrics._mt[IN]
    metrics.reused_preview(IN)
    assert snapshot["reused_previews"] == 0 and metrics.profile(IN)["reused_previews"] == 1
