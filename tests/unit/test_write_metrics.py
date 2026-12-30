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


def test_queue_durations_are_bounded_and_separate_from_cut_delay():
    from src.core.latency import InferenceMetrics

    metrics = InferenceMetrics()
    metrics.record_queue(IN, 1.0, 1.2, 1.23)
    metrics.record_queue(IN, None, 2, 2.005)
    metrics.record_queue(IN, 3, 4, 3.9)
    snapshot = metrics.durations_ms(IN)
    assert snapshot["last_pcm_to_queue"] == [200]
    assert snapshot["asr_queue_wait"] == [30, 5]
    assert not metrics.durations_ms(OUT)["asr_queue_wait"]
    for _ in range(1024):
        metrics.record_queue(IN, None, 3, 3.001)
    assert metrics.durations_ms(IN)["asr_queue_wait"] == [1] * 1024
    assert snapshot["asr_queue_wait"] == [30, 5]
    assert metrics.profile(IN)["stages"]["asr_queue_wait"]["calls"] == 1026


def test_caption_preview_presence_survives_rounding_and_reset():
    from src.core.latency import CaptionTrace

    metrics = WriteMetrics()
    metrics.record_caption(IN, 0, CaptionTrace(1, 2, 2.9999), 3)
    metrics.record_caption(IN, 0, CaptionTrace(1, 2), 3)
    preview, final = metrics.captions(IN)
    assert preview.translation_ms == final.translation_ms == 2000
    assert preview.had_translation_preview and not final.had_translation_preview
    metrics.reset(IN)
    metrics.record_caption(IN, 0, CaptionTrace(1, 2, 2.5), 3)
    assert not metrics.captions(IN)


def test_caption_stages_use_one_clock_and_difference_rounded_offsets():
    from src.core.latency import CaptionTrace, FirstTranslation

    metrics = WriteMetrics()
    trace = CaptionTrace(
        10,
        10.0006,
        committed=10.0012,
        submitted=10.0018,
        dequeued=10.0034,
        first_mt_started=10.0046,
    )
    metrics.record_caption(IN, 0, trace, 10.0052)
    (sample,) = metrics.captions(IN)
    assert sample.breakdown == FirstTranslation(0, 1, 1, 2, 0)
    assert sample.source_ms == 1 and sample.translation_ms == 5
    trace.dequeued = 10.001
    metrics.record_caption(IN, 0, trace, 10.0052)
    assert metrics.captions(IN)[-1].breakdown is None
    metrics.record_caption(IN, 0, trace, float("inf"))
    assert len(metrics.captions(IN)) == 2


def test_caption_preview_timing_ignores_later_commit_and_missing_mt():
    from src.core.latency import CaptionTrace, FirstTranslation

    metrics = WriteMetrics()
    trace = CaptionTrace(
        10, 11, 12, committed=13, submitted=14, dequeued=15, first_mt_started=11.75
    )
    metrics.record_caption(IN, 0, trace, 16)
    trace.first_mt_started = None
    metrics.record_caption(IN, 0, trace, 16)
    early, missing = metrics.captions(IN)
    assert early.breakdown == FirstTranslation(750, 0, 0, 0, 250)
    assert missing.breakdown is None


def test_caption_pipeline_breakdown_preserves_observed_stages_and_missing_values():
    from src.core.latency import CaptionPipelineBreakdown, CaptionTrace

    trace = CaptionTrace(
        1.0,
        source=1.8,
        committed=2.0,
        submitted=2.1,
        dequeued=2.4,
        first_mt_started=2.5,
        last_pcm=1.1,
        asr_queued=1.2,
        asr_dequeued=1.3,
        asr_started=1.4,
        asr_finished=1.6,
    )
    assert trace.pipeline_breakdown(2.8) == CaptionPipelineBreakdown(
        100, 100, 200, 200, 200, 300, 100, 300
    )
    assert trace.pipeline_breakdown(2.8).complete

    trace.asr_finished = None
    partial = trace.pipeline_breakdown(2.8)
    assert partial is not None
    assert partial.asr_ms is None
    assert partial.recognition_to_source_ms is None
    assert not partial.complete


def test_caption_sample_attaches_pipeline_without_changing_legacy_equality():
    from src.core.latency import CaptionPipelineBreakdown, CaptionSample, CaptionTrace

    metrics = WriteMetrics()
    trace = CaptionTrace(
        1.0,
        source=1.8,
        last_pcm=1.1,
        asr_queued=1.2,
        asr_dequeued=1.3,
        asr_started=1.4,
        asr_finished=1.6,
    )
    metrics.record_caption(IN, 0, trace, 2.0)
    (sample,) = metrics.captions(IN)
    assert sample == CaptionSample(800, 1000, 1000)
    assert sample.pipeline == CaptionPipelineBreakdown(100, 100, 200, 200, None, None, None, None)
