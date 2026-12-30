"""End-of-caption timing decomposition; no models, network or audio devices."""

import time
from unittest.mock import Mock

import pytest

from scripts.replay_jobs import ReplayMetrics, TracedEngine, _LastChunk
from src.core.latency import CaptionTrace
from src.engines.base import EngineCallbacks
from src.engines.pipeline.engine import _Job
from src.models.config import AppConfigModel
from src.models.enums import Direction

GAME = Direction.INBOUND
MIC = Direction.OUTBOUND


def _trace() -> CaptionTrace:
    return CaptionTrace(10, 11, committed=15, submitted=16, dequeued=17, first_mt_started=18)


@pytest.mark.parametrize(
    "queued,recognized,expected",
    [
        (10.1, 10.8, (0, 0, 4000)),
        (10.7, 11.0016, (0, 2, 3998)),
        (12.0006, 12.0012, (1001, 0, 2999)),
        (11, 15, (0, 4000, 0)),
    ],
)
def test_boundary_is_clipped_to_source_and_sums_after_rounding(queued, recognized, expected):
    metrics = ReplayMetrics()
    trace = _trace()
    metrics.buffered(GAME, 0, _LastChunk(trace, queued, recognized, 2))
    metrics.record_caption(GAME, 0, trace, 19)
    (row,) = metrics.boundaries(GAME)
    assert row == {
        "chunks": 2,
        "translation_ms": 9000,
        "boundary_ms": 4000,
        "to_last_enqueue_ms": expected[0],
        "last_job_ms": expected[1],
        "to_commit_ms": expected[2],
    }
    assert sum(expected) == metrics.captions(GAME)[0].breakdown.prefix_or_boundary_ms


@pytest.mark.parametrize("queued,recognized", [(12, 11), (9, 11), (12, 16), (float("nan"), 13)])
def test_invalid_job_clock_is_not_a_zero_wait(queued, recognized):
    metrics = ReplayMetrics()
    trace = _trace()
    metrics.buffered(GAME, 0, _LastChunk(trace, queued, recognized, 1))
    metrics.record_caption(GAME, 0, trace, 19)
    assert len(metrics.captions(GAME)) == 1
    assert not metrics.boundaries(GAME)


def test_last_chunk_is_bound_by_identity_direction_and_session():
    metrics = ReplayMetrics()
    trace = _trace()
    metrics.buffered(GAME, 0, _LastChunk(trace, 11, 12, 1))
    metrics.buffered(GAME, 0, _LastChunk(trace, 13, 14, 2))
    metrics.record_caption(MIC, 0, trace, 19)
    metrics.record_caption(GAME, 0, _trace(), 19)
    assert not metrics.boundaries(GAME) and not metrics.boundaries(MIC)
    metrics.record_caption(GAME, 0, trace, 19)
    assert metrics.boundaries(GAME)[0]["chunks"] == 2
    metrics.buffered(GAME, 0, _LastChunk(trace, 12, 14, 3))
    metrics.reset(GAME)
    metrics.buffered(GAME, 0, _LastChunk(trace, 12, 14, 4))
    metrics.record_caption(GAME, 0, trace, 19)
    metrics.record_caption(GAME, 1, trace, 19)
    assert not metrics.boundaries(GAME)


def test_preview_cannot_count_as_boundary_and_retention_tracks_caption_window():
    metrics = ReplayMetrics()
    trace = _trace()
    metrics.buffered(GAME, 0, _LastChunk(trace, 12, 13, 1))
    metrics.record_caption(GAME, 0, trace, 19)
    for _ in range(200):
        preview = CaptionTrace(10, 11, 13, committed=15, first_mt_started=12)
        metrics.buffered(GAME, 0, _LastChunk(preview, 12, 13, 1))
        metrics.record_caption(GAME, 0, preview, 19)
    assert len(metrics.captions(GAME)) == 200
    assert not metrics.boundaries(GAME)


def test_real_commit_uses_latest_asr_job_of_merged_sentence(tmp_path):
    metrics = ReplayMetrics()
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "定稿"
    callbacks = EngineCallbacks(*(Mock() for _ in range(8)), write_metrics=metrics)
    engine = TracedEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=callbacks,
        asr=Mock(configured=True, recognize=Mock(return_value="Keep moving.")),
        mt=mt,
    )
    try:
        for text in ("Keep", "moving."):
            job = _Job(
                GAME, b"\0\0" * 320, "en", "zh", False, caption=CaptionTrace(time.monotonic())
            )
            job.queued_at = time.monotonic()
            engine._buffer_recognized_text(job, text)
        engine._flush_stable_text(force=True)
        (sample,) = metrics.captions(GAME)
        (row,) = metrics.boundaries(GAME)
        assert row["chunks"] == 2
        assert row["boundary_ms"] == sample.breakdown.prefix_or_boundary_ms
        assert row["translation_ms"] == sample.translation_ms
        assert "Keep" not in str(row) and "定稿" not in str(row)
    finally:
        engine.close()
