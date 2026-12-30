"""First ASR chunk opportunity probes with no real audio devices or models."""

import json
from argparse import Namespace
from dataclasses import replace
from unittest.mock import Mock

import pytest

from scripts import benchmark_realtime as replay
from scripts.first_chunk_probe import GAME, FirstChunkEngine
from src.core.latency import CaptionTrace
from src.engines.base import EngineCallbacks
from src.engines.pipeline.engine import _Job, _PreviewState
from src.models.config import AppConfigModel
from src.models.enums import Direction

MIC = Direction.OUTBOUND


@pytest.fixture
def engine(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="hymt",
    )
    callbacks = EngineCallbacks(*(Mock() for _ in range(8)), on_caption=Mock())
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "译文"
    instance = FirstChunkEngine(
        config=config, callbacks=callbacks, asr={d: Mock(configured=True) for d in Direction}, mt=mt
    )
    instance._active.add(GAME)
    try:
        yield instance
    finally:
        instance.close()


def merge(engine, *, translated=False, d=GAME):
    caption = CaptionTrace(1, 2, translation=3 if translated else None)
    job = _Job(d, b"private audio", "en", "zh", False, caption=caption, mid_speech=True)
    engine._buffer_recognized_text(job, "private speech")
    return engine._pending_text[d]


def test_only_preview_ticks_open_a_gap_and_busy_frames_break_it(engine):
    merge(engine, d=MIC)
    assert not engine.chunk_report()
    pending = merge(engine)
    assert engine.sample_chunk() is None
    assert engine.chunk_report()[0]["first_free_ms"] is None
    w = engine.sample_chunk(tick=True)
    assert w is not None
    start = pending.updated_at + 10
    w.observe("mt_busy", start, tick=False)
    w.observe("free", start + 0.1, tick=True)
    w.observe("free", start + 0.65, tick=False)
    w.observe("final_mt", start + 0.7, tick=False)
    w.observe("free", start + 0.9, tick=False)
    w.observe("free", start + 1.2, tick=True)
    assert w.longest_ms == 550
    assert w.ticks == {"free": 3}
    engine._mt.translate.assert_not_called()
    assert "private" not in json.dumps(engine.chunk_report())


def test_other_lane_finals_and_recognition_take_priority(engine):
    merge(engine)
    lane = engine._lane[MIC]
    lane.busy.set()
    try:
        assert not engine.sample_chunk(tick=True)
        with engine._mt_lock:
            assert not engine.sample_chunk(tick=True)
            lane.waiting_for_mt.set()
            assert not engine.sample_chunk(tick=True)
    finally:
        lane.waiting_for_mt.clear()
        lane.busy.clear()
    engine._mt.warming_up = True
    assert not engine.sample_chunk(tick=True)
    assert engine.chunk_report()[0]["ticks"] == {
        "asr_work": 1,
        "mt_busy": 1,
        "final_mt": 1,
        "warming_up": 1,
    }


@pytest.mark.parametrize(
    "reason", ["session", "generation", "next_chunk", "translated", "replaced", "new_draft"]
)
def test_closed_window_never_reopens(engine, reason):
    pending = merge(engine)
    w = engine.sample_chunk(tick=True)
    if reason == "session":
        engine._reset_session(GAME)
    elif reason == "generation":
        engine._preview_gen[GAME] += 1
    elif reason == "next_chunk":
        engine._chunk_seq[GAME] += 1
    elif reason == "translated":
        pending.caption.translation = 4
    elif reason == "replaced":
        engine._pending_text[GAME] = replace(pending)
    else:
        engine._preview_state[GAME] = _PreviewState(w.generation, w.seq, shown="new text")
    assert not engine.sample_chunk()
    engine._preview_state.clear()
    assert not engine.sample_chunk(tick=True)
    assert w.closed == reason
    assert w.ticks == {"free": 1}


def test_multichunk_commit_joins_by_caption_and_keeps_original_status(engine):
    pending = merge(engine)
    engine._chunk_seq[GAME] += 1
    engine.sample_chunk()
    other = merge(engine)
    assert pending.caption is other.caption
    other.caption.translation = 4
    engine._translate_stable_text = Mock()
    engine._commit(GAME, other)
    engine._translate_stable_text.assert_called_once_with(GAME, other)
    (row,) = engine.chunk_report()
    assert row["chunks"] == 2 and row["commit_ms"] >= 0
    assert not row["translated_at_merge"] and row["previewed"]
    assert row["closed"] == "next_chunk"
    assert not row["ticks"]


def test_probe_does_not_retain_speech_or_collect_on_already_translated(engine):
    merge(engine, translated=True)
    assert not engine.sample_chunk(tick=True)
    engine._pending_text.clear()
    assert engine._windows[0].pending() is None
    assert engine.chunk_report()[0]["closed"] == "translated_at_merge"


@pytest.mark.parametrize(
    "override",
    [
        {"trace_jobs": False},
        {"serial_mt": True},
        {"game_asr": None},
        {"one_key_revision": True},
        {"rescue_first_chunk": True},
        {"probe_first_chunk": False, "rescue_first_chunk": True, "serial_mt": True},
    ],
)
def test_invalid_probe_mode_fails_before_model_io(override):
    args = {
        "lang": "both",
        "game_asr": "zip-en",
        "mic_asr": None,
        "asr": "sensevoice",
        "probe_first_chunk": True,
        "trace_jobs": True,
    }
    with pytest.raises(ValueError, match="zip-en|互斥"):
        replay.run(Namespace(**(args | override)))


def test_before_merge_counts_only_matching_caption_first_attempts(engine):
    state = _PreviewState(0, 0, shown="draft")
    caption = CaptionTrace(1, 2)
    with engine._mt_lock:
        for trace in [CaptionTrace(1, 2), caption, caption]:
            engine._translate_preview(GAME, state, 0, trace, 0)
        job = _Job(GAME, b"audio", "en", "zh", False, caption=caption)
        engine._buffer_recognized_text(job, "speech")
        engine._translate_preview(GAME, state, 0, caption, 0)
    assert engine.chunk_report()[0]["before_merge"] == {"lock_busy": 2}


def test_rescue_uses_the_existing_text_once_without_changing_the_final(engine):
    pending = merge(engine)
    engine._rescue = True
    engine._lane[MIC].waiting_for_mt.set()
    engine._preview_once(GAME)
    engine._mt.translate.assert_not_called()
    engine._lane[MIC].waiting_for_mt.clear()
    engine._preview_once(GAME)
    engine._preview_once(GAME)
    engine._asr_for(GAME).recognize.assert_not_called()
    assert engine._mt.translate.call_count == 1
    assert engine._mt.translate.call_args.args[0] == pending.text
    assert pending.caption.translation is not None
    assert engine._pending_text[GAME] is pending and pending.caption.committed is None
    (row,) = engine.chunk_report()
    assert row["attempt"] == "published" and row["cost_ms"] >= 0
    assert row["overlap_ms"] is None and row["final_lane"] is None
    assert not engine._preview_state[GAME].shown
    engine._translate_stable_text = Mock()
    engine._commit(GAME, pending)
    engine._translate_stable_text.assert_called_once_with(GAME, pending)


@pytest.mark.parametrize("change", ["generation", "chunk", "session"])
def test_late_rescue_is_discarded_and_never_retried(engine, change):
    pending = merge(engine)
    engine._rescue = True

    def expire(*args, **kwargs):
        if change == "generation":
            engine._preview_gen[GAME] += 1
        elif change == "chunk":
            engine._chunk_seq[GAME] += 1
        else:
            engine._reset_session(GAME)
        return "late"

    engine._mt.translate.side_effect = expire
    engine._preview_once(GAME)
    engine._preview_once(GAME)
    assert engine.chunk_report()[0]["attempt"] == "stale_result"
    assert pending.caption.translation is None
    engine._callbacks.on_translated_text.assert_not_called()
    assert engine._mt.translate.call_count == 1


def test_failed_rescue_does_not_leave_work_or_retry(engine):
    merge(engine)
    engine._rescue = True
    engine._mt.translate.side_effect = RuntimeError("error")
    with pytest.raises(RuntimeError):
        engine._preview_once(GAME)
    assert engine._running is None and not engine._mt_lock.locked()
    assert engine._local.rescue is None
    engine._preview_once(GAME)
    assert engine._mt.translate.call_count == 1
    assert engine.chunk_report()[0]["attempt"] == "exception"


def test_real_final_worker_wait_is_attributed_only_during_rescue_mt(engine):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    from src.engines.pipeline.engine import _FinalTranslation

    pending = merge(engine)
    engine._active.add(MIC)
    engine._rescue = True
    entered = threading.Event()
    dequeued = threading.Event()
    engine.inference.record_mt_queue = lambda *_: dequeued.set()

    def translate(sentence, **kwargs):
        if sentence == pending.text:
            entered.set()
            assert dequeued.wait(2)
        return "translated"

    engine._mt.translate.side_effect = translate
    with ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(engine._preview_once, GAME)
        assert entered.wait(2)
        final = replace(pending, text="mic final", caption=None)
        engine._run_translation(_FinalTranslation(MIC, final, time.perf_counter_ns()))
        done.result(timeout=2)
    (row,) = engine.chunk_report()
    assert row["final_lane"] == MIC.value
    assert 0 <= row["overlap_ms"] <= row["cost_ms"]
    assert engine._mt.translate.call_count == 2
    assert row["attempt"] == "published"


def test_empty_result_does_not_consume_another_tick_or_publish(engine):
    pending = merge(engine)
    engine._rescue = True
    engine._mt.translate.return_value = None
    engine._preview_once(GAME)
    engine._preview_once(GAME)
    assert pending.caption.translation is None
    assert engine.chunk_report()[0]["attempt"] == "empty"
    assert engine._mt.translate.call_count == 1
    engine._callbacks.on_translated_text.assert_not_called()


def test_backlogged_chunk_is_not_reused_after_queue_drains(engine):
    engine._rescue = True
    jobs = engine._lane[GAME].jobs
    jobs.put_nowait(_Job(GAME, b"newer", "en", "zh", False))
    merge(engine)
    jobs.get_nowait()
    jobs.task_done()
    engine._preview_once(GAME)
    assert engine.chunk_report()[0]["closed"] == "backlog"
    engine._mt.translate.assert_not_called()


def test_split_commit_is_not_assigned_to_the_original_caption(engine):
    pending = merge(engine)
    engine._translate_stable_text = Mock()
    engine._commit(GAME, replace(pending, caption=None))
    (row,) = engine.chunk_report()
    assert row["closed"] == "split"
    assert row["chunks"] is None and row["commit_ms"] is None
