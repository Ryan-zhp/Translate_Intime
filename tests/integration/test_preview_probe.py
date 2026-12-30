"""Paired callback and translation scheduling probes, with no live models."""

import time
from argparse import Namespace
from unittest.mock import Mock

import pytest

from scripts import benchmark_realtime as rt
from scripts import preview_probe as probe
from src.core.latency import CaptionTrace
from src.engines.base import CaptionUpdate, EngineCallbacks
from src.engines.pipeline.engine import _PreviewState
from src.models.config import AppConfigModel
from src.models.enums import Direction


def test_gap_requires_changed_source_and_same_generation_recovery(monkeypatch):
    clock = Mock()
    monkeypatch.setattr(probe, "time", clock)
    continuity = probe.DraftContinuity()
    clock.monotonic.return_value = 1
    continuity.record(CaptionUpdate(1, 2, "private", "译文"))
    continuity.record(CaptionUpdate(1, 2, "private"))
    assert not continuity.report()["open"]
    clock.monotonic.return_value = 2
    continuity.record(CaptionUpdate(1, 2, "private 2"))
    clock.monotonic.return_value = 3
    continuity.record(CaptionUpdate(1, 1, "late", "迟到", True))
    continuity.record(CaptionUpdate(1, 2, "private 3"))
    assert continuity.report()["open"]
    clock.monotonic.return_value = 3.5
    continuity.record(CaptionUpdate(1, 2, "private 3", "定稿", True))
    assert continuity.report() == {
        "recovered_ms": {"n": 1, "p50": 1500, "p95": 1500},
        "interrupted": 0,
        "interrupted_ms": {"n": 0, "p50": None, "p95": None},
        "open": False,
        "key_changes": {
            "recovered_ms": {"n": 1, "p50": 500, "p95": 500},
            "interrupted_ms": {"n": 1, "p50": 1000, "p95": 1000},
            "interrupted": 1,
            "open": False,
            "by_kind": {"direction": 0, "negation": 0, "number": 2},
            "preview_recoveries": 0,
        },
    }


@pytest.mark.parametrize(
    "end",
    [
        CaptionUpdate(1, 2, "", final=True),
        CaptionUpdate(1, 3, "new"),
        CaptionUpdate(2, 0, "next", "next"),
    ],
)
def test_cancel_supersede_and_restart_are_not_gap_recoveries(end, monkeypatch):
    clock = Mock()
    clock.monotonic.side_effect = [1, 2, 2.75]
    monkeypatch.setattr(probe, "time", clock)
    continuity = probe.DraftContinuity()
    continuity.record(CaptionUpdate(1, 2, "A", "a"))
    continuity.record(CaptionUpdate(1, 2, "B"))
    continuity.record(end)
    report = continuity.report()
    assert report["interrupted"] == 1 and not report["open"]
    assert report["recovered_ms"]["n"] == 0
    assert report["interrupted_ms"] == {"n": 1, "p50": 750, "p95": 750}


@pytest.mark.parametrize("one_key_revision", [False, True])
def test_preview_budget_keeps_first_retry_source_and_final(tmp_path, one_key_revision):
    d = Direction.INBOUND
    asr = Mock(configured=True, warming_up=False, preview_supported=True)
    asr.recognize.side_effect = ["Go", "Go left", "Go left now!"]
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "走"
    callbacks = EngineCallbacks(*(Mock() for _ in range(8)))
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="hymt",
    )
    engine = probe.FirstTranslationEngine(
        config=cfg, callbacks=callbacks, asr=asr, mt=mt, one_key_revision=one_key_revision
    )
    engine._active.add(d)
    try:
        engine.send_pcm(d, b"\0\x40" * 16000)
        with engine._mt_lock:
            engine._preview_once(d)
        mt.translate.assert_not_called()
        engine._preview_once(d)
        assert mt.translate.call_count == 1
        state = engine._preview_state[d]
        state.at = 0
        engine.send_pcm(d, b"\0\x40" * 16000)
        engine._preview_once(d)
        assert state.retry is None
        assert engine.skipped_revisions[d] == int(not one_key_revision)
        assert engine.published_revisions[d] == int(one_key_revision)
        assert mt.translate.call_count == 1 + int(one_key_revision)
        callbacks.on_source_text.assert_called_with(d, "Go left", False)
        engine.finish_utterance(d)
        engine._process_job(engine._lane[d].jobs.get_nowait())
        assert mt.translate.call_count == 2 + int(one_key_revision)
        assert mt.translate.call_args.args[0] == "Go left now!"
        assert callbacks.on_translated_text.call_args.args[-1] is True
    finally:
        engine.close()


@pytest.mark.parametrize("trace,serial", [(False, False), (True, True)])
def test_invalid_first_only_options_fail_before_loading(trace, serial):
    args = Namespace(
        lang="en",
        asr="sensevoice",
        game_asr=None,
        mic_asr=None,
        first_translation_only=True,
        trace_jobs=trace,
        serial_mt=serial,
    )
    with pytest.raises(ValueError, match="first-translation-only"):
        rt.run(args)


@pytest.mark.parametrize(
    "before,after,changed",
    [
        ("Go left", "Go right", True),
        ("Go left", "GO LEFT now!", False),
        ("Right now", "Right now don't fire", True),
        ("Don’t go", "Don't go yet", False),
        ("Do not shoot", "Do shoot", True),
        ("Wait", "Wait until it's bright enough upstairs", False),
        ("Go", "Go for the leftover notebook", False),
        ("Wait fifteen seconds", "Wait fifty seconds", True),
        ("Wait ２.５ seconds", "wait 2.5 seconds!", False),
        ("走左边", "走右边", True),
        ("别开枪", "开枪", True),
        ("两秒", "三秒", True),
        ("等15秒", "等16秒", True),
    ],
)
def test_markers_track_value_and_order_not_plain_growth(before, after, changed):
    assert (probe.key_markers(before) != probe.key_markers(after)) is changed


def test_critical_clock_starts_on_change_not_growth_and_stops_on_retraction(monkeypatch):
    clock = Mock()
    clock.monotonic.side_effect = [0, 1, 2, 3, 4, 5, 5.75]
    monkeypatch.setattr(probe, "time", clock)
    continuity = probe.DraftContinuity()
    continuity.record(CaptionUpdate(1, 1, "Go left", "走左边"))
    continuity.record(CaptionUpdate(1, 1, "Go left now"))
    continuity.record(CaptionUpdate(1, 1, "Go right"))
    continuity.record(CaptionUpdate(1, 1, "Go right now"))
    assert continuity.report()["key_changes"]["open"]
    continuity.record(CaptionUpdate(1, 1, "Go right now", "现在走右边"))
    continuity.record(CaptionUpdate(1, 1, "Don't go right"))
    continuity.record(CaptionUpdate(1, 1, "Go right!", "走右边", True))
    report = continuity.report()
    assert report["recovered_ms"]["n"] == 2
    assert report["key_changes"] == {
        "by_kind": {"direction": 1, "negation": 1, "number": 0},
        "preview_recoveries": 1,
        "recovered_ms": {"n": 1, "p50": 2000, "p95": 2000},
        "interrupted_ms": {"n": 1, "p50": 750, "p95": 750},
        "interrupted": 1,
        "open": False,
    }
    assert "right" not in str(report)


@pytest.fixture
def revision_engine(tmp_path):
    engine = probe.FirstTranslationEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_asr_backend="local",
            economy_mt_backend="hymt",
        ),
        callbacks=EngineCallbacks(*(Mock() for _ in range(8))),
        asr=Mock(configured=True, warming_up=False, preview_supported=True),
        mt=Mock(configured=True, warming_up=False),
        one_key_revision=True,
    )
    engine._active.update(Direction)
    try:
        yield engine
    finally:
        engine.close()


def _draft(engine, caption, text, d=Direction.INBOUND):
    session = engine._session(d)
    state = _PreviewState(
        generation=engine._preview_gen[d],
        chunk_seq=engine._chunk_seq[d],
        shown=text,
        retry=(session, caption),
    )
    engine._translate_preview(d, state, session, caption, time.perf_counter())
    return state


def test_only_one_successful_change_across_chunks_and_independent_directions(revision_engine):
    engine = revision_engine
    en, zh = Direction.INBOUND, Direction.OUTBOUND
    a, b = CaptionTrace(0), CaptionTrace(0)
    engine._mt.translate.side_effect = ["走左边", "wait", "走右边", "don't wait", "开火", "别开火"]
    assert _draft(engine, a, "Go left").translated_for
    assert _draft(engine, b, "等", zh).translated_for
    engine._chunk_seq[en] += 1
    assert _draft(engine, a, "Go left now").retry is None
    assert _draft(engine, a, "Go right now").translated_for
    assert _draft(engine, b, "别等", zh).translated_for
    engine._chunk_seq[en] += 1
    assert not _draft(engine, a, "Don't go right").translated_for
    assert engine.published_revisions == {en: 1, zh: 1}
    assert engine.skipped_revisions == {en: 2, zh: 0}
    engine._preview_gen[en] += 1
    c = CaptionTrace(0)
    assert _draft(engine, c, "Fire").translated_for
    assert _draft(engine, c, "Do not fire").translated_for
    assert engine.published_revisions[en] == 2


def test_revision_survives_contention_empty_and_stale_result(revision_engine):
    engine = revision_engine
    d = Direction.INBOUND
    caption = CaptionTrace(0)

    def translate(text, **kwargs):
        if text == "Wait 3":
            engine._chunk_seq[d] += 1
        return None if text == "Wait 2" else "等待"

    engine._mt.translate.side_effect = translate
    with engine._mt_lock:
        assert _draft(engine, caption, "Wait").retry is not None
    assert _draft(engine, caption, "Wait").translated_for
    with engine._mt_lock:
        assert not _draft(engine, caption, "Wait 1").translated_for
    engine._lane[Direction.OUTBOUND].waiting_for_mt.set()
    try:
        assert not _draft(engine, caption, "Wait 1").translated_for
    finally:
        engine._lane[Direction.OUTBOUND].waiting_for_mt.clear()
    assert not _draft(engine, caption, "Wait 2").translated_for
    assert not _draft(engine, caption, "Wait 3").translated_for
    assert engine.published_revisions[d] == 0
    assert _draft(engine, caption, "Wait 4").translated_for
    assert engine.published_revisions[d] == 1
    assert engine.revision_attempts[d] == 5
    assert {key: n for key, n in engine.revision_outcomes[d].items() if n} == {
        "lock_busy": 1,
        "final_priority": 1,
        "empty": 1,
        "stale_result": 1,
        "published": 1,
    }
    assert engine._mt.translate.call_count == 4


@pytest.mark.parametrize("reset", ["session", "generation", "identity"])
def test_new_context_cannot_borrow_a_revision(revision_engine, reset):
    engine = revision_engine
    d = Direction.INBOUND
    caption = CaptionTrace(0)
    engine._mt.translate.return_value = "走"
    _draft(engine, caption, "Go")
    if reset == "session":
        engine._reset_session(d)
    elif reset == "generation":
        engine._preview_gen[d] += 1
    else:
        caption = CaptionTrace(0, source=caption.source, translation=caption.translation)
    assert not _draft(engine, caption, "Go left").translated_for
    assert _draft(engine, None, "Go left").translated_for
    assert engine._mt.translate.call_count == 2


@pytest.mark.parametrize(
    "options",
    [
        {"trace_jobs": False},
        {"serial_mt": True},
        {"first_translation_only": True},
        {"hybrid_game_preview": True},
        {"incremental_game_preview": True},
    ],
)
def test_invalid_revision_options_fail_before_loading(options):
    args = Namespace(
        lang="en", asr="zip-en", game_asr=None, mic_asr=None, one_key_revision=True, trace_jobs=True
    )
    vars(args).update(options)
    with pytest.raises(ValueError, match="one-key-revision|互斥"):
        rt.run(args)


def test_scripted_corrections_require_paired_drafts_and_reject_old_markers():
    from scripts.benchmark_preview_changes import measure

    mt = Mock(configured=True, warming_up=False)
    mt.translate.side_effect = [
        "左转",
        "右转",
        "开门",
        "别开门",
        "禁止射击",
        "不要开枪",
        "等十五秒",
        "等十五或五十秒",
        "right",  # Corrected marker was already wrong on the first draft.
        "right",
        "open",
        "don’t open",
        "don't fire",
        "fire now",
        None,
        "fifty seconds",
    ]
    report = measure(mt)
    assert report["revision_ms"]["n"] == 7
    assert {k for k, v in report["cases"].items() if not v["marker_match"]} == {
        "en_remove_not",
        "en_number",
        "zh_direction",
        "zh_number",
    }
    assert not report["cases"]["zh_number"]["revised"]
    assert "不要开枪" not in str(report)


def test_attempt_reasons_separate_stale_input_from_loading(revision_engine):
    engine = revision_engine
    d = Direction.INBOUND
    caption = CaptionTrace(0)
    engine._mt.translate.return_value = "走"
    _draft(engine, caption, "Go")
    engine._mt.warming_up = True
    _draft(engine, caption, "Go left")
    engine._mt.warming_up = False
    stale = _PreviewState(generation=engine._preview_gen[d], chunk_seq=-1, shown="Go right")
    engine._translate_preview(d, stale, engine._session(d), caption, time.perf_counter())
    assert engine.revision_outcomes[d]["warming_up"] == 1
    assert engine.revision_outcomes[d]["stale_input"] == 1
    assert engine.revision_attempts[d] == sum(engine.revision_outcomes[d].values()) == 2
    assert engine._mt.translate.call_count == 1
    assert _draft(engine, caption, "Go right").translated_for
    assert engine.revision_outcomes[d]["published"] == 1


def test_critical_visit_counts_intervals_not_calls_or_old_sessions():
    probe_log = probe.DraftContinuity()
    probe_log.record(CaptionUpdate(2, 1, "Go", "走"))
    probe_log.record(CaptionUpdate(2, 1, "Go left"))
    state = _PreviewState(generation=1, shown="Go left")
    probe_log.visit(1, state, attempted=True)
    probe_log.visit(2, _PreviewState(generation=0, shown="Go left"), attempted=True)
    probe_log.record(CaptionUpdate(2, 1, "Go right"))
    probe_log.visit(2, state, attempted=True)
    assert probe_log.revision_coverage() == {"not_visited": 2, "skipped_only": 0, "attempted": 0}
    state.shown = "Go right now"
    for allowed in (False, False, True, True, False):
        probe_log.visit(2, state, attempted=allowed)
    probe_log.record(CaptionUpdate(2, 1, "Go right now", "现在向右"))
    probe_log.record(CaptionUpdate(2, 1, "Don't go right"))
    state.shown = "Don't go right"
    probe_log.visit(2, state, attempted=False)
    probe_log.record(CaptionUpdate(2, 2, "Next"))
    probe_log.visit(2, state, attempted=True)
    assert probe_log.revision_coverage() == {"not_visited": 1, "skipped_only": 1, "attempted": 1}


def test_revision_coverage_joins_actual_policy_calls(revision_engine):
    d = Direction.INBOUND
    engine = revision_engine
    continuity = probe.DraftContinuity()
    engine._continuity[d] = continuity
    engine._mt.translate.return_value = "走"
    caption = CaptionTrace(0)
    _draft(engine, caption, "Go")
    session, generation = engine._session(d), engine._preview_gen[d]
    continuity.record(CaptionUpdate(session, generation, "Go", "走"))
    continuity.record(CaptionUpdate(session, generation, "Go left"))
    with engine._mt_lock:
        _draft(engine, caption, "Go left")
    _draft(engine, caption, "Go left")
    continuity.record(CaptionUpdate(session, generation, "Go left", "向左"))
    continuity.record(CaptionUpdate(session, generation, "Go right"))
    _draft(engine, caption, "Go right")
    assert engine.revision_attempts[d] == 2
    assert continuity.revision_coverage() == {"not_visited": 0, "skipped_only": 1, "attempted": 1}


def test_revision_exception_is_counted_and_does_not_consume_slot(revision_engine):
    engine = revision_engine
    caption = CaptionTrace(0)
    d = Direction.INBOUND
    engine._mt.translate.side_effect = ["走", RuntimeError("temporary"), "向左走"]
    _draft(engine, caption, "Go")
    with pytest.raises(RuntimeError, match="temporary"):
        _draft(engine, caption, "Go left")
    assert _draft(engine, caption, "Go left").translated_for
    assert engine.revision_outcomes[d]["exception"] == 1
    assert engine.revision_outcomes[d]["published"] == 1
    assert sum(engine.revision_outcomes[d].values()) == engine.revision_attempts[d] == 2
