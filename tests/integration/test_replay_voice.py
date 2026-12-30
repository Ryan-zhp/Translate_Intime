"""Replay with the real economy speech FIFO, no models, sound device or network."""

import json
import queue
import threading
import time
from argparse import Namespace
from unittest.mock import Mock

import pytest

from scripts import benchmark_realtime as rt
from scripts import replay_voice as voice
from src.core.audio_player import AudioPlayer
from src.engines.base import EngineCallbacks
from src.models.config import AppConfigModel
from src.models.enums import Direction

GAME = Direction.INBOUND
MIC = Direction.OUTBOUND


def make_probe(monkeypatch):
    cfg = AppConfigModel(economy_asr_backend="local", economy_tts_backend="melo")
    runner = Mock()
    runner.loading.return_value = False
    runner.ready.return_value = True
    runner.infer.return_value = b"\x01\x00" * 160
    monkeypatch.setattr(voice.local, "verify_files", lambda model: "verified")
    monkeypatch.setattr(voice.local, "backend", lambda config: runner)
    probe = voice.VoiceProbe(cfg, "melo")
    cb = EngineCallbacks(*(Mock() for _ in range(8)))
    engine = rt.TracedEngine(config=cfg, callbacks=cb, tts=probe)
    engine._tts_queue = queue.Queue(maxsize=1)
    probe.attach(engine)
    engine._ensure_tts_started()
    return engine, probe, runner


def wait_done(probe):
    deadline = time.monotonic() + 3
    while probe.queue.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not probe.queue.unfinished_tasks


def test_worker_keeps_caption_identity_and_counts_real_evictions(monkeypatch):
    engine, probe, runner = make_probe(monkeypatch)
    entered = threading.Event()
    release = threading.Event()

    def synthesize(sample):
        entered.set()
        assert release.wait(3)
        return b"private!" * 40

    try:
        probe.warm()
        assert [c.args[0].line.lang for c in runner.infer.call_args_list] == ["en", "zh"]
        runner.infer.side_effect = synthesize
        probe.queue.caption(GAME)
        engine._enqueue_tts(GAME, "secret", "zh")
        assert entered.wait(3)
        probe.queue.caption(MIC)
        engine._enqueue_tts(MIC, "secret", "en")
        engine._enqueue_tts(MIC, "secret", "en")
        snapshot = probe.report()
        assert snapshot["status"] == {"synthesizing": 1, "queued": 1, "evicted": 1}
        assert snapshot["queue_limit"] == snapshot["queue_peak"] == 1
        release.set()
        wait_done(probe)
        report = probe.report()
        assert report["status"] == {"delivered": 2, "evicted": 1}
        assert snapshot["segments"][0]["returned_ms"] is None
        assert [r["caption"] for r in report["segments"]] == [1, 1, 1]
        assert report["channels"]["zh"]["final_to_queue_ms"]["n"] == 2
        assert report["channels"]["zh"]["without_first_pcm"] == 1
        assert report["channels"]["en"]["without_first_pcm"] == 0
        assert report["channels"]["zh"]["audio_s"] == 0.01
        assert "secret" not in json.dumps(report) and "private" not in json.dumps(report)
        for r in report["segments"][::2]:
            assert 0 <= r["final_ms"] <= r["queued_ms"] <= r["started_ms"] <= r["returned_ms"]
    finally:
        release.set()
        engine.close()
    runner.stop.assert_called_once()
    assert not probe.queue.unfinished_tasks


def test_cancelled_inflight_and_invalid_pcm_are_not_deliveries(monkeypatch):
    engine, probe, runner = make_probe(monkeypatch)
    try:
        probe.warm()

        def cancel(_):
            engine.cancel_pending_audio(GAME)
            return b"\x01\x00"

        runner.infer.side_effect = cancel
        probe.queue.caption(GAME)
        engine._enqueue_tts(GAME, "same", "zh")
        wait_done(probe)
        runner.infer.side_effect = [None, b"\x00\x00", b"X"]
        for _ in range(3):
            probe.queue.caption(GAME)
            engine._enqueue_tts(GAME, "same", "zh")
            wait_done(probe)
        report = probe.report()
        assert report["status"] == {"cancelled": 1, "invalid_pcm": 3}
        assert report["channels"]["en"]["without_first_pcm"] == 4
        assert report["estimated_shared_playback"]["retained_wait_ms"]["n"] == 0
    finally:
        engine.close()


def test_failed_warmup_never_queues_audio(monkeypatch):
    engine, probe, runner = make_probe(monkeypatch)
    try:
        runner.infer.side_effect = [b"\x01\x00", None]
        with pytest.raises(RuntimeError, match="预热失败"):
            probe.warm()
        assert not probe.queue.segments
    finally:
        engine.close()
    runner.stop.assert_called_once()


def segment(at, seconds, source="en", caption=1):
    return {
        "caption": caption,
        "final_ms": 0,
        "returned_ms": at,
        "samples": round(seconds * 16000),
        "source": source,
    }


def test_shared_output_evicts_only_waiting_audio_then_projects_remaining_time():
    rows = [segment(0, 20), segment(100, 10, "zh"), segment(200, 20), segment(300, 7)]
    report = voice.estimate_playback(rows, 25000)
    assert report["arrivals_while_busy"] == 3
    assert report["waiting_peak_s"] == 30
    assert report["dropped_by_source"] == {"zh": 1}
    assert report["dropped_s"] == 10
    assert report["remaining_s"] == 22
    assert report["retained_wait_ms"] == {"n": 3, "p50": 19800, "p95": 39700}


def test_playback_advances_multiple_clauses_and_honours_exact_boundaries():
    rows = [segment(0, 2), segment(500, 1), segment(500, 1), segment(4000, 1), segment(None, 0)]
    report = voice.estimate_playback(rows, 6000)
    assert report["arrivals_while_busy"] == 2
    assert report["retained_wait_ms"] == {"n": 4, "p50": 750, "p95": 2500}
    assert report["remaining_s"] == 0
    assert not report["dropped_by_source"]


def test_playback_accepts_an_oversize_segment_when_no_other_audio_is_waiting():
    report = voice.estimate_playback([segment(0, 1), segment(50, 32)], 1000)
    assert report["waiting_peak_s"] == report["remaining_s"] == 32
    assert not report["dropped_by_source"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"trace_jobs": False},
        {"continuous": False},
        {"cycles": 2},
        {"lang": "zh"},
        {"serial_mt": True},
        {"probe_first_chunk": True},
        {"tts_channel": "game", "tts": None},
        {"tts_channel": "unknown"},
    ],
)
def test_voice_requires_regular_duplex_trace_before_model_access(invalid):
    args = Namespace(
        asr="sensevoice",
        game_asr=None,
        mic_asr=None,
        tts="melo",
        lang="both",
        trace_jobs=True,
        continuous=True,
        cycles=1,
    )
    vars(args).update(invalid)
    with pytest.raises(ValueError, match="--tts"):
        rt.run(args)


def test_shared_losses_match_player_enqueue_and_keep_caption_boundaries(monkeypatch):
    # The first clause is already playing. The remaining clauses arrive together.
    rows = [
        segment(0, 5),
        segment(1, 13, "zh"),
        segment(1, 5, "en", 2),
        segment(1, 12, "en", 2),
        segment(1, 16, "zh", 2),
    ]
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer()
    player._running = True
    for row in rows[1:]:
        player.play(bytes(2 * row["samples"]), game=row["source"] == "en")
    report = voice.estimate_playback(rows, 5000)
    assert player.queued_seconds == report["remaining_s"] == 28
    assert player._queue.qsize() == 2
    assert [player._queue.get_nowait()[0].game for _ in range(2)] == [True, False]
    assert report["dropped_by_source"] == {"zh": 1, "en": 1}
    assert report["captions_fully_dropped"] == report["captions_partly_dropped"] == 1
    assert report["first_clauses_dropped"] == 2
    assert report["final_to_retained_first_start_ms"] == {"n": 2, "p50": 8500, "p95": 17000}


def test_independent_outputs_use_same_arrivals_without_cross_direction_wait():
    q = voice.VoiceQueue(16, lambda: None)
    for d in [GAME, MIC, GAME, MIC]:
        q.caption(d)
        q.segments.append(
            voice.Segment(d, len(q.finals[d]), 0, 0, 0, 0.1, 16_000 * 12, "delivered")
        )
    report = q.snapshot(0)
    assert report["estimated_shared_playback"]["dropped_by_source"] == {"zh": 1}
    for output in report["estimated_separate_playback"].values():
        assert output["arrivals_while_busy"] == 1
        assert output["waiting_peak_s"] == 12
        assert not output["dropped_by_source"]
        assert output["final_to_retained_first_start_ms"]["p50"] == 6100


def test_unreturned_first_clause_is_not_a_playback_drop_or_a_late_first_start():
    stats = voice.estimate_playback([segment(None, 0), segment(100, 1)], 2000)
    assert stats["first_clauses_dropped"] == 0
    assert stats["final_to_retained_first_start_ms"]["n"] == 0
    assert stats["retained_wait_ms"]["n"] == 1


@pytest.mark.parametrize(
    "model,channel,enabled",
    [
        (None, None, set()),
        ("melo", None, {GAME, MIC}),
        ("kokoro", None, {GAME, MIC}),
        ("melo", "game", {GAME}),
        ("kokoro", "mic", {MIC}),
        ("kokoro", "both", {GAME, MIC}),
    ],
)
def test_realtime_run_only_speaks_translated_finals_when_enabled(
    monkeypatch, model, channel, enabled
):
    args = Namespace(
        asr="sensevoice",
        game_asr="zip-en",
        mic_asr=None,
        mt="nllb",
        tts=model,
        tts_channel=channel,
        lang="both",
        trace_jobs=True,
        continuous=True,
        cycles=1,
        model=None,
        corpus=rt.bench.CORPUS,
        audio=None,
        tail_ms=3000,
        drain_ms=0,
    )
    runner = Mock()
    runner.ready.return_value = True
    runner.loading.return_value = False
    runner.infer.return_value = b"\x01\x00" * 160
    check = Mock(return_value="verified")
    monkeypatch.setattr(voice.local, "verify_files", check)
    monkeypatch.setattr(voice.local, "backend", Mock(return_value=runner))
    monkeypatch.setattr(rt, "matches_sha256", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "gate_for", Mock())
    monkeypatch.setattr(rt.bench, "require_files", Mock())
    monkeypatch.setattr(rt.bench, "verified_mt", Mock())
    monkeypatch.setattr(rt, "build_channel_asr", lambda cfg: {d: Mock() for d in Direction})
    monkeypatch.setattr(
        rt.bench,
        "samples",
        lambda name, audio, lang, corpus: [
            rt.bench.Sample(rt.bench.lines(lang, corpus)[0], bytes(rt.FRAME))
        ],
    )
    monkeypatch.setattr("src.engines.pipeline.offline_resources.check_channel", Mock())

    def fake_replay(tracks, gates, engine, metrics, active, **kwargs):
        assert set(tracks) == {GAME, MIC}
        for d in tracks:
            assert engine._play_voice[d] is (d in enabled)
            active[d] = tracks[d][0], time.monotonic()
            engine._callbacks.on_caption(d, rt.CaptionUpdate(1, 1, "private", "draft"))
            engine._callbacks.on_caption(d, rt.CaptionUpdate(1, 1, "private", final=True))
            engine._callbacks.on_caption(d, rt.CaptionUpdate(1, 2, "private", "secret", True))
            if d in enabled:
                engine._enqueue_tts(d, "secret", "en" if d == MIC else "zh")
        if model:
            wait_done(engine._tts)
        return {}

    monkeypatch.setattr(rt, "replay", fake_replay)
    report = rt.run(args)
    assert {k: v["final_callbacks"] for k, v in report["channels"].items()} == {"en": 1, "zh": 1}
    if model is None:
        assert "voice" not in report
        check.assert_not_called()
        runner.start.assert_not_called()
    else:
        check.assert_called_once_with(model)
        assert voice.local.backend.call_args.args[0].economy_tts_backend == model
        assert report["voice"]["enabled_sources"] == sorted(rt.LANG[d] for d in enabled)
        assert report["voice"]["finals"] == {"en": int(GAME in enabled), "zh": int(MIC in enabled)}
        assert report["voice"]["status"] == {"delivered": len(enabled)}
        assert runner.infer.call_count == 2 + len(enabled)  # Both warmups, only enabled finals.
        runner.stop.assert_called_once()
    assert "secret" not in json.dumps(report) and "private" not in json.dumps(report)


def test_wrong_model_rejected_before_file_access(monkeypatch):
    check = Mock()
    monkeypatch.setattr(voice.local, "verify_files", check)
    with pytest.raises(ValueError, match="后端不一致"):
        voice.VoiceProbe(AppConfigModel(economy_tts_backend="melo"), "kokoro")
    check.assert_not_called()


def test_wrong_target_does_not_reach_adapter(monkeypatch):
    engine, probe, runner = make_probe(monkeypatch)
    try:
        probe.queue.current = voice.Segment(GAME, 1, 0, 0)
        with pytest.raises(RuntimeError, match="目标语言"):
            probe.synthesize("private", language="en")
        runner.infer.assert_not_called()
    finally:
        engine.close()
