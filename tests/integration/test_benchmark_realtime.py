"""Wall-clock replay contracts, with no downloads, audio devices or real sleeps."""

from queue import Queue
from unittest.mock import Mock

import pytest

from scripts import benchmark_realtime as rt
from src.core.latency import InferenceMetrics, WriteMetrics
from src.core.speech_gate import GateResult
from src.models.enums import Direction


def test_replay_tracks_parallel_frames_and_retains_missing_results(monkeypatch):
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        rt, "time", Mock(monotonic=lambda: now, sleep=sleep, process_time=lambda: now)
    )
    a, b = Direction.INBOUND, Direction.OUTBOUND
    line = rt.bench.Line(id="private", lang="en", text="private speech", checks=["走"])
    tracks = {d: [rt.Window(bytes(rt.FRAME), line)] for d in (a, b)}
    gates = {d: Mock(backend="silero") for d in (a, b)}
    gates[a].process.side_effect = [GateResult(True, True, b"pre")] + [GateResult(False)] * 75
    gates[b].process.return_value = GateResult(False)
    active = {}

    def send(d, data):
        assert data == b"pre" + bytes(rt.FRAME)
        row, origin = active[d]
        row.record(now - origin, "private speech", translated=False, final=False)
        row.record(0.5, "草稿", translated=True, final=False)
        row.record(0.9, "走！", translated=True, final=True)

    lane = Mock(jobs=Queue())
    lane.jobs.put(Mock(direction=b))
    lane.has_priority_work.return_value = True
    engine = Mock(send_pcm=send, inference=InferenceMetrics(), _lane={a: lane, b: lane})
    engine.pending_translations.return_value = 0
    stats = rt.replay(tracks, gates, engine, WriteMetrics(), active)
    assert stats["queue_peak"] == {"en": 0, "zh": 1}
    assert stats["unfinished_windows"] == 1
    assert stats["wall_s"] == 3.04 and stats["late_frames"] == 0
    assert stats["inference"] == {
        "en": engine.inference.profile(a),
        "zh": engine.inference.profile(b),
    }
    assert "private" not in str(stats)
    assert not active and gates[b].process.call_count == 76
    result = rt.summary(tracks[a])
    assert result["first_source_ms_p50"] == 40 and result["first_translation_ms_p50"] == 500
    assert result["after_wav_ms_p50"] == 860 and result["checks_passed"] == 1
    assert "private" not in str(result) and "走" not in str(result)
    missing = rt.summary(tracks[b])
    assert missing["no_final"] == missing["gate_closed"] == 1
    assert missing["last_final_ms_p50"] is None


def test_continuous_replay_does_not_claim_per_sentence_coverage():
    line = rt.bench.Line(id="clip", lang="zh", text="走", checks=["go"])
    rows = rt.windows([rt.bench.Sample(line, b"ab")] * 2, True)
    assert rows[0].pcm == b"ab" + bytes(4 * rt.FRAME) + b"ab"
    assert "no_final" not in rt.summary(rows)
    assert "checks_passed" not in rt.summary(rows)


def test_replay_rejects_fallback(monkeypatch):
    d = Direction.INBOUND
    monkeypatch.setattr(rt, "time", Mock(monotonic=lambda: 1, process_time=lambda: 0))
    with pytest.raises(RuntimeError, match="回退"):
        rt.replay(
            {d: [rt.Window(b"ab", None)]}, {d: Mock(backend="rms")}, Mock(), WriteMetrics(), {}
        )


@pytest.mark.parametrize(
    "game,mic,lang",
    [
        ("zip-en", "sensevoice", "both"),
        ("qwen-06", "sensevoice", "both"),
        (None, None, "both"),
        ("zip-en", None, "en"),
        (None, "sensevoice", "zh"),
    ],
)
@pytest.mark.parametrize("mt", ["nllb", "hy-mt2-1.8b", "hy-mt3-1.8b"])
def test_replay_uses_application_routes_and_only_warms_selected_channels(
    monkeypatch, game, mic, lang, mt
):
    from argparse import Namespace

    from src.engines.pipeline import engine

    args = Namespace(
        asr="x-asr",
        game_asr=game,
        mic_asr=mic,
        lang=lang,
        model=None,
        corpus=rt.bench.CORPUS,
        audio=None,
        continuous=False,
        cycles=1,
        tail_ms=4000,
        mt=mt,
        drain_ms=1000,
        vad_hangover_ms=320,
        economy_sentence_pause_ms=500,
    )
    selected = rt.routes(args)
    models = {d: rt.bench.ASR[name] for d, name in selected.items()}
    monkeypatch.setattr(rt, "matches_sha256", lambda *a, **kw: True)
    monkeypatch.setattr(rt, "gate_for", Mock())
    verified = Mock()
    monkeypatch.setattr(rt.bench, "require_files", verified)
    monkeypatch.setattr(
        rt.bench,
        "samples",
        lambda model, audio, language, corpus: [
            rt.bench.Sample(rt.bench.lines(language, corpus)[0], language.encode())
        ],
    )
    monkeypatch.setattr(rt.bench, "verified_mt", Mock())
    built = {}

    def build(cfg, device, model):
        assert model not in built and device == "cpu"
        built[model] = Mock()
        return built[model]

    monkeypatch.setattr(engine, "_build_local_asr", build)
    constructor = Mock()
    worker = Mock()
    worker.is_alive.return_value = False
    constructor.return_value._mt_worker = None
    constructor.return_value._async_mt = True
    constructor.return_value._preview_mt = True
    constructor.return_value._untranslated_retry_s = 1.5
    if mt == "hy-mt3-1.8b":
        args.first_draft_retry_ms = 3000
    constructor.return_value._lanes = [Mock(worker=worker, preview=None)]
    monkeypatch.setattr(rt, "EconomyPipelineEngine", constructor)
    replay = Mock(return_value={})
    monkeypatch.setattr(rt, "replay", replay)
    report = rt.run(args)
    assert report["first_draft_retry_ms"] == (3000 if mt == "hy-mt3-1.8b" else 1500)
    rt.bench.verified_mt.assert_called_once_with(mt)
    cfg = constructor.call_args.kwargs["config"]
    assert cfg.vad_hangover_ms == 320 and cfg.economy_sentence_pause_ms == 500
    assert cfg.economy_utterance_silence_ms == rt.AppConfigModel().economy_utterance_silence_ms
    assert report["timings_ms"] == {k: getattr(cfg, k) for k in rt.TIMINGS}
    assert cfg.economy_mt_backend == ("nllb" if mt == "nllb" else "hymt")
    assert report["mt"] == (cfg.economy_nllb_model if mt == "nllb" else mt)
    assert replay.call_args.kwargs["drain_ms"] == 1000
    assert report["asr_by_language"] == {rt.LANG[d]: mid for d, mid in models.items()}
    assert report["asr"] == ("mixed" if len(built) > 1 else next(iter(built)))
    assert verified.call_count == len(built) == len(set(models.values()))
    assert sum(m.recognize.call_count for m in built.values()) == len(selected)
    for d, mid in models.items():
        assert constructor.call_args.kwargs["asr"][d] is built[mid]
        built[mid].recognize.assert_any_call(rt.LANG[d].encode(), language=rt.LANG[d])
    constructor.return_value.preload_local.assert_called_once_with(tuple(selected))
    constructor.return_value.close.assert_called_once()
    worker.join.assert_called_once()
    assert replay.call_args.kwargs["tail_ms"] == 4000


@pytest.mark.parametrize(
    "game,mic,lang", [(None, "zip-en", "both"), ("qwen-06", None, "zh"), (None, "sensevoice", "en")]
)
def test_replay_rejects_wrong_language_or_inactive_override(game, mic, lang):
    with pytest.raises(ValueError):
        rt.routes(Mock(asr="x-asr", game_asr=game, mic_asr=mic, lang=lang))


def test_english_route_pairs_have_distinct_noise_and_no_overwrite(tmp_path, monkeypatch):
    import numpy as np

    from scripts import make_route_audio as maker

    pcm = np.full(6400, 1200, dtype="<i2").tobytes()
    synth = Mock(return_value=pcm)
    monkeypatch.setattr(maker.subprocess, "check_output", synth)
    out = tmp_path / "clips"
    maker.generate(out)
    assert synth.call_count == 20
    for voice in maker.VOICES:
        clean = rt.bench.samples("zip-en", out / voice, "en", maker.CORPUS)
        mixed = rt.bench.samples("zip-en", out / (voice + "-mixed"), "en", maker.CORPUS)
        assert len(clean) == len(mixed) == 10
        for a, b in zip(clean, mixed, strict=True):
            assert a.line == b.line and a.pcm == pcm and len(b.pcm) == len(pcm)
            noise = np.frombuffer(b.pcm, dtype="<i2").astype(float) - 1200
            assert 20 * np.log10(1200 / np.sqrt(np.mean(noise**2))) == pytest.approx(5, abs=0.01)
        assert mixed[0].pcm != mixed[1].pcm
    with pytest.raises(FileExistsError):
        maker.generate(out)


@pytest.mark.parametrize("tail", [0, 2999, 3020, 30040])
def test_invalid_replay_deadline_fails_before_start(tail, monkeypatch):
    run = Mock()
    monkeypatch.setattr(rt, "run", run)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", "--tail-ms", str(tail)])
    assert exc.value.code == 2
    run.assert_not_called()


def test_stress_replay_aligns_cycles_and_keeps_one_session(monkeypatch):

    a, b = Direction.INBOUND, Direction.OUTBOUND
    frame = b"x" * rt.FRAME
    tracks = {a: [rt.Window(frame, None)], b: [rt.Window(frame * 2, None)]}
    rt.repeat_streams(tracks, 2)
    assert tracks[a][0].pcm == frame + bytes(5 * rt.FRAME) + frame
    assert tracks[b][0].pcm == 2 * frame + bytes(4 * rt.FRAME) + 2 * frame
    lane = Mock(jobs=Queue())
    lane.busy.is_set.return_value = False
    lane.jobs.put(Mock(direction=a))
    lane.waiting_for_mt.is_set.return_value = True
    engine = Mock(
        _lane={a: lane, b: lane},
        _pending_text={a: object()},
        _deferred_asr_jobs={},
        inference=InferenceMetrics(),
        _buffers={a: Mock(has_audio=False), b: Mock(has_audio=True)},
    )
    gates = {d: Mock(backend="silero") for d in tracks}
    for gate in gates.values():
        gate.process.return_value = GateResult(False)
    metrics = WriteMetrics()
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(
        rt, "time", Mock(monotonic=lambda: now, process_time=lambda: now, sleep=sleep)
    )
    engine.pending_translations.side_effect = lambda d: 2 if d == b else 0
    lane.has_priority_work.return_value = False
    result = rt.replay(tracks, gates, engine, metrics, {}, tail_ms=30000)
    assert result["mt_outstanding_peak"] == {"en": 0, "zh": 2}
    assert result["unfinished_windows"] == 1
    assert metrics.session(a) == metrics.session(b) == 1
    assert [s["elapsed_s"] for s in result["checkpoints"]] == [3.32, 30, 30.32]
    end = result["checkpoints"][-1]["channels"]
    assert end["zh"]["mt_outstanding"] == 2
    assert end["en"]["pending_text"] and not end["en"]["buffered"]
    assert end["zh"]["waiting_for_mt"] and not end["zh"]["pending_text"]
    assert end["en"]["queued"] == 1 and end["zh"]["queued"] == 0
    assert end["zh"]["max_gap_ms"] == 30320 and end["zh"]["last_caption_ms"] is None
    row = tracks[a][0]
    row.record(3, "private", translated=True, final=True)
    row.record(7, "private", translated=True, final=True)
    assert row.longest_gap == 4 and not row.outputs
    assert rt.summary([row])["final_callbacks"] == 2


@pytest.mark.parametrize(
    "args",
    [["--cycles", "2"], ["--continuous", "--cycles", "0"], ["--continuous", "--cycles", "61"]],
)
def test_stress_rejects_invalid_repetition_before_loading(args):
    with pytest.raises(SystemExit):
        rt.main(["--audio", "unused", *args])


def test_unlabelled_replay_counts_missing_windows_and_uses_nearest_rank_p95():
    line = rt.bench.Line(id="a", lang="en", text="reference")
    rows = [rt.Window(bytes(32000), line) for _ in range(21)]
    for i, row in enumerate(rows[:20], start=1):
        row.record(i / 10, "private", translated=True, final=True)
        assert not row.outputs
    report = rt.summary(rows)
    assert report["no_final"] == 1 and report["first_translation_count"] == 20
    assert report["first_translation_ms_p50"] == 1050
    assert report["last_final_ms_p95"] == 1900 and report["after_wav_ms_p95"] == 900
    assert report["first_source_ms_p95"] is None and "checks_passed" not in report
    rows.append(rt.Window(b"", line.model_copy(update={"checks": ["走"]})))
    report = rt.summary(rows)
    assert report["checks_total"] == 1 and report["checks_passed"] == 0


def test_drain_delivers_late_final_without_another_gate_frame(monkeypatch):
    d = Direction.INBOUND
    row = rt.Window(bytes(rt.FRAME), rt.bench.Line(id="private", lang="en", text="private"))
    now = 0.0
    active = {}

    def sleep(seconds):
        nonlocal now
        now += seconds
        if seconds == 3:
            assert active[d][0] is row
            row.record(now, "private", translated=True, final=True)

    monkeypatch.setattr(
        rt, "time", Mock(monotonic=lambda: now, process_time=lambda: now, sleep=sleep)
    )
    gate = Mock(backend="silero")
    gate.process.return_value = GateResult(False)
    lane = Mock(jobs=Queue())
    lane.has_priority_work.side_effect = [True, False]
    engine = Mock(
        _lane={d: lane},
        _buffers={d: Mock(has_audio=False)},
        _pending_text={},
        _deferred_asr_jobs={},
        inference=InferenceMetrics(),
    )
    engine.pending_translations.return_value = 0
    report = rt.replay({d: [row]}, {d: gate}, engine, WriteMetrics(), active, drain_ms=3000)
    assert gate.process.call_count == 76 and report["wall_s"] == 6.04
    assert not active and "private" not in str(report)
    boundary = report["boundaries"][0]
    assert boundary["busy_before"] and not boundary["busy_after"]
    result = boundary["channels"]["en"]
    assert result["finals_before"] == 0 and result["finals_after"] == 1
    assert result["last_after_wav_ms"] == 6000


@pytest.mark.parametrize(
    "args",
    [
        ["--drain-ms", "-1"],
        ["--drain-ms", "30001"],
        ["--drain-ms", "20", "--continuous"],
        ["--mt", "auto"],
    ],
)
def test_replay_rejects_invalid_drain_or_online_backend(args):
    with pytest.raises(SystemExit):
        rt.main(["--audio", "unused", *args])


def test_source_score_pairs_final_worker_not_preview_and_counts_missed_words():
    from threading import Thread

    line = rt.bench.Line(id="clip", lang="en", text="don't go")
    row = rt.Window(b"", line)
    row.record(0.1, "Don't", translated=False, final=False)
    preview = Thread(
        target=lambda: row.record(0.2, "private preview", translated=False, final=False)
    )
    preview.start()
    preview.join()
    row.record(0.3, "别", translated=True, final=True)
    row.record(0.4, "go", translated=False, final=False)
    row.record(0.5, "走", translated=True, final=True)
    report = rt.summary([row, rt.Window(b"", line)])
    assert report["unpaired_finals"] == 0 and report["source_metric"] == "WER"
    assert report["source_errors"] == 2 and report["source_units"] == 4
    assert report["source_error_rate"] == 0.5 and "private" not in str(report)
    row.record(0.6, "走", translated=True, final=True)
    assert rt.summary([row])["unpaired_finals"] == 1
    assert "source_error_rate" not in rt.summary([row])


def test_source_score_chinese_keeps_repeated_words_and_ignores_previews():
    row = rt.Window(b"", rt.bench.Line(id="clip", lang="zh", text="左边"))
    row.record(0.1, "左边", translated=False, final=False)
    row.record(0.2, "left", translated=True, final=False)
    row.record(0.3, "左左边", translated=False, final=False)
    row.record(0.4, "left", translated=True, final=True)
    score = rt.summary([row])
    assert score["source_metric"] == "CER" and score["source_error_rate"] == 0.5
    assert "source_metric" not in rt.summary([rt.Window(b"", None)])


@pytest.mark.parametrize(
    "option,value",
    [
        ("--vad-preroll-ms", "2001"),
        ("--vad-open-ms", "0"),
        ("--sentence-pause-ms", "299"),
        ("--vad-sensitivity", "bad"),
    ],
)
def test_invalid_tuning_rejected_before_offline_or_loading(option, value, monkeypatch):
    enable = Mock()
    monkeypatch.setattr(rt.offline, "enable", enable)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", option, value])
    assert exc.value.code == 2
    enable.assert_not_called()


def test_vad_controls_preserve_zero_preroll_and_exclude_sentence_fields():
    import argparse

    parser = argparse.ArgumentParser()
    rt.add_tuning_options(parser, rt.VAD_TIMINGS)
    assert rt.tuning(parser.parse_args([]), rt.VAD_TIMINGS) == {}
    args = parser.parse_args(["--vad-preroll-ms", "0", "--vad-sensitivity", "low"])
    args.economy_sentence_pause_ms = 500
    assert rt.tuning(args, rt.VAD_TIMINGS) == {"vad_preroll_ms": 0, "vad_sensitivity": "low"}


def test_continuous_score_counts_missing_repeats_without_inventing_segment_boundaries():
    sample = rt.bench.Sample(rt.bench.Line(id="private", lang="en", text="go now"), b"xx")
    row = rt.windows([sample], True)[0]
    row.record(1, "go now", translated=False, final=False)
    row.record(2, "现在走", translated=True, final=True)
    result = rt.stream_score(row, [sample], 2)
    assert result["stream_errors"] == 2 and result["stream_units"] == 4
    assert result["stream_error_rate"] == 0.5 and "go now" not in str(result)
    assert rt.stream_score(row, [sample] * 100, 30)["stream_score_skipped"] == "size"
    row.record(3, "现在走", translated=True, final=True)
    assert rt.stream_score(row, [sample], 2)["stream_score_skipped"] == "unpaired"


def test_game_only_controls_apply_in_benchmark_without_touching_mic(monkeypatch):
    import argparse

    parser = argparse.ArgumentParser()
    rt.add_tuning_options(parser, rt.VAD_TIMINGS)
    args = parser.parse_args(["--vad-game-sensitivity", "low", "--vad-game-preroll-ms", "0"])
    cfg = rt.AppConfigModel(**rt.tuning(args, rt.VAD_TIMINGS))
    model = Mock()
    model.is_available.return_value = True
    monkeypatch.setattr(rt, "SileroVadEngine", Mock(return_value=model))
    game = rt.gate_for(Direction.INBOUND, None, cfg)
    mic = rt.gate_for(Direction.OUTBOUND, None, cfg)
    assert (game.sensitivity, game.preroll_ms) == ("low", 0)
    assert (mic.sensitivity, mic.preroll_ms) == (cfg.vad_sensitivity, cfg.vad_preroll_ms)


@pytest.mark.parametrize(
    "options",
    [
        ["--esc10-only"],
        ["--esc10-only", "--continuous", "--corpus", "speech.jsonl"],
        ["--lang", "zh", "--vad-game-preroll-ms", "0"],
        ["--vad-game-preroll-ms", "2001"],
        ["--vad-game-sensitivity", "invalid"],
    ],
)
def test_no_ignored_game_controls_or_invented_noise_references(monkeypatch, options):
    run = Mock()
    monkeypatch.setattr(rt, "run", run)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", *options])
    assert exc.value.code == 2
    run.assert_not_called()


def test_background_stream_tracks_spurious_previews_and_finals_but_never_scores_wer(
    tmp_path, monkeypatch
):
    import numpy as np

    from scripts import esc10

    monkeypatch.setattr(esc10, "load_noise", lambda path, digest: np.array([1000.0, -1000.0]))
    items = esc10.background_samples(tmp_path, "en")
    assert len(items) == 28 and len({i.line.id for i in items}) == 28
    assert np.frombuffer(items[1].pcm, "<i2").tolist() == [32, -32]
    row = rt.windows(items, True)[0]
    row.noise_callbacks = []
    row.record(1.1, "false", translated=False, final=False)
    row.record(1.3, "草稿", translated=True, final=False)
    row.record(1.5, "", translated=False, final=True)
    row.record(1.9, "final source", translated=False, final=False)
    row.record(2.0, "误报", translated=True, final=True)
    assert rt.summary([row])["preview_callbacks"] == row.finals == 1
    report = rt.stream_score(row, items, 1)
    assert report["stream_score_skipped"] == "no_reference"
    assert report["noise_cancellations_ms"] == [1500]
    assert report["noise_translation_callbacks"] == [
        {"at_ms": 1300, "final": False},
        {"at_ms": 2000, "final": True},
    ]
    assert "草稿" not in str(report) and "误报" not in str(report)


def test_clip_report_preserves_missing_tail_and_never_serializes_transcripts():
    pcm = b"\x00\x04" * 1280 + bytes(rt.FRAME)
    sample = rt.bench.Sample(
        rt.bench.Line(id="private_id", lang="en", text="private phrase here"), pcm
    )
    row = rt.windows([sample, sample], True)[0]
    row.sent_ranges = [(0, len(pcm))]
    row.record(0.2, "private phrase here", translated=False, final=False)
    row.record(0.4, "私密", translated=True, final=True)
    score = rt.stream_score(row, [sample, sample], 1)
    coverage = score["coverage"]
    assert score["stream_errors"] == 3
    assert coverage["gate_closed"] == 1
    first, last = coverage["clips"]
    assert first["matched_units"] == 3 and first["activity_end_ms"] == 80
    assert last["start_ms"] == 280 and last["sent_ms"] == 0 and last["matched_units"] == 0
    assert last["estimated_final_delay_ms"] is None
    assert coverage["estimated_final_delay_ms"] == {"n": 1, "p50": 320, "p95": 320}
    assert "private" not in str(score) and "私密" not in str(score)
    assert "coverage" not in rt.stream_score(row, [sample], 2)


def test_clip_report_ignores_silence_and_unmatched_suffix():
    from scripts.replay_coverage import activity_end, clip_report, percentiles

    assert activity_end(bytes(1400)) is None
    assert activity_end(bytes(1280) + b"\x00\x04" * 80) == 1440
    assert percentiles([]) == {"n": 0, "p50": None, "p95": None}
    assert percentiles(list(range(1, 21))) == {"n": 20, "p50": 10.5, "p95": 19}
    pcm = b"\x01\x04" * 640
    item = rt.bench.Sample(rt.bench.Line(id="test", lang="zh", text="前面三个后面两个"), pcm)
    out = clip_report([item], [(0, 640), (800, 1280)], ["前面三个"], [100], 0)
    assert out["clips"][0]["sent_ms"] == 35
    assert out["clips"][0]["matched_units"] == 4
    assert out["estimated_final_delay_ms"]["n"] == 0


def test_continuous_repeated_finals_are_counted_not_filtered_or_exported():
    line = rt.bench.Line(id="private", lang="en", text="Hold here hold here now", checks=["守住"])
    sample = rt.bench.Sample(line, bytes(rt.FRAME))
    row = rt.windows([sample], True)[0]
    for i, text in enumerate(("Hold here!", "hold here.", "Now."), 1):
        row.record(i, text, translated=False, final=False)
        row.record(i + 0.1, "private translation", translated=True, final=True)
    report = rt.stream_score(row, [sample], 1)
    assert report["adjacent_source_repeats"] == 1
    assert row.finals == 3 and report["stream_errors"] == 0
    assert "private" not in str(report) and "hold" not in str(report).lower()


def test_translation_preview_stats_count_traced_finals_not_callbacks():
    first = rt.Window(b"", None, previews=5, captions=(rt.CaptionSample(1, 2, 3, True),))
    second = rt.Window(b"", None, captions=(rt.CaptionSample(1, 7, 7), rt.CaptionSample(1, 9, 9)))
    assert rt.translation_preview_stats([first, second]) == {
        "eligible": 3,
        "previewed": 1,
        "coverage": 0.3333,
        "with_preview_ms": {"n": 1, "p50": 2, "p95": 2},
        "final_only_ms": {"n": 2, "p50": 8, "p95": 9},
    }
    assert rt.translation_preview_stats([])["coverage"] is None


@pytest.mark.parametrize(
    "options", [[], ["--mt", "hy-mt3-7b"], ["--mt", "hy-mt3-1.8b", "--serial-mt"]]
)
def test_first_draft_budget_rejects_inapplicable_combinations(monkeypatch, options):
    enable = Mock()
    monkeypatch.setattr(rt.offline, "enable", enable)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", "--first-draft-retry-ms", "2500", *options])
    assert exc.value.code == 2
    enable.assert_not_called()


@pytest.mark.parametrize(
    "delay,options",
    [
        (-40, ["--continuous"]),
        (20, ["--continuous"]),
        (30040, ["--continuous"]),
        (80, []),
        (80, ["--continuous", "--lang", "en"]),
        (80, ["--continuous", "--lang", "zh"]),
        (80, ["--continuous", "--cycles", "2"]),
    ],
)
def test_mic_offset_rejects_invalid_replays_before_loading(monkeypatch, delay, options):
    enable = Mock()
    monkeypatch.setattr(rt.offline, "enable", enable)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", "--mic-offset-ms", str(delay), *options])
    assert exc.value.code == 2
    enable.assert_not_called()


@pytest.mark.parametrize("game_frames", [1, 5])
def test_mic_offset_preserves_gate_input_and_track_local_timing(monkeypatch, game_frames):
    a, b = Direction.INBOUND, Direction.OUTBOUND
    frame = b"\x00\x04" * (rt.FRAME // 2)
    sample = rt.bench.Sample(rt.bench.Line(id="test", lang="zh", text="前进"), 2 * frame)

    def play(delay):
        now = 0.0
        active = {}
        times = {a: [], b: []}
        tracks = {a: [rt.Window(game_frames * frame, None)], b: rt.windows([sample], True)}
        tracks[b][0].start_delay_ms = delay

        def sleep(seconds):
            nonlocal now
            now += seconds

        def gate(d, data):
            times[d].append(round(1000 * now))
            # The second live mic frame opens the gate with one frame of preroll.
            opened = d == b and len(times[d]) == 2
            return GateResult(opened, opened, frame if opened else b"")

        def send(d, data):
            assert d == b and data == sample.pcm
            row, origin = active[d]
            row.record(now - origin, sample.line.text, translated=False, final=False)
            row.record(now - origin, "go", translated=True, final=True)

        monkeypatch.setattr(
            rt, "time", Mock(monotonic=lambda: now, sleep=sleep, process_time=lambda: now)
        )
        gates = {d: Mock(backend="silero") for d in tracks}
        for d in gates:
            gates[d].process.side_effect = lambda data, d=d: gate(d, data)
        lane = Mock(jobs=Queue())
        lane.has_priority_work.return_value = False
        engine = Mock(
            send_pcm=send,
            inference=InferenceMetrics(),
            _lane={a: lane, b: lane},
            _pending_text={},
            _deferred_asr_jobs={},
            _buffers={d: Mock(has_audio=False) for d in tracks},
        )
        engine.pending_translations.return_value = 0
        report = rt.replay(tracks, gates, engine, WriteMetrics(), active, tail_ms=8000)
        end = max(game_frames * 40, delay + 80)
        assert [cp["elapsed_s"] for cp in report["checkpoints"]] == [end / 1000 + 3, end / 1000 + 8]
        last = report["checkpoints"][-1]["channels"]
        assert last["zh"]["since_final_ms"] == last["zh"]["max_gap_ms"] == end + 8000 - delay - 80
        assert last["en"]["since_final_ms"] == end + 8000
        assert times[a][0] == 40 and times[b][0] == delay + 40
        assert times[a][-1] == max(game_frames, 2) * 40 + 8000
        assert times[b][-1] == end + 8000
        mic = tracks[b][0]
        assert mic.committed_ms == [80] and mic.sent_ranges == [(0, len(sample.pcm))]
        score = rt.stream_score(mic, [sample], 1)
        assert score["coverage"]["clips"][0]["estimated_final_delay_ms"] == 0
        return rt.summary(tracks[b]), score, rt.summary(tracks[a]), tracks[a][0].sent_digest

    assert play(80) == play(0)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--continuous"],
        ["--lang", "en"],
        ["--continuous", "--lang", "en", "--cycles", "2"],
        ["--continuous", "--lang", "en", "--esc10-only"],
        ["--continuous", "--lang", "en", "--corpus", "unused"],
    ],
)
def test_command_replay_rejects_incompatible_options_before_loading(monkeypatch, args):
    run = Mock()
    monkeypatch.setattr(rt, "run", run)
    with pytest.raises(SystemExit) as exc:
        rt.main(["--audio", "unused", "--speech-commands", *args])
    assert exc.value.code == 2
    run.assert_not_called()


def test_command_replay_separates_one_word_timing_from_normal_clip_coverage():
    sample = rt.bench.Sample(rt.bench.Line(id="private", lang="en", text="go"), b"\x00\x04" * 640)
    row = rt.windows([sample], True)[0]
    row.sent_ranges = [(0, rt.FRAME)]
    row.record(0.1, "GO!", translated=False, final=False)
    row.record(0.25, "private translation", translated=True, final=True)
    normal = rt.stream_score(row, [sample], 1)
    assert normal["coverage"]["estimated_final_delay_ms"]["n"] == 0
    report = rt.stream_score(row, [sample], 1, commands=True)
    assert report["command_energy"]["go"]["measured"] == 1
    assert report["speech_commands"]["standalone_final_delay_ms"]["p50"] == 210
    assert "private" not in str(report)
    row.finals += 1
    assert rt.stream_score(row, [sample], 1, commands=True)["stream_score_skipped"] == "unpaired"


def test_first_translation_trace_does_not_fabricate_missing_stages():
    from src.core.latency import FirstTranslation

    row = rt.Window(
        b"private",
        None,
        captions=(
            rt.CaptionSample(1, 16, 16, False, FirstTranslation(1, 2, 3, 4, 5)),
            rt.CaptionSample(1, 2, 3, True),
        ),
    )
    assert rt.first_translation_trace([row]) == {
        "eligible": 2,
        "missing": 1,
        "rows": [
            {
                "preview": False,
                "source_ms": 1,
                "prefix_or_boundary_ms": 1,
                "review_ms": 2,
                "queue_ms": 3,
                "dispatch_ms": 4,
                "mt_ms": 5,
                "translation_ms": 16,
            }
        ],
    }


@pytest.mark.parametrize("pending", ["buffered", "pending_text", "deferred", "none"])
def test_idle_workers_do_not_imply_all_captured_speech_was_finalized(monkeypatch, pending):
    d = Direction.INBOUND
    lane = Mock(jobs=Queue())
    lane.has_priority_work.return_value = False
    engine = Mock(
        _lane={d: lane},
        _buffers={d: Mock(has_audio=pending == "buffered")},
        _pending_text={d: object()} if pending == "pending_text" else {},
        _deferred_asr_jobs={d: object()} if pending == "deferred" else {},
        inference=InferenceMetrics(),
    )
    engine.pending_translations.return_value = 0
    gate = Mock(backend="silero")
    gate.process.return_value = GateResult(False)
    monkeypatch.setattr(rt, "time", Mock(monotonic=lambda: 1, process_time=lambda: 0))
    report = rt.replay({d: [rt.Window(b"ab", None)]}, {d: gate}, engine, WriteMetrics(), {})
    assert report["unfinished_windows"] == int(pending != "none")
