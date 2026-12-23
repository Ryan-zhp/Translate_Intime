"""Wall-clock replay contracts, with no downloads, audio devices or real sleeps."""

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

    engine = Mock(send_pcm=send, inference=InferenceMetrics())
    stats = rt.replay(tracks, gates, engine, WriteMetrics(), active)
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
def test_replay_uses_application_routes_and_only_warms_selected_channels(
    monkeypatch, game, mic, lang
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
    constructor.return_value._lanes = [Mock(worker=worker, preview=None)]
    monkeypatch.setattr(rt, "EconomyPipelineEngine", constructor)
    replay = Mock(return_value={})
    monkeypatch.setattr(rt, "replay", replay)
    report = rt.run(args)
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
    from queue import Queue

    a, b = Direction.INBOUND, Direction.OUTBOUND
    frame = b"x" * rt.FRAME
    tracks = {a: [rt.Window(frame, None)], b: [rt.Window(frame * 2, None)]}
    rt.repeat_streams(tracks, 2)
    assert tracks[a][0].pcm == frame + bytes(5 * rt.FRAME) + frame
    assert tracks[b][0].pcm == 2 * frame + bytes(4 * rt.FRAME) + 2 * frame
    lane = Mock(jobs=Queue())
    lane.busy.is_set.return_value = False
    lane.jobs.put(Mock(direction=a))
    engine = Mock(_lane={a: lane, b: lane})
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
    result = rt.replay(tracks, gates, engine, metrics, {}, tail_ms=30000)
    assert metrics.session(a) == metrics.session(b) == 1
    assert [s["elapsed_s"] for s in result["checkpoints"]] == [30, 30.32]
    end = result["checkpoints"][-1]["channels"]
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
