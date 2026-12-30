"""Causal queue comparisons from anonymous callback times, with no device or models."""

import json

import pytest

from scripts import benchmark_playback as bp


def clause(at, ms, lang="en", number=1, *, final=0):
    return {
        "source": lang,
        "caption": number,
        "final_ms": final,
        "queued_ms": final,
        "started_ms": at,
        "returned_ms": at,
        "samples": ms * 16,
        "status": "delivered",
    }


def trace_report():
    return {
        "unfinished_windows": 0,
        "channels": {lang: {"final_callbacks": 1} for lang in ("en", "zh")},
        "voice": {
            "segments": [clause(100, 1000), clause(200, 500), clause(300, 1000, "zh")],
            "status": {"delivered": 3},
            "finals": {"en": 1, "zh": 1},
            "end_ms": 4000,
        },
    }


def policies(rows, end=30000):
    return bp.compare([bp.Trace(rows, end)])["policies"]


def test_whole_waits_for_last_callback_but_streaming_will_finish_admitted_caption():
    rows = [clause(100, 1000), clause(6000, 500)]
    results = policies(rows)
    stream = results["shared_gate_3000"]["all"]
    assert stream["complete"] == stream["complete_started_by_5s"] == 1
    assert stream["complete_start_ms"]["p50"] == 100
    assert stream["complete_end_ms"]["p50"] == 6500
    whole = results["shared_whole"]["all"]
    assert whole["complete_start_ms"]["p50"] == 6000
    assert whole["complete_end_ms"]["p50"] == 7500
    assert whole["complete_started_by_5s"] == 0
    assert rows[0]["samples"] == 16000 and rows[0]["returned_ms"] == 100


def test_gate_rejects_all_clauses_and_does_not_retime_later_synthesis():
    rows = [
        clause(0, 6000),
        clause(1000, 2000, "zh"),
        clause(6100, 1000, "zh"),
        clause(7000, 1000, "zh", 2, final=6500),
    ]
    scores = policies(rows)
    result = scores["shared_gate_5000"]["by_source"]["zh"]
    assert result["dropped"] == result["complete"] == 1
    assert result["lost_audio_s"] == 3
    assert result["missing_head"] == result["partial"] == 0
    assert result["complete_start_ms"]["p50"] == 500
    assert scores["separate_gate_5000"]["all"]["complete"] == 3
    assert scores["shared_gate_8000"]["all"]["complete"] == 3


def test_deadline_is_inclusive_and_counts_even_synthesis_only_delay():
    rows = [clause(5000, 1000), clause(5001, 1000, "zh")]
    result = policies(rows)["separate_gate_5000"]
    assert result["by_source"]["en"]["complete_started_by_5s"] == 1
    assert result["by_source"]["zh"]["complete_start_ms"] == {"n": 0, "p50": None, "p95": None}
    assert result["all"]["dropped"] == 1
    assert policies(rows)["shared_gate_3000"]["all"]["dropped"] == 2


def test_overflow_counts_orphaned_tail_not_a_complete_or_timely_caption():
    rows = [clause(0, 9000), clause(100, 15000, "zh"), clause(200, 16000, "zh")]
    scores = policies(rows)
    fifo = scores["shared_fifo"]["all"]
    assert fifo["partial"] == fifo["missing_head"] == 1
    assert fifo["complete"] == fifo["complete_started_by_5s"] == 1
    assert fifo["lost_audio_s"] == 15
    assert scores["shared_whole"]["all"]["complete"] == 2
    assert scores["shared_whole"]["max_remaining_s"] == 10
    assert scores["shared_gate_5000"]["all"]["dropped"] == 1


def test_gate_fails_closed_if_a_later_clause_overflows_a_reservation():
    rows = [clause(0, 5000), clause(100, 15000), clause(200, 16000)]
    with pytest.raises(ValueError, match="播放上限"):
        policies(rows)


def test_intersection_excludes_synthesis_gaps_and_resets_on_each_run():
    # English plays [0,1] and [3,5]; Chinese plays [3,4] and [4,6].
    rows = [clause(0, 1000), clause(3000, 2000), clause(3000, 1000, "zh"), clause(3000, 2000, "zh")]
    trace = bp.Trace(rows, 4000)
    results = bp.compare([trace, trace])["policies"]
    assert results["shared_fifo"]["simultaneous_audio_s"] == 0
    assert results["shared_fifo"]["max_remaining_s"] == 4
    separate = results["separate_fifo"]
    assert separate["simultaneous_audio_s"] == 4
    assert separate["all"]["complete"] == 4
    assert separate["max_remaining_s"] == 2
    assert separate["by_source"]["zh"]["complete_start_ms"]["p50"] == 3000


def test_summary_pools_individual_captions_not_per_run_medians():
    one = bp.Trace([clause(0, 1000)], 8000)
    two = bp.Trace([clause(2000, 1000), clause(4000, 1000, "zh")], 8000)
    result = bp.compare([one, two])["policies"]["shared_fifo"]["all"]
    assert result["complete_start_ms"] == {"n": 3, "p50": 2000, "p95": 4000}


@pytest.mark.parametrize(
    "change",
    [
        {"status": "evicted"},
        {"returned_ms": None},
        {"returned_ms": 5000},
        {"samples": 0},
        {"samples": True},
        {"source": "xx"},
        {"caption": 3},
        {"final_ms": 5, "queued_ms": 5},
        {"started_ms": 99},
        {"queued_ms": 201},
    ],
)
def test_invalid_segments_are_never_scored(tmp_path, change):
    report = trace_report()
    report["voice"]["segments"][1].update(change)
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        bp.Trace.load(path)


def test_cli_rejects_partial_inputs_without_printing_content_or_partial_results(tmp_path, capsys):
    report = trace_report()
    path = tmp_path / "ok.json"
    report["private"] = "must-not-appear"
    path.write_text(json.dumps(report))
    assert bp.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "must-not-appear" not in out and "segments" not in out
    assert json.loads(out)["policies"]["shared_fifo"]["all"]["finals"] == 2
    bad = tmp_path / "must-not-appear.json"
    report["channels"]["en"]["final_callbacks"] += 1
    bad.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="2"):
        bp.main([str(path), str(bad)])
    captured = capsys.readouterr()
    assert not captured.out and "must-not-appear" not in captured.err


def test_synthesis_ceiling_counts_only_first_callbacks_in_each_run_and_direction():
    trace = bp.Trace([clause(0, 1000), clause(5000, 1000), clause(5001, 1000, "zh")], 9000)
    assert bp.compare([trace, trace])["first_pcm_by_5s"] == {"en": 2, "zh": 0}


@pytest.mark.parametrize("case", ["unfinished", "missing", "interleaved", "bad_counts"])
def test_incomplete_or_interleaved_captions_fail_before_scoring(tmp_path, case):
    report = trace_report()
    voice = report["voice"]
    if case == "unfinished":
        report["unfinished_windows"] = 1
    elif case == "missing":
        voice["status"] = {"delivered": 2, "queued": 1}
    elif case == "interleaved":
        voice["segments"][1]["source"] = "zh"
        voice["segments"][2]["source"] = "en"
    else:
        voice["finals"]["en"] = 2
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        bp.Trace.load(path)


@pytest.mark.parametrize("source", ["en", "zh"])
def test_single_voice_preserves_both_caption_channels(tmp_path, source):
    report = trace_report()
    v = report["voice"]
    v["enabled_sources"] = [source]
    v["segments"] = [x for x in v["segments"] if x["source"] == source]
    v["status"] = {"delivered": len(v["segments"])}
    v["finals"] = {lang: int(lang == source) for lang in ("en", "zh")}
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(report))
    scores = bp.compare([bp.Trace.load(path)])["policies"]
    assert scores["shared_fifo"]["all"] == scores["separate_fifo"]["all"]
    assert scores["shared_fifo"]["all"]["complete"] == 1
    silent = "zh" if source == "en" else "en"
    report["channels"][silent]["final_callbacks"] = -1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="字幕回调"):
        bp.Trace.load(path)
    report["channels"][silent]["final_callbacks"] = 1
    report["channels"][source]["final_callbacks"] += 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="定稿"):
        bp.Trace.load(path)


@pytest.mark.parametrize("enabled", [None, [], "en", ["xx"], ["en", "en"], ["en"], ["zh"]])
def test_unknown_or_silent_source_with_audio_is_rejected(tmp_path, enabled):
    report = trace_report()
    report["voice"]["enabled_sources"] = enabled
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        bp.Trace.load(path)


def test_backlog_preserves_clause_order_and_compares_identical_audio():
    rows = [clause(2000, 4000), clause(2500, 2000), clause(3500, 1000, number=2, final=500)]
    rows[0]["started_ms"] = 1000
    rows[1]["started_ms"] = 2400
    rows[2]["started_ms"] = 3000
    report = bp.single_source_backlog(bp.Trace(rows, 4000))
    assert report["audio_s"] == 7
    assert report["first_pcm_to_start_ms"] == {"n": 2, "p50": 2250, "p95": 4500}
    scores = report["scenarios"]
    assert scores["fifo"]["final_to_start_ms"] == {"n": 2, "p50": 4750, "p95": 7500}
    assert scores["no_worker_wait"]["final_to_start_ms"]["p95"] == 6500
    assert scores["instant"]["final_to_start_ms"]["p95"] == 5500
    assert all(s["started_by_5s"] == 1 for s in scores.values())
    assert rows[0]["returned_ms"] == 2000


def test_backlog_rejects_different_sources_and_evicted_audio():
    with pytest.raises(ValueError, match="单方向"):
        bp.single_source_backlog(bp.Trace(trace_report()["voice"]["segments"], 5000))
    rows = [clause(0, 9000), clause(100, 15000), clause(200, 16000)]
    with pytest.raises(ValueError, match="丢段"):
        bp.single_source_backlog(bp.Trace(rows, 5000))


def test_backlog_cli_requires_single_source_and_preserves_report_order(tmp_path, capsys):
    report = trace_report()
    path = tmp_path / "mixed.json"
    path.write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="2"):
        bp.main(["--backlog", str(path)])
    assert "单方向" in capsys.readouterr().err
    paths = []
    for language in ("zh", "en"):
        voice = trace_report()["voice"]
        voice["enabled_sources"] = [language]
        voice["segments"] = [s for s in voice["segments"] if s["source"] == language]
        voice["status"]["delivered"] = len(voice["segments"])
        voice["finals"] = {key: int(key == language) for key in ("zh", "en")}
        report["voice"] = voice
        path = tmp_path / f"{language}.json"
        path.write_text(json.dumps(report))
        paths.append(str(path))
    assert bp.main(["--backlog", *paths]) == 0
    runs = json.loads(capsys.readouterr().out)["runs"]
    assert [run["source"] for run in runs] == ["zh", "en"]


def test_backlog_distinguishes_finish_from_start_and_counts_only_intra_caption_gaps():
    rows = [
        clause(100, 500),
        clause(800, 500),
        clause(1600, 3400),
        clause(12000, 200, number=2, final=7000),
    ]
    report = bp.single_source_backlog(bp.Trace(rows, 12100))
    fifo = report["scenarios"]["fifo"]
    assert fifo["started_by_5s"] == 2
    assert fifo["finished_by_5s"] == 1
    assert fifo["final_to_end_ms"] == {"n": 2, "p50": 5100, "p95": 5200}
    assert fifo["captions_with_gap"] == 1
    assert fifo["within_caption_gap_ms"] == {"n": 2, "p50": 250, "p95": 500}
    assert report["waiting_peak_s"] == 0
    assert report["remaining_s"] == 0.1
    for mode in ("instant", "no_worker_wait"):
        assert report["scenarios"][mode]["captions_with_gap"] == 0
        assert report["scenarios"][mode]["finished_by_5s"] == 2


@pytest.mark.parametrize("samples, timely", [(0, 1), (1, 0)])
def test_backlog_finish_boundary_has_sample_precision(samples, timely):
    rows = [clause(100, 2000), clause(1500, 2900)]
    rows[1]["samples"] += samples
    trace = bp.Trace(rows, 2300)
    report = bp.single_source_backlog(trace)
    fifo = report["scenarios"]["fifo"]
    assert fifo["finished_by_5s"] == timely
    assert fifo["started_by_5s"] == 1
    assert fifo["captions_with_gap"] == 0
    assert report["waiting_peak_s"] == 2.9
    assert report["remaining_s"] == 2.7
    actual = bp.compare([trace])["policies"]["shared_fifo"]["all"]
    assert fifo["final_to_end_ms"] == actual["complete_end_ms"]


def test_backlog_rejects_unfinished_tail_instead_of_scoring_a_shorter_caption():
    rows = [clause(100, 500), clause(300, 500)]
    rows[-1]["returned_ms"] = None
    with pytest.raises(ValueError, match="合成未完成"):
        bp.single_source_backlog(bp.Trace(rows, 400))
