"""Validate both the offline replay and the independent scorer's failure paths."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_game_quality import CORPUS, frame_stats, load_cases, load_outputs, score


def run_cli(*args, tmp_path):
    return subprocess.run(
        [sys.executable, "-m", "scripts.check_game_quality", *map(str, args)],
        cwd=Path(__file__).resolve().parents[2],
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "PYTHONIOENCODING": "utf-8",
            "SOUNDFERRY_RESOURCE_DIR": str(tmp_path),
        },
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=60,
    )


def test_whole_corpus_scripted_asr_and_echo_mt(tmp_path):
    run = run_cli(tmp_path=tmp_path)
    assert run.returncode == 0, (run.stdout, run.stderr)
    result = json.loads(run.stdout)
    assert result["mode"] == "scripted-asr/echo-mt" and result["frame_time"] is None
    data = result["quality"]
    assert data["passed"] == data["cases"] >= 36
    assert 0 < result["mt_calls"] < data["expected"]
    assert data["missing"] == data["extra"] == 0 and data["expected"] >= 42
    assert data["terms_hit"] == data["terms_total"] >= 47
    assert all(hits == total > 0 for hits, total in data["category_pass_total"].values())


def test_no_model_is_not_reported_as_a_pass(tmp_path):
    run = run_cli("--nllb", tmp_path=tmp_path)
    assert run.returncode == 2 and "NLLB" in run.stderr and not run.stdout
    assert not (tmp_path / "nllb").exists()


def test_missing_misordered_extra_and_negated_outputs_are_scored_per_occurrence():
    cases = {c.id: c for c in load_cases(CORPUS)}
    results = {
        "cs-repeat": ["Rotate!", "..."],
        "cs-feed": ["Feed"],
        "cs-count": ["1 中门，2 B包点"],
        "cs-time": ["B Site 12.5"],
        "cs-ct": ["CT方方", "CT方"],
        "cs-armor": ["Nobody has armor"],
    }
    selected = [cases[key] for key in results] + [cases["cs-mid"]]
    stats = score(selected, results)
    assert stats["expected"] == 9 and stats["missing"] == 3 and stats["extra"] == 1
    assert stats["passed"] == 0
    assert stats["failed"]["cs-feed"] == ["negation"]
    assert stats["failed"]["cs-armor"] == ["negation"]
    assert stats["failed"]["cs-time"] == stats["failed"]["cs-count"] == ["digits"]
    assert stats["failed"]["cs-ct"] == ["extra", "forbidden"]
    assert stats["terms_hit"] == 7 and stats["terms_total"] == 10
    with pytest.raises(ValueError, match="未知"):
        score(selected, {"unknown": []})


def test_external_baseline_and_paired_frame_time_no_raw_text_in_report(tmp_path):
    corpus = tmp_path / "one.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "id": "call",
                "game": "CS2",
                "lang": "zh",
                "text": "别送",
                "terms": ["Feed"],
                "negative": "don't",
            }
        ),
        encoding="utf-8",
    )
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    before.write_text('{"call":[]}', encoding="utf-8")
    after.write_text(json.dumps({"call": ["Don't Feed private-text"]}), encoding="utf-8")
    baseline = tmp_path / "frame-before"
    current = tmp_path / "frame-after"
    baseline.write_text("10\n" * 19 + "50\n", encoding="utf-8")
    current.write_text("12\n" * 20, encoding="utf-8")
    run = run_cli(
        "--corpus",
        corpus,
        "--results",
        after,
        "--baseline",
        before,
        "--frames",
        baseline,
        current,
        tmp_path=tmp_path,
    )
    assert run.returncode == 0 and "private-text" not in run.stdout + run.stderr
    data = json.loads(run.stdout)
    assert data["quality"]["passed"] == 1 and data["baseline"]["missing"] == 1
    assert data["frame_time"]["before"]["p99_ms"] == 50
    assert data["frame_time"]["p95_delta_ms"] == 2
    assert run_cli("--corpus", corpus, "--results", before, tmp_path=tmp_path).returncode == 1


@pytest.mark.parametrize("bad", ["", "-1", "0", "nan", "inf", "1\nbad"])
def test_invalid_frame_time_is_not_zero_or_filtered(tmp_path, bad):
    path = tmp_path / "frames"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        frame_stats(path)


def test_invalid_corpus_and_results_rejected(tmp_path):
    path = tmp_path / "invalid"
    rows = CORPUS.read_text(encoding="utf-8").splitlines()
    for data in ("", rows[0] + "\n" + rows[0], next(row for row in rows if '"overlap"' in row)):
        path.write_text(data, encoding="utf-8")
        with pytest.raises(ValueError):
            load_cases(path)
    path.write_text('{"id":"not an array"}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_outputs(path)
    path.write_text('{"id":["one"],"id":["two"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_outputs(path)
