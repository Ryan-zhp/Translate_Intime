"""Paired checks must not conflate missing audio, ASR errors and MT misses."""

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import benchmark_local as bench
from scripts import diagnose_local as diag


def sample(text, pcm=b"private pcm"):
    return bench.Sample(bench.Line(id="private", lang="en", text=text, checks=["命中"]), pcm)


def test_pairs_are_exhaustive_and_identical_inputs_share_inference():
    mt = Mock()
    mt.infer.side_effect = lambda item: {"private": "命中", "bad": "漏掉"}.get(item.line.text)
    report = diag.compare(
        [
            (sample("private"), "private"),
            (sample("private"), "bad"),
            (sample("bad"), "private"),
            (sample("bad"), "bad"),
        ],
        mt,
    )
    assert mt.infer.call_count == 2
    assert report["windows"] == 4 and report["changed_asr"] == 2
    assert all(report[k] == 1 for k in ("both_pass", "reference_only", "audio_only", "neither"))
    assert "private" not in str(report) and "命中" not in str(report)


def test_missing_stages_and_partial_translation_do_not_disappear():
    mt = Mock()
    mt.infer.side_effect = lambda item: "命中" if item.line.text.startswith("known") else None
    report = diag.compare(
        [
            (sample("known", b""), ""),
            (sample("known"), ""),
            (sample("unknown"), "known phrase. missing part."),
        ],
        mt,
    )
    assert report["gate_closed"] == report["empty_asr"] == 1
    assert report["empty_reference_mt"] == report["empty_audio_mt"] == 1
    assert report["reference_only"] == 2 and report["neither"] == 1


def test_gate_preserves_preroll_rejects_split_and_fallback():
    gate = Mock(backend="silero", is_open=False)

    def process(frame):
        return SimpleNamespace(passed=any(frame), opened_now=any(frame), preroll=b"lead")

    gate.process.side_effect = process
    assert diag.gated(gate, b"a", diag.FRAME) == b"lead" + b"a".ljust(diag.FRAME, b"\0")
    assert gate.process.call_count == 76
    assert not diag.gated(gate, bytes(1280), 1280)
    with pytest.raises(ValueError):
        diag.gated(gate, b"a" * 2560, 2560)
    with pytest.raises(ValueError):
        diag.gated(gate, bytes(256000), 256000)
    gate.backend = "rms"
    with pytest.raises(RuntimeError):
        diag.gated(gate, bytes(1280), 1280)


def test_refuse_unpaired_or_blank_references_before_loading(monkeypatch):
    args = Namespace(model=None, asr="x-asr", audio=None, lang="both", corpus=None)
    monkeypatch.setattr(diag, "matches_sha256", lambda *a, **kw: True)
    unannotated = bench.Sample(bench.Line(id="plain", lang="en", text="private"))
    for row in (sample("private"), sample("  "), unannotated):
        monkeypatch.setattr(bench, "samples", Mock(return_value=[row]))
        with pytest.raises(ValueError):
            diag.run(args)


def test_failed_start_releases_backend(monkeypatch):
    runner = Mock()
    runner.loading.return_value = runner.ready.return_value = False
    monkeypatch.setattr(bench, "backend", lambda _: runner)
    with pytest.raises(RuntimeError), diag.loaded("x-asr"):
        pytest.fail("must not infer")
    runner.stop.assert_called_once()


def test_diagnostic_error_does_not_print_input(monkeypatch, capsys):
    monkeypatch.setattr(diag, "offline", Mock())
    monkeypatch.setattr(diag, "logger", Mock())
    monkeypatch.setattr(diag, "run", Mock(side_effect=ValueError("private text")))
    assert diag.main(["--audio", "private-path"]) == 2
    diag.offline.enable.assert_called_once()
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err
