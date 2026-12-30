"""Local TTS benchmarking must not need a model or produce playable artifacts in tests."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import benchmark_local_tts as tts
from src.models.config import AppConfigModel


def test_only_complete_nonzero_pcm_counts_towards_rtf(monkeypatch):
    runner = Mock()
    runner.infer.side_effect = [None, b"", b"x", b"\0\0", b"\x01\0" * 8000, b"\x02\0" * 16000]
    clock = Mock(
        perf_counter=Mock(side_effect=[0, 9] * 4 + [9, 9.25, 10, 10.5]), process_time=lambda: 0
    )
    monkeypatch.setattr(tts, "time", clock)
    result = tts.measure(runner, [Mock()] * 6)
    assert result["attempted"] == 6
    assert result["failures"] == {"empty": 2, "malformed": 1, "silent": 1}
    assert result["latency_ms"] == {"n": 2, "p50": 375, "p95": 500}
    assert result["audio_s"] == 1.5
    assert result["rtf"] == 0.5


def test_all_failed_not_reported_as_fast_audio():
    result = tts.measure(Mock(infer=lambda sample: None), [Mock()])
    assert result["rtf"] is None
    assert result["latency_ms"] == {"n": 0, "p50": None, "p95": None}


@pytest.mark.parametrize("reverse", [False, True])
def test_first_request_is_separate_and_no_audio_or_text_is_exported(monkeypatch, reverse):
    rows = tts.bench.lines("zh", tts.bench.CORPUS)
    runner = Mock()
    runner.loading.return_value = False
    runner.infer.side_effect = [None] + [b"private!"] * len(rows)
    monkeypatch.setattr(tts, "verify_files", lambda model: "signature")
    monkeypatch.setattr(tts, "backend", lambda config: runner)
    report = tts.run("melo", "zh", reverse=reverse)
    assert report["first"]["failures"] == {"empty": 1}
    assert report["warm"]["latency_ms"]["n"] == len(rows)
    assert [c.args[0].line for c in runner.infer.call_args_list] == rows[:1] + (
        rows[::-1] if reverse else rows
    )
    data = json.dumps(report, ensure_ascii=False)
    assert "private" not in data and rows[0].text not in data
    runner.stop.assert_called_once()


def test_load_failure_stops_without_inference(monkeypatch):
    runner = Mock()
    runner.loading.return_value = runner.ready.return_value = False
    monkeypatch.setattr(tts, "verify_files", lambda model: "signature")
    monkeypatch.setattr(tts, "backend", lambda config: runner)
    with pytest.raises(ValueError, match="加载失败"):
        tts.run("kokoro", "en")
    runner.stop.assert_called_once()
    runner.infer.assert_not_called()


def test_melo_lexicon_changes_invalidate_unpacked_model(monkeypatch, tmp_path):
    lexicon = tmp_path / "lexicon.txt"
    lexicon.write_bytes(b"a")
    monkeypatch.setattr(tts.sherpa_tts, "melo_model_ready", lambda: True)
    monkeypatch.setattr(tts.sherpa_tts, "melo_model_dir", lambda: tmp_path)
    monkeypatch.setattr(tts, "_MELO_TREE", tts.tree_digest(tmp_path))
    assert tts.verify_files("melo") == tts._MELO_TREE
    lexicon.write_bytes(b"b")
    with pytest.raises(ValueError, match="未下载"):
        tts.verify_files("melo")


def test_kokoro_verifies_both_languages_and_allowed_revisions(monkeypatch, tmp_path):
    sha = hashlib.sha256(b"real").hexdigest()
    monkeypatch.setattr(tts.kokoro_tts, "kokoro_cache_root", lambda: tmp_path)
    monkeypatch.setattr(tts.kokoro_tts, "_FILE_SHA256", {"en": sha, "zh": ("other", sha)})
    (tmp_path / "en").write_bytes(b"real")
    for invalid in [None, b"fake"]:
        if invalid:
            (tmp_path / "zh").write_bytes(invalid)
        with pytest.raises(ValueError, match="未下载"):
            tts.verify_files("kokoro")
    (tmp_path / "zh").write_bytes(b"real")
    assert tts.verify_files("kokoro")


def test_no_online_or_substitute_voice(monkeypatch):
    cfg = AppConfigModel(economy_tts_backend="kokoro", device_preference="cpu")
    build = Mock(return_value=tts.sherpa_tts.MeloSherpaTts())
    monkeypatch.setattr(tts, "build_tts", build)
    monkeypatch.setattr(tts.offline, "enabled", lambda: False)
    with pytest.raises(ValueError, match="离线"):
        tts.backend(cfg)
    build.assert_not_called()
    monkeypatch.setattr(tts.offline, "enabled", lambda: True)
    with pytest.raises(ValueError, match="回退"):
        tts.backend(cfg)


def test_cpu_verification_checks_both_sessions(monkeypatch):
    cfg = AppConfigModel(economy_tts_backend="kokoro", device_preference="cpu")
    voice = tts.kokoro_tts.KokoroOnnxTts(auto_download=False)
    voice._ready = True
    monkeypatch.setattr(tts, "build_tts", lambda config: voice)
    monkeypatch.setattr(tts.offline, "enabled", lambda: True)
    runner = tts.backend(cfg)
    assert not runner.ready()
    voice._zh_ready = True
    voice._kokoro_en = SimpleNamespace(sess=Mock(get_providers=lambda: ["CPUExecutionProvider"]))
    voice._kokoro_zh = SimpleNamespace(sess=Mock(get_providers=lambda: ["CUDAExecutionProvider"]))
    assert not runner.ready()
    voice._kokoro_zh = voice._kokoro_en
    assert runner.ready()


def test_cli_stdout_json_and_failure_status(monkeypatch, capsys):
    def run(*args, **kwargs):
        print("library warning")
        return {"first": {"failures": {"empty": 1}}, "warm": {"failures": {}}}

    monkeypatch.setattr(tts, "run", run)
    monkeypatch.setattr(tts, "offline", Mock())
    monkeypatch.setattr(tts, "logger", Mock())
    assert tts.main(["kokoro", "--lang", "zh"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["first"]["failures"] == {"empty": 1}
    assert "library warning" in captured.err
