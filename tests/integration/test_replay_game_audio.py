"""No network, device, recordings, or model weights required."""

import json
import wave
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import replay_game_audio as game
from scripts.benchmark_local import Line, Sample


def _models():
    asr = Mock(configured=True, warming_up=False)
    asr.recognize.return_value = "Private source."
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "私有译文"
    return asr, mt


def _sample():
    return Sample(
        Line(id="a1", lang="en", text="Private source.", checks=["私有"]), b"\x00\x04" * 3200
    )


def test_snr_loop_peak_and_silence():
    speech = np.array([1000, 1000, -1000, -1000] * 4, dtype="<i2")
    background = np.array([300, -300], dtype="<i2").tobytes()
    mixed = game.mix(speech.tobytes(), background, 6)
    assert mixed == game.mix(speech.tobytes(), background, 6)
    residual = np.frombuffer(mixed, dtype="<i2").astype(float) - speech
    assert 20 * np.log10(1000 / np.sqrt(np.mean(residual**2))) == pytest.approx(6, abs=0.02)
    assert (
        np.frombuffer(game.mix(b"\xff\x7f" * 4, background, 0), dtype="<i2").tolist()
        == [32767, 0] * 2
    )
    for bad in (float("inf"), float("nan"), -31, 61):
        with pytest.raises(ValueError):
            game.mix(speech.tobytes(), background, bad)
    with pytest.raises(ValueError, match="静音"):
        game.mix(speech.tobytes(), bytes(4), 5)


def test_paired_replay_preserves_failures_and_background_false_positives():
    asr, mt = _models()
    asr.recognize.side_effect = ["Private source.", None, "false alarm"]
    sample = _sample()
    groups = game.run([sample], asr, mt, b"\x20\x00" * 1600, 5)
    original, mixed, negative = [rows[0] for rows in groups.values()]
    assert original.passed and original.finals == 1 and original.chunks == 1
    assert 0 <= original.first_source_ms <= original.first_final_ms == original.last_final_ms
    assert original.pcm_sha256 != mixed.pcm_sha256
    assert not mixed.passed and mixed.first_source_ms is None and mixed.last_final_ms is None
    assert not negative.passed and negative.finals == 1
    assert asr.recognize.call_args_list[0].args == (sample.pcm,)
    mt.translate.assert_any_call("Private source.", source_lang="en", target_lang="zh")
    for model in (asr, mt):
        model.start.assert_called_once()
        model.stop.assert_called_once()


def test_negative_rejects_even_untranslated_source_and_allows_silence():
    asr, mt = _models()
    mt.translate.return_value = None
    assert not game.replay(bytes(640), "zh", None, asr, mt).passed
    asr.recognize.return_value = None
    assert game.replay(bytes(640), "zh", None, asr, mt).passed


def test_replay_uses_engine_chunk_cap_and_flushes_tail():
    asr, mt = _models()
    asr.recognize.side_effect = ["Private", "source.", "Private source."]
    row = game.replay(b"\x00\x04" * 132000, "en", _sample().line, asr, mt)
    assert row.audio_ms == 8250 and row.chunks == 2 and row.passed
    assert asr.recognize.call_count == 3
    assert len(asr.recognize.call_args_list[0].args[0]) == 8 * 32000
    assert len(asr.recognize.call_args_list[1].args[0]) > 250 * 32


def test_replay_loader_failure_stops_both_models():
    asr, mt = _models()
    mt.configured = False
    with pytest.raises(RuntimeError, match="未就绪"):
        game.run([_sample()], asr, mt, None, 5)
    asr.recognize.assert_not_called()
    mt.stop.assert_called_once()
    asr.stop.assert_called_once()


def test_cli_does_not_export_text_or_paths(tmp_path, monkeypatch, capsys):
    asr, mt = _models()
    asr.start.side_effect = lambda: print("Private backend diagnostics")
    monkeypatch.setattr(game.offline, "enable", Mock())
    monkeypatch.setattr(game, "logger", Mock())
    monkeypatch.setattr(game.bench, "verified_asr", lambda _: asr)
    monkeypatch.setattr(game.bench, "verified_mt", lambda _: mt)
    sample = _sample()
    corpus = tmp_path / "private.jsonl"
    corpus.write_text(sample.line.model_dump_json(), encoding="utf-8")
    with wave.open(str(tmp_path / "a1.wav"), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes(sample.pcm)
    args = [
        "--corpus",
        str(corpus),
        "--audio",
        str(tmp_path),
        "--asr",
        "sensevoice",
        "--mt",
        "nllb",
    ]
    assert game.main(args) == 0
    output = capsys.readouterr().out
    assert "Private" not in output and "私有" not in output and str(tmp_path) not in output
    assert json.loads(output)["groups"]["original"]["passed"] == 1
    asr.recognize.return_value = None
    assert game.main(args) == 1
    corpus.write_text("private invalid row", encoding="utf-8")
    assert game.main(args) == 2
    assert "private" not in capsys.readouterr().err
