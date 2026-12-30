"""Offline fixtures only; no external clips or weights needed."""

import hashlib
import json
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import benchmark_noise as noise
from src.core.speech_gate import GateResult


@pytest.mark.parametrize("snr", [0, 10])
def test_paired_mix_matches_full_clip_snr_and_tiles_shorter_background(snr):
    speech = np.array([1200, -1200] * 400, dtype="<i2")
    background = np.array([-3, 2, 0, 1], dtype=np.float64)
    mixed = noise.mix(speech.tobytes(), background, snr)
    assert mixed == noise.mix(speech.tobytes(), background, snr)
    residual = np.frombuffer(mixed, dtype="<i2").astype(float) - speech
    assert 20 * np.log10(noise.rms(speech) / noise.rms(residual)) == pytest.approx(snr, abs=0.01)
    assert np.array_equal(residual[:4], residual[-4:])


def test_mix_scales_together_without_wrap_and_rejects_silence():
    full = np.array([32767, -32767], dtype="<i2")
    assert noise.mix(full.tobytes(), full, 0) == full.tobytes()
    for pcm, bg in [(bytes(4), full), (full.tobytes(), np.zeros(2))]:
        with pytest.raises(ValueError, match="静音"):
            noise.mix(pcm, bg, 0)


def test_noise_manifest_provenance_and_tampered_file(tmp_path):
    clips = json.loads(noise.MANIFEST.read_text())["clips"]
    assert len({c["source"] for c in clips}) == len(clips) == 14
    assert all(c["author"] and c["license"] in ("CC0", "CC-BY") for c in clips)
    path = tmp_path / clips[0]["file"]
    path.write_bytes(b"bad wav")
    with pytest.raises(ValueError, match="校验"):
        noise.load_noise(path, clips[0]["sha256"])


def test_gate_keeps_preroll_and_rejects_backend_fallback():
    gate = Mock(backend="silero")
    gate.process.side_effect = [GateResult(True, True, b"pre")] + [GateResult(False)] * 75
    pcm = bytes(noise.rt.FRAME)
    assert noise.gated(pcm, gate) == b"pre" + pcm
    gate.backend = "rms"
    gate.process.side_effect = None
    with pytest.raises(RuntimeError, match="回退"):
        noise.gated(pcm, gate)


def test_score_counts_new_noise_text_without_fabricating_wer_and_includes_gate_misses():
    score = noise.Score()
    score.observe("en", "", bytes(512), "", "spurious", 2)
    assert score.added == score.boosted == 1 and score.units == score.on_errors == 0
    score.observe("en", "two words", b"", "", "", 1)
    assert score.no_pcm == 1 and score.units == score.off_errors == score.on_errors == 2


def test_ablations_use_identical_pcm_and_restore_gain_even_on_failure():
    line = noise.bench.Line(id="x", lang="en", text="example")
    signal = np.repeat([0, 120, 0, -120] * 4, 512).astype("<i2").tobytes()
    recorded = []
    original = noise.sherpa_asr._quiet_speech_gain

    def infer(item):
        recorded.append(hashlib.sha256(item.pcm).hexdigest())
        level = np.frombuffer(item.pcm, "<i2").astype(np.float32) / 32768
        return "boosted" if noise.sherpa_asr._quiet_speech_gain(level) > 1 else "raw"

    runner = Mock(infer=infer)
    sample = noise.bench.Sample(line, signal)
    off, on, gain = noise.compare(runner, sample)
    assert (off, on) == ("raw", "boosted") and gain > 1 and recorded[0] == recorded[1]
    runner.infer = Mock(side_effect=RuntimeError)
    with pytest.raises(RuntimeError):
        noise.compare(runner, sample)
    assert noise.sherpa_asr._quiet_speech_gain is original
    assert noise.compare(runner, noise.bench.Sample(line)) == ("", "", 1.0)


def test_noise_grid_keeps_same_background_and_counts_all_utterances():
    line = noise.bench.Line(id="speech", lang="zh", text="向左转")
    sample = noise.bench.Sample(line, np.array([100, -100] * 32, "<i2").tobytes())
    bank = {"a.wav": np.arange(3.0), "b.wav": np.arange(8.0)}
    grid = list(noise.cases("zh", [sample] * 3, bank))
    assert len(grid) == 4 + 3 * 3
    assert [name for condition, name, _ in grid if condition == "snr0"] == [
        "a.wav",
        "b.wav",
        "a.wav",
    ]
    assert [name for condition, name, _ in grid if condition == "snr10"] == [
        "a.wav",
        "b.wav",
        "a.wav",
    ]
    assert all(item == sample for condition, _, item in grid if condition == "clean")
    score = noise.Score()
    assert score.observe("zh", line.text, sample.pcm, "", "左转", 2) == {
        "units": 3,
        "off_errors": 3,
        "on_errors": 1,
    }
    assert score.observe("zh", "", sample.pcm, "误报", "", 1) == {}
    assert score.lost == score.added == 1
