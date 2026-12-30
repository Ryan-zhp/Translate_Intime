"""Fixed, locally supplied ESC-10 negatives for the offline benchmarks."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from scripts import benchmark_local as bench
from src.utils.file_integrity import matches_sha256

MANIFEST = bench.CORPUS.with_name("esc10_noise.json")


def pcm16(x: np.ndarray) -> bytes:
    # Scale the entire mix together if necessary, never clip one component.
    peak = float(np.max(np.abs(x)))
    return np.rint(x * (32767 / max(32767, peak))).astype("<i2").tobytes()


def load_noise(path: Path, digest: str) -> np.ndarray:
    if not matches_sha256(path, digest, cache=False):
        raise ValueError(f"环境录音校验失败：{path.name}")
    with wave.open(str(path), "rb") as wav:
        if wav.getparams()[:4] != (1, 2, 44100, 220500):
            raise ValueError("需要 ESC-10 原始 WAV")
        raw = np.frombuffer(wav.readframes(220500), dtype="<i2")
    return resample_poly(raw.astype(np.float64), 160, 441)


def background_samples(root: Path, lang: str) -> list[bench.Sample]:
    samples = []
    for clip in json.loads(MANIFEST.read_text(encoding="utf-8"))["clips"]:
        path = root / clip["file"]
        noise = load_noise(path, clip["sha256"])
        for label, scale in (("original", 1.0), ("quiet", 10 ** (-30 / 20))):
            line = bench.Line(id=f"{path.stem}_{label}", lang=lang, text="-")
            samples.append(bench.Sample(line, pcm16(noise * scale)))
    return samples
