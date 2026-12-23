"""Compare game speech gates on the same WAVs, without loading ASR, MT or devices."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from scripts.benchmark_local import CORPUS, lines, read_pcm
from scripts.replay_game_audio import mix
from src.core.silero_vad import SILERO_VAD_SHA256, SileroVadEngine, default_model_path
from src.core.speech_gate import SpeechGate
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.logger import logger


def measure_gate(pcm: bytes, model: SileroVadEngine | None, config: AppConfigModel) -> int:
    """Count bytes actually forwarded, including onset, pre-roll and hangover."""
    if model is not None:
        model.reset()
    backend = "silero" if model is not None else "rms"
    gate = SpeechGate(
        profile="game",
        backend=backend,
        silero_engine=model,
        sensitivity=config.vad_sensitivity,
        open_ms=config.vad_open_ms,
        hangover_ms=config.vad_hangover_ms,
        preroll_ms=config.vad_preroll_ms,
    )
    data = pcm + bytes(32000)
    sent = 0
    for offset in range(0, len(data), 1280):
        frame = data[offset : offset + 1280]
        result = gate.process(frame)
        if gate.backend != backend:
            raise RuntimeError("检测器发生回退")
        if result.passed:
            sent += len(frame) + len(result.preroll)
    return sent


def compare(
    clips: list[bytes], model: SileroVadEngine, background: bytes | None = None
) -> dict[str, object]:
    config = AppConfigModel()
    noise = np.random.default_rng(44).integers(-2500, 2500, 16000, dtype="<i2").tobytes()
    tone = (np.sin(np.arange(64000) * 440 * 2 * np.pi / 16000) * 9000).astype("<i2").tobytes()
    groups = {
        "original": clips,
        "mixed_5db": [
            mix(clip, background if background is not None else noise, 5) for clip in clips
        ],
        "noise": [noise * 4],
        "tone": [tone],
        "impulse": [bytes(32000) + noise[:640] + bytes(32000)],
    }
    if background is not None:
        groups["background_only"] = [background]
    report: dict[str, object] = {}
    for name, group in groups.items():
        summary: dict[str, object] = {
            "count": len(group),
            "sha256": hashlib.sha256(
                b"".join(hashlib.sha256(x).digest() for x in group)
            ).hexdigest(),
        }
        for backend, detector in [("rms", None), ("silero", model)]:
            sizes = [measure_gate(clip, detector, config) for clip in group]
            summary[backend] = {
                "opened": sum(size > 0 for size in sizes),
                "sent_ms": round(sum(sizes) / 32, 1),
            }
        report[name] = summary
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--model", type=Path, default=default_model_path())
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()
    try:
        if not matches_sha256(args.model, SILERO_VAD_SHA256, cache=False):
            raise ValueError("模型未通过校验")
        clips = [read_pcm(args.audio / f"{row.id}.wav") for row in lines("both", args.corpus)]
        background = read_pcm(args.background) if args.background else None
        model = SileroVadEngine(args.model)
        model._load_background()  # Synchronous in this dedicated CLI, never in the capture thread.
        if not model.is_available():
            raise RuntimeError("Silero 未就绪")
        report = compare(clips, model, background)
    except (OSError, EOFError, wave.Error, ValueError, RuntimeError, ImportError) as exc:
        print(
            f"评测失败（{type(exc).__name__}）：请检查 Silero 权重、语料、音频和运行库。未下载或替换模型。",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
