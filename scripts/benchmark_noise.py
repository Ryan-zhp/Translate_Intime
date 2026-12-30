"""Paired, offline SenseVoice gain ablation before/after Silero (not a timing test)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import benchmark_local as bench
from scripts import benchmark_realtime as rt
from scripts.esc10 import MANIFEST, load_noise, pcm16
from src.core.silero_vad import SILERO_VAD_SHA256, default_model_path
from src.core.speech_gate import SpeechGate
from src.engines.pipeline import sherpa_asr
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.logger import logger


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def mix(pcm: bytes, noise: np.ndarray, snr_db: int) -> bytes:
    speech = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    if not noise.size or not speech.size:
        raise ValueError("输入为空")
    background = np.resize(noise, speech.size)
    signal, floor = rms(speech), rms(background)
    if not signal or not floor:
        raise ValueError("静音不能配比信噪比")
    return pcm16(speech + background * (signal / floor * 10 ** (-snr_db / 20)))


def gated(pcm: bytes, gate: SpeechGate) -> bytes:
    """Concatenate only forwarded PCM, including preroll, for one offline decode."""
    out = bytearray()
    for offset in range(0, len(pcm) + 3000 * 32, rt.FRAME):
        frame = pcm[offset : offset + rt.FRAME].ljust(rt.FRAME, b"\0")
        result = gate.process(frame)
        if gate.backend != "silero":
            raise RuntimeError("Silero 回退")
        if result.passed:
            out.extend(result.preroll)
            out.extend(frame)
    return bytes(out)


@dataclass
class Score:
    count: int = 0
    no_pcm: int = 0
    boosted: int = 0
    units: int = 0
    off_errors: int = 0
    on_errors: int = 0
    off_nonempty: int = 0
    on_nonempty: int = 0
    added: int = 0
    lost: int = 0

    def observe(
        self, lang: str, reference: str, pcm: bytes, off: str, on: str, gain: float
    ) -> dict[str, int]:
        self.count += 1
        self.no_pcm += not pcm
        self.boosted += gain > 1
        self.off_nonempty += bool(off)
        self.on_nonempty += bool(on)
        self.added += bool(on and not off)
        self.lost += bool(off and not on)
        if not reference:
            return {}
        ref = bench.units(reference, lang)
        before = bench.edits(ref, bench.units(off, lang))
        after = bench.edits(ref, bench.units(on, lang))
        self.units += len(ref)
        self.off_errors += before
        self.on_errors += after
        return {"units": len(ref), "off_errors": before, "on_errors": after}


def cases(
    lang: str, items: list[bench.Sample], noises: dict[str, np.ndarray]
) -> Iterator[tuple[str, str, bench.Sample]]:
    for name, noise in noises.items():
        # Never use the placeholder as reference for a negative example.
        label = bench.Line.model_validate({"id": Path(name).stem, "lang": lang, "text": "-"})
        yield "noise", name, bench.Sample(label, pcm16(noise))
        yield "quiet_noise", name, bench.Sample(label, pcm16(noise * 10 ** (-30 / 20)))
    for i, item in enumerate(items):
        name = list(noises)[i % len(noises)]
        yield "clean", "", item
        for snr in (10, 0):
            yield f"snr{snr}", name, bench.Sample(item.line, mix(item.pcm, noises[name], snr))


def compare(runner: bench.Runner[str], sample: bench.Sample) -> tuple[str, str, float]:
    if not sample.pcm:
        return "", "", 1.0
    gain = sherpa_asr._quiet_speech_gain(
        np.frombuffer(sample.pcm, "<i2").astype(np.float32) / 32768
    )
    # Only this single-threaded benchmark process disables compensation. No config writes.
    with patch.object(sherpa_asr, "_quiet_speech_gain", lambda _: 1.0):
        off = runner.infer(sample) or ""
    on = runner.infer(sample) or ""
    return off, on, gain


def run(args: argparse.Namespace) -> dict[str, object]:
    if not matches_sha256(args.model, SILERO_VAD_SHA256, cache=False):
        raise ValueError("Silero 校验失败")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    noises = {c["file"]: load_noise(args.noise / c["file"], c["sha256"]) for c in manifest["clips"]}
    groups: dict[str, Score] = {}
    inputs = []
    cfg = AppConfigModel.model_validate(rt.tuning(args, rt.VAD_TIMINGS))
    runner = bench.backend("sensevoice")
    try:
        runner.start()
        deadline = time.monotonic() + 120
        while runner.loading() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not runner.ready():
            raise RuntimeError("SenseVoice 加载失败")
        for direction, lang in rt.LANG.items():
            items = bench.samples("sensevoice", args.audio, lang, args.corpus)
            for condition, name, item in cases(lang, items, noises):
                reference = "" if condition.endswith("noise") else item.line.text
                # Independent Silero state per clip. Both gain settings see the same bytes.
                sent = gated(item.pcm, rt.gate_for(direction, args.model, cfg))
                for route, pcm in (("direct", item.pcm), ("silero", sent)):
                    key = f"{lang}/{condition}/{route}"
                    off, on, gain = compare(runner, bench.Sample(item.line, pcm))
                    scores = groups.setdefault(key, Score()).observe(
                        lang, reference, pcm, off, on, gain
                    )
                    inputs.append(
                        {
                            **scores,
                            "group": key,
                            "id": item.line.id,
                            "noise": name,
                            "sha256": hashlib.sha256(pcm).hexdigest(),
                            "ms": len(pcm) / 32,
                            "rms_pcm16": round(rms(np.frombuffer(pcm, "<i2")), 3) if pcm else None,
                            "gain": round(gain, 4),
                            "off": bool(off),
                            "on": bool(on),
                        }
                    )
    finally:
        runner.stop()
    return {
        "revision": manifest["revision"],
        "vad_sensitivity": cfg.vad_sensitivity,
        "game_vad": rt.game_policy(cfg),
        "timings_ms": {key: getattr(cfg, key) for key in rt.VAD_TIMINGS},
        "groups": {k: asdict(v) for k, v in groups.items()},
        "inputs": inputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("audio", "corpus", "noise"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=default_model_path())
    rt.add_tuning_options(parser, rt.VAD_TIMINGS)
    args = parser.parse_args()
    offline.enable()
    logger.remove()
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
