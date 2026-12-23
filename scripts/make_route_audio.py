"""Create a reproducible English ASR stress set from bundled text, never from a mic."""

from __future__ import annotations

import argparse
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import benchmark_local as bench
from scripts.replay_game_audio import mix

CORPUS = bench.CORPUS.with_name("english_routes.jsonl")
VOICES = ("slt", "awb")


def background(size: int, seed: int) -> bytes:
    """Synthetic changing chord plus three decaying noise bursts, not a game recording."""
    rng = np.random.default_rng(seed)
    t = np.arange(size) / 16000
    chord = np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 440 * t)
    bed = chord * (0.45 + 0.25 * np.cos(2 * np.pi * 3 * t))
    for fraction in (0.14, 0.48, 0.78):
        start = int(size * fraction)
        bed[start:] += 4 * rng.standard_normal(size - start) * np.exp(-32 * t[: size - start])
    return np.clip(1800 * bed, -32768, 32767).astype("<i2").tobytes()


def generate(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    rows = bench.lines("en", CORPUS)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for voice in VOICES:
            clean, noisy = root / voice, root / (voice + "-mixed")
            clean.mkdir()
            noisy.mkdir()
            for index, row in enumerate(rows):
                (work / "line.txt").write_text(row.text, encoding="utf-8")
                pcm = subprocess.check_output(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"flite=textfile=line.txt:voice={voice}",
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-f",
                        "s16le",
                        "-",
                    ],
                    cwd=work,
                    timeout=15,
                )
                mixed = mix(pcm, background(len(pcm) // 2, index), 5)
                for dest, data in ((clean, pcm), (noisy, mixed)):
                    with wave.open(str(dest / f"{row.id}.wav"), "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                        wav.writeframes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
