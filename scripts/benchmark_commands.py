"""Offline SenseVoice short-word regression on Google mini Speech Commands (CC BY 4.0)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import wave
import zipfile
from bisect import bisect_right
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path

import numpy as np

from scripts import benchmark_local as bench
from scripts.benchmark_noise import mix
from scripts.esc10 import MANIFEST, load_noise, pcm16
from scripts.replay_coverage import percentiles
from src.utils import offline
from src.utils.logger import logger

ARCHIVE_SHA256 = "49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0"
WORDS = ("down", "go", "left", "no", "right", "stop", "up", "yes")


def select(names: Iterable[str], per_split: int = 20) -> list[tuple[str, str, str]]:
    """Globally unique speakers, deterministic even if ZIP entries are reordered."""
    candidates = sorted(names, key=lambda name: hashlib.sha256(name.encode()).digest())
    speakers: set[str] = set()
    selected = []
    for split in ("dev", "holdout", "confirm"):
        for word in WORDS:
            count = 0
            for name in candidates:
                match = re.fullmatch(
                    rf"mini_speech_commands/{word}/([a-f0-9]+)_nohash_\d+\.wav", name
                )
                if not match or match[1] in speakers:
                    continue
                speakers.add(match[1])
                selected.append((split, word, name))
                count += 1
                if count == per_split:
                    break
            if count != per_split:
                raise ValueError(f"Not enough distinct speakers: {word}")
    return selected


def read_pcm(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getparams()[:3] != (1, 2, 16000) or not 0 < wav.getnframes() <= 16000:
            raise ValueError("Expected mono PCM16 at 16 kHz, up to one second")
        pcm = wav.readframes(wav.getnframes())
        if len(pcm) != wav.getnframes() * 2:
            raise ValueError("Truncated WAV")
        return pcm


def peak_window(noise: np.ndarray, size: int) -> np.ndarray:
    """Some ESC clips start with silence. Center on their strongest sample."""
    if not 0 < size <= noise.size:
        raise ValueError("Invalid noise window")
    start = min(max(0, int(np.argmax(np.abs(noise))) - size // 2), noise.size - size)
    return noise[start : start + size]


def verify_archive(archive: Path) -> None:
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("mini_speech_commands.zip SHA-256 mismatch")


def replay_samples(archive: Path) -> list[bench.Sample]:
    """Interleave the existing confirmation speakers without extracting any files."""
    verify_archive(archive)
    with zipfile.ZipFile(archive) as z:
        groups: dict[str, list[str]] = {word: [] for word in WORDS}
        for split, word, name in select(z.namelist()):
            if split == "confirm":
                groups[word].append(name)
        return [
            bench.Sample(
                bench.Line(id=Path(name).stem, lang="en", text=word), read_pcm(z.read(name))
            )
            for batch in zip(*groups.values(), strict=True)
            for word, name in zip(WORDS, batch, strict=True)
        ]


def command_energy(
    items: list[bench.Sample], ranges: list[tuple[int, int]], gap: int
) -> dict[str, dict[str, int]]:
    """Separate a passed silent margin from a substantially preserved command.

    Energy is a diagnostic, not a speech label. Count only partially or fully
    forwarded clips here; command_report accounts for wholly closed clips.
    """
    return command_diagnostics(items, ranges, gap)[0]


def command_diagnostics(
    items: list[bench.Sample], ranges: list[tuple[int, int]], gap: int
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    """Locate the majority of missing energy relative to forwarded PCM, not VAD triggers."""
    result = {
        word: dict.fromkeys(("measured", "below_1pct", "below_50pct", "silent"), 0)
        for word in WORDS
    }
    regions = ("before", "between", "after", "mixed")
    positions = {
        word: dict.fromkeys(("closed", *regions, *(f"severe_{k}" for k in regions)), 0)
        for word in WORDS
    }
    start = 0
    for item in items:
        end = start + len(item.pcm)
        parts = [
            ((max(a, start) - start) // 2, (min(b, end) - start) // 2)
            for a, b in ranges
            if a < end and b > start
        ]
        start = end + gap
        counts = result[item.line.text]
        losses = positions[item.line.text]
        if not parts:
            losses["closed"] += 1
            continue
        power = np.square(np.frombuffer(item.pcm, dtype="<i2"), dtype=np.float64)
        total = float(power.sum())
        if not total:
            counts["silent"] += 1
            continue
        kept = sum(float(power[a:b].sum()) for a, b in parts)
        counts["measured"] += 1
        if 2 * kept >= total:
            continue
        counts["below_50pct"] += 1
        lost = total - kept
        before = float(power[: parts[0][0]].sum())
        after = float(power[parts[-1][1] :].sum())
        between = lost - before - after
        position = next(
            (
                region
                for region, value in zip(regions[:3], (before, between, after), strict=True)
                if 2 * value > lost
            ),
            "mixed",
        )
        losses[position] += 1
        if 100 * kept < total:
            counts["below_1pct"] += 1
            losses[f"severe_{position}"] += 1
    return result, positions


def command_job_groups(
    items: list[bench.Sample],
    ranges: list[tuple[int, int]],
    gap: int,
    ends: list[int],
) -> dict[str, int]:
    """Group clips by the ASR job carrying a strict majority of their original energy.

    Job ends refer to the gated stream, without duplicated context. A clip split
    evenly, silent, or mostly gated out has no unique owner. This does not use
    recognition text, callback time, or assumptions about sentence boundaries.
    """
    if gap < 0 or gap % 2:
        raise ValueError("片间间隔无效")
    size = sum(len(item.pcm) for item in items) + max(0, len(items) - 1) * gap
    offsets = []
    gated = previous = 0
    for a, b in ranges:
        if not previous <= a < b <= size or a % 2 or b % 2:
            raise ValueError("门控区间无效")
        offsets.append((a, b, gated))
        gated += b - a
        previous = b
    if any(end <= start or end % 2 for start, end in pairwise([0, *ends])) or (
        gated > (ends[-1] if ends else 0)
    ):
        raise ValueError("作业边界无效")
    counts = [0] * len(ends)
    start = 0
    for item in items:
        end = start + len(item.pcm)
        power = np.square(np.frombuffer(item.pcm, dtype="<i2"), dtype=np.float64)
        total = float(power.sum())
        contributions: dict[int, float] = {}
        for a, b, offset in offsets:
            pos, stop = max(start, a), min(end, b)
            while pos < stop:
                index = bisect_right(ends, offset + pos - a)
                cut = min(stop, a + ends[index] - offset)
                energy = float(power[(pos - start) // 2 : (cut - start) // 2].sum())
                contributions[index] = contributions.get(index, 0.0) + energy
                pos = cut
        for index, energy in contributions.items():
            if 2 * energy > total:
                counts[index] += 1
                break
        start = end + gap
    return {
        "unassigned_clips": len(items) - sum(counts),
        "single_clip_jobs": counts.count(1),
        "multi_clip_jobs": sum(n > 1 for n in counts),
        "clips_in_multi_jobs": sum(n for n in counts if n > 1),
        "max_clips_per_job": max(counts, default=0),
    }


def command_report(
    items: list[bench.Sample],
    clips: list[dict[str, object]],
    committed: list[str],
    timestamps: list[int],
) -> dict[str, object]:
    """Conservative timing for isolated commands; never infer their translation quality."""
    # Repeated words make unrestricted sequence alignment unreliable. A callback
    # must have a unique plausible source in the preceding eight seconds. Never
    # use the same callback token twice or resolve a collision by guessing.
    horizon_ms = 8000
    matches: dict[int, list[tuple[int, bool]]] = {}
    ambiguous: set[int] = set()
    candidates: dict[str, list[tuple[int, int]]] = {}
    for i, (sample, clip) in enumerate(zip(items, clips, strict=True)):
        end = clip["activity_end_ms"]
        if isinstance(end, int):
            candidates.setdefault(sample.line.text, []).append((i, end))
    for text, stamp in zip(committed, timestamps, strict=True):
        tokens = bench.units(text, "en")
        for token in tokens:
            possible = [
                (i, stamp - end)
                for i, end in candidates.get(token, ())
                if 0 <= stamp - end <= horizon_ms
            ]
            if len(possible) == 1:
                i, delay = possible[0]
                matches.setdefault(i, []).append((delay, len(tokens) == 1))
            elif possible:
                ambiguous.update(i for i, _ in possible)

    delays: list[int] = []
    totals = dict.fromkeys(("closed", "unmatched", "ambiguous", "standalone", "in_phrase"), 0)
    by_word = {word: totals.copy() for word in WORDS}
    for i, (sample, clip) in enumerate(zip(items, clips, strict=True)):
        hits = matches.get(i, [])
        if not clip["sent_ms"]:
            outcome = "closed"
        elif i in ambiguous or len(hits) > 1:
            outcome = "ambiguous"
        elif not hits:
            outcome = "unmatched"
        elif hits[0][1]:
            outcome = "standalone"
            delays.append(hits[0][0])
        else:
            outcome = "in_phrase"
        totals[outcome] += 1
        by_word[sample.line.text][outcome] += 1
    return {
        "horizon_ms": horizon_ms,
        "totals": totals,
        "by_word": by_word,
        "standalone_final_delay_ms": percentiles(delays),
    }


def run(archive: Path, noise: Path) -> dict[str, object]:
    verify_archive(archive)
    clips = json.loads(MANIFEST.read_text(encoding="utf-8"))["clips"]
    backgrounds = [load_noise(noise / c["file"], c["sha256"]) for c in clips]
    runner = bench.backend("sensevoice")
    rows = []
    try:
        runner.start()
        deadline = time.monotonic() + 120
        while runner.loading() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not runner.ready():
            raise RuntimeError("SenseVoice not ready")
        with zipfile.ZipFile(archive) as z:
            for i, (split, word, name) in enumerate(select(z.namelist())):
                pcm = read_pcm(z.read(name))
                line = bench.Line(id=Path(name).stem, lang="en", text=word)
                quiet = pcm16(np.frombuffer(pcm, "<i2") * 0.1)
                noisy = mix(pcm, peak_window(backgrounds[i % len(backgrounds)], len(pcm) // 2), 10)
                for condition, data in [("clean", pcm), ("quiet", quiet), ("snr10", noisy)]:
                    text = runner.infer(bench.Sample(line, data)) or ""
                    hit = text.strip(" \n\t.,!?。！？").casefold() == word
                    rows.append(
                        {
                            "split": split,
                            "word": word,
                            "condition": condition,
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "hit": hit,
                            "empty": not text,
                        }
                    )
    finally:
        runner.stop()
    return {"archive_sha256": ARCHIVE_SHA256, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--noise", type=Path, required=True)
    args = parser.parse_args()
    offline.enable()
    logger.remove()
    print(json.dumps(run(args.archive, args.noise), indent=2))
