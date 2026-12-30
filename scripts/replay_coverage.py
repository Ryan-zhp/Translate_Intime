"""Content-free per-clip diagnostics for one continuous, non-repeated replay."""

from __future__ import annotations

import math
from difflib import SequenceMatcher
from statistics import median

import numpy as np

from scripts import benchmark_local as bench


def percentiles(values: list[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50": round(median(ordered), 2) if ordered else None,
        "p95": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 2) if ordered else None,
    }


def activity_end(pcm: bytes) -> int | None:
    """Last active byte, estimated from 40 ms power relative to this clip's peak."""
    x = np.frombuffer(pcm, "<i2").astype(np.float64)
    if not x.size:
        return None
    power = np.mean(np.pad(x, (0, -x.size % 640)).reshape(-1, 640) ** 2, axis=1)
    active = np.flatnonzero(power > power.max() * 0.01)
    return min(len(pcm), (int(active[-1]) + 1) * 1280) if active.size else None


def clip_report(
    items: list[bench.Sample],
    ranges: list[tuple[int, int]],
    committed: list[str],
    timestamps: list[int],
    gap: int,
) -> dict[str, object]:
    """Align exact runs, not translated text. Never treat an unmatched clip as zero latency."""
    lang = items[0].line.lang
    delivered = []
    times = []
    for text, stamp in zip(committed, timestamps, strict=True):
        tokens = bench.units(text, lang)
        delivered.extend(tokens)
        times.extend([stamp] * len(tokens))
    reference = []
    spans = []
    offset = 0
    for item in items:
        end = offset + len(item.pcm)
        sent = sum(
            max(0, min(b, end) - max(a, offset)) for a, b in ranges if a < end and b > offset
        )
        tokens = bench.units(item.line.text, lang)
        # Do not let an identical phrase from an adjacent clip fill a closed gate.
        spans.append((offset, sent, len(reference), len(tokens)))
        if sent:
            reference.extend(tokens)
        offset = end + gap
    matched = {}
    for a, b, n in SequenceMatcher(
        None, reference, delivered, autojunk=False
    ).get_matching_blocks():
        for i in range(n):
            matched[a + i] = times[b + i]
    clips = []
    delays = []
    for index, (item, (start, sent, base, count)) in enumerate(zip(items, spans, strict=True), 1):
        at = activity_end(item.pcm)
        end_ms = round((start + at) / 32) if at is not None else None
        hits = [j for j in range(count) if sent and matched.get(base + j, -1) >= start / 32]
        # Only time substantial matches with evidence at the end. This is a
        # reference-clip estimate, not a forced word alignment or a UI timestamp.
        tail = sum(j >= count - 3 for j in hits)
        delay = None
        if end_ms is not None and len(hits) * 2 >= count and tail >= 2:
            stamp = matched[base + hits[-1]]
            if stamp >= end_ms:
                delay = stamp - end_ms
                delays.append(delay)
        clips.append(
            {
                "index": index,
                "start_ms": round(start / 32),
                "duration_ms": round(len(item.pcm) / 32),
                "sent_ms": sent / 32,
                "activity_end_ms": end_ms,
                "matched_units": len(hits),
                "units": count,
                "tail_matches": tail,
                "estimated_final_delay_ms": delay,
            }
        )
    return {
        "clips": clips,
        "gate_closed": sum(not s for _, s, _, _ in spans),
        "estimated_final_delay_ms": percentiles(delays),
    }
