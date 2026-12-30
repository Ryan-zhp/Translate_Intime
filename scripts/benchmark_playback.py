"""Compare 1x playback policies on complete, anonymous --tts replay traces only."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import cast

from scripts.replay_coverage import percentiles
from scripts.replay_voice import Row, estimate_playback
from src.core.audio_player import _TTS_SR

_MS = _TTS_SR // 1000
_LANGS = ("en", "zh")
# Sensitivity checks, not product defaults. Score all variants against the same age.
_DEADLINES = (3000, 5000, 8000)
_SCORE_MS = 5000


def _key(row: Row) -> tuple[str, int]:
    return row["source"], row["caption"]


@dataclass(frozen=True)
class Trace:
    rows: list[Row]
    end_ms: int

    @classmethod
    def load(cls, path: Path) -> Trace:
        report = json.loads(path.read_text(encoding="utf-8"))
        voice = report["voice"]
        rows: list[Row] = voice["segments"]
        end: int = voice["end_ms"]
        if (
            report["unfinished_windows"] != 0
            or type(end) is not int
            or not isinstance(rows, list)
            or not rows
            or voice["status"] != {"delivered": len(rows)}
        ):
            raise ValueError("需要完整的合成回调记录")
        # One FIFO worker; each final publishes a contiguous group of clauses.
        counts = dict.fromkeys(_LANGS, 0)
        prev: Row | None = None
        for row in rows:
            lang, number = _key(row)
            start, at = row["started_ms"], row["returned_ms"]
            if (
                lang not in counts
                or row["status"] != "delivered"
                or any(
                    type(v) is not int
                    for v in (number, row["samples"], row["final_ms"], row["queued_ms"], start, at)
                )
                or start is None
                or at is None
                or row["samples"] <= 0
                or not 0 <= row["final_ms"] <= row["queued_ms"] <= start <= at <= end
                or (
                    prev
                    and (prev["queued_ms"] > row["queued_ms"] or (prev["returned_ms"] or 0) > start)
                )
            ):
                raise ValueError("合成时间线无效")
            if prev is None or _key(prev) != _key(row):
                counts[lang] += 1
            elif row["final_ms"] != prev["final_ms"]:
                raise ValueError("同一定稿的时间不一致")
            if number != counts[lang]:
                raise ValueError("定稿缺失或分段不连续")
            prev = row
        enabled = voice.get("enabled_sources", list(_LANGS))
        if enabled not in (["en"], ["zh"], ["en", "zh"]):
            raise ValueError("未知的合成方向")
        callbacks = {lang: report["channels"][lang]["final_callbacks"] for lang in _LANGS}
        if any(type(n) is not int or n < 0 for n in callbacks.values()):
            raise ValueError("字幕回调数无效")
        expected = {lang: callbacks[lang] if lang in enabled else 0 for lang in _LANGS}
        if counts != voice["finals"] or counts != expected:
            raise ValueError("定稿没有完整对应的合成记录")
        return cls(rows, end)


def _whole(rows: list[Row]) -> list[Row]:
    """No early lookahead: a combined item only arrives at the *last* callback."""
    items: list[Row] = []
    for _, group in groupby(rows, _key):
        clauses = list(group)
        item = clauses[0].copy()
        item["returned_ms"] = clauses[-1]["returned_ms"]
        item["samples"] = sum(c["samples"] for c in clauses)
        items.append(item)
    return items


def _admit(rows: list[Row], deadline_ms: int) -> list[Row]:
    """At the first callback, reserve FIFO order or reject this entire final.

    Uses only completed arrivals. Rejected clauses still cost synthesis time.
    A suppressed first clause must never reappear as a dangling continuation.
    """
    accepted = []
    until = 0
    for _, group in groupby(rows, _key):
        keep = False
        for i, row in enumerate(group):
            at = row["returned_ms"]
            assert at is not None
            start = max(until, at * _MS)
            if i == 0:
                keep = start <= (row["final_ms"] + deadline_ms) * _MS
            if keep:
                accepted.append(row)
                until = start + row["samples"]
    return accepted


@dataclass
class Outcome:
    source: str
    final_ms: int
    samples: int
    played: int = 0
    start: int | None = None
    end: int = 0


@dataclass
class Score:
    captions: list[Outcome] = field(default_factory=list)
    peak_s: float = 0.0
    remaining_s: float = 0.0
    overlap_samples: int = 0

    def add(self, trace: Trace, *, separate: bool, whole: bool, deadline_ms: int | None) -> None:
        if not separate:
            self._output(trace.rows, trace.end_ms, whole, deadline_ms)
            return
        # Compare intervals within this run only. Never count synthesis gaps as overlap.
        game, mic = (
            self._output(
                [r for r in trace.rows if r["source"] == lang], trace.end_ms, whole, deadline_ms
            )
            for lang in _LANGS
        )
        i = j = 0
        while i < len(game) and j < len(mic):
            a, b = game[i]
            c, d = mic[j]
            self.overlap_samples += max(0, min(b, d) - max(a, c))
            if b <= d:
                i += 1
            else:
                j += 1

    def _output(
        self, rows: list[Row], end_ms: int, whole: bool, deadline_ms: int | None
    ) -> list[tuple[int, int]]:
        intervals: list[tuple[int, int]] = []
        originals = _whole(rows) if whole else rows
        first: dict[tuple[str, int], Row] = {}
        outcomes: dict[tuple[str, int], Outcome] = {}
        for row in originals:
            key = _key(row)
            if key not in first:
                first[key] = row
                outcomes[key] = Outcome(row["source"], row["final_ms"], 0)
            outcomes[key].samples += row["samples"]

        def started(item: Row, start: int) -> None:
            key = _key(item)
            outcome = outcomes[key]
            if first[key] is item:
                outcome.start = start
            outcome.played += item["samples"]
            outcome.end = start + item["samples"]
            intervals.append((start, outcome.end))

        chosen = originals if deadline_ms is None else _admit(originals, deadline_ms)
        playback = estimate_playback(chosen, end_ms, on_start=started)
        if deadline_ms is not None and playback["dropped_by_source"]:
            # FIFO reservations assume no later eviction. Do not claim that the
            # admission policy protected a sentence if the hard cap intervened.
            raise ValueError("已接纳分段仍触发播放上限，不能保证整句")
        self.captions.extend(outcomes.values())
        self.peak_s = max(self.peak_s, cast(float, playback["waiting_peak_s"]))
        self.remaining_s = max(self.remaining_s, cast(float, playback["remaining_s"]))
        return intervals

    def report(self) -> dict[str, object]:
        return {
            "all": _summary(self.captions),
            "by_source": {
                lang: _summary([c for c in self.captions if c.source == lang]) for lang in _LANGS
            },
            "max_waiting_s_per_output": self.peak_s,
            "max_remaining_s": self.remaining_s,
            "simultaneous_audio_s": round(self.overlap_samples / _TTS_SR, 3),
        }


def _summary(captions: list[Outcome]) -> dict[str, object]:
    complete = [c for c in captions if c.samples == c.played]
    starts = [c.start / _MS - c.final_ms for c in complete if c.start is not None]
    dropped = sum(c.played == 0 for c in captions)
    return {
        "finals": len(captions),
        "complete": len(complete),
        "partial": len(captions) - len(complete) - dropped,
        "missing_head": sum(c.start is None and c.played > 0 for c in captions),
        "dropped": dropped,
        "lost_audio_s": round(sum(c.samples - c.played for c in captions) / _TTS_SR, 3),
        "complete_started_by_5s": sum(delay <= _SCORE_MS for delay in starts),
        "complete_start_ms": percentiles(starts),
        "complete_end_ms": percentiles([c.end / _MS - c.final_ms for c in complete]),
    }


def compare(traces: Sequence[Trace]) -> dict[str, object]:
    """Pool caption outcomes, not run percentiles. Never carry queues across runs."""
    # Even a permanently idle device cannot start before the first callback.
    ready = dict.fromkeys(_LANGS, 0)
    for trace in traces:
        for (lang, _), group in groupby(trace.rows, _key):
            first = next(group)
            at = first["returned_ms"]
            if at is not None and at - first["final_ms"] <= _SCORE_MS:
                ready[lang] += 1
    reports = {}
    for separate in (False, True):
        route = "separate" if separate else "shared"
        for name, deadline in [
            ("fifo", None),
            ("whole", None),
            *[(f"gate_{ms}", ms) for ms in _DEADLINES],
        ]:
            score = Score()
            for trace in traces:
                score.add(trace, separate=separate, whole=name == "whole", deadline_ms=deadline)
            reports[f"{route}_{name}"] = score.report()
    return {"runs": len(traces), "first_pcm_by_5s": ready, "policies": reports}


@dataclass
class _Backlog:
    """A lossless FIFO projection. Keep sample precision through deadline checks."""

    until: int = 0
    starts: list[float] = field(default_factory=list)
    finishes: list[float] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)

    def add(self, row: Row, ready_ms: int, *, first: bool) -> None:
        start = max(self.until, ready_ms * _MS)
        if first:
            self.starts.append(start / _MS - row["final_ms"])
            self.finishes.append(0)
            self.gaps.append(0)
        else:
            # Count starvation between clauses, not silence encoded in the PCM
            # or idle time between two different captions.
            self.gaps[-1] += (start - self.until) / _MS
        self.until = start + row["samples"]
        self.finishes[-1] = self.until / _MS - row["final_ms"]

    def report(self) -> dict[str, object]:
        return {
            "final_to_start_ms": percentiles(self.starts),
            "started_by_5s": sum(d <= _SCORE_MS for d in self.starts),
            "final_to_end_ms": percentiles(self.finishes),
            "finished_by_5s": sum(d <= _SCORE_MS for d in self.finishes),
            "captions_with_gap": sum(gap > 0 for gap in self.gaps),
            "within_caption_gap_ms": percentiles(self.gaps),
        }


def single_source_backlog(trace: Trace) -> dict[str, object]:
    """Keep clause order and duration fixed. Only relax readiness times, never drop audio."""
    rows = trace.rows
    if len({row["source"] for row in rows}) != 1:
        raise ValueError("需要单方向合成记录")
    real = estimate_playback(rows, trace.end_ms)
    if real["dropped_by_source"]:
        raise ValueError("实际队列已有丢段，不能进行无损等待分解")
    scenarios = {mode: _Backlog() for mode in ("fifo", "no_worker_wait", "instant")}
    first_wait: list[float] = []
    previous = 0
    for row in rows:
        started, returned = row["started_ms"], row["returned_ms"]
        if started is None or returned is None:
            raise ValueError("合成未完成")
        final = row["final_ms"]
        ready = {
            "fifo": returned,
            # Optimistic: each clause can start synthesizing at enqueue, but
            # shorter later clauses still cannot overtake earlier playback.
            "no_worker_wait": row["queued_ms"] + returned - started,
            "instant": final,
        }
        first = row["caption"] != previous
        for mode, at in ready.items():
            scenarios[mode].add(row, at, first=first)
        if first:
            first_wait.append(scenarios["fifo"].starts[-1] - (returned - final))
        previous = row["caption"]
    return {
        "source": rows[0]["source"],
        "audio_s": round(sum(row["samples"] for row in rows) / _TTS_SR, 3),
        "first_pcm_to_start_ms": percentiles(first_wait),
        "waiting_peak_s": real["waiting_peak_s"],
        "remaining_s": real["remaining_s"],
        "scenarios": {mode: projection.report() for mode, projection in scenarios.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="benchmark_realtime --tts JSON")
    parser.add_argument("--backlog", action="store_true", help="逐份分解单侧语音合成和播放等待")
    args = parser.parse_args(argv)
    try:
        traces = [Trace.load(path) for path in args.reports]
        result = (
            {"runs": [single_source_backlog(t) for t in traces]}
            if args.backlog
            else compare(traces)
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError):
        if args.backlog:
            parser.error("等待分解需要完整、按序且没有丢段的单方向合成记录")
        parser.error("需要完整且按序的语音回放报告，受保护策略不能超出播放上限")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
