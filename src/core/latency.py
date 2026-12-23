"""Bounded, content-free caption and playback timings."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum

from src.models.enums import Direction


@dataclass(frozen=True, slots=True)
class AudioTrace:
    direction: Direction
    session: int
    sentence: int
    last_pcm: float
    translated: float
    synthesized: float


@dataclass(frozen=True, slots=True)
class WriteSample:
    trace: AudioTrace
    written: float
    backlog_ms: int

    @property
    def elapsed_ms(self) -> int:
        return round((self.written - self.trace.last_pcm) * 1000)


@dataclass(slots=True)
class CaptionTrace:
    """Shared by one buffered segment and its previews; never contains speech."""

    started: float
    source: float | None = None
    translation: float | None = None


@dataclass(frozen=True, slots=True)
class CaptionSample:
    source_ms: int
    translation_ms: int
    final_ms: int


class WriteMetrics:
    """Track caption callbacks and first-clause writes within each channel session."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions = dict.fromkeys(Direction, 0)
        self._captions: dict[Direction, deque[CaptionSample]] = {
            d: deque(maxlen=200) for d in Direction
        }
        self._samples: dict[Direction, deque[WriteSample]] = {
            d: deque(maxlen=200) for d in Direction
        }

    def reset(self, direction: Direction) -> None:
        with self._lock:
            self._sessions[direction] += 1
            self._samples[direction].clear()
            self._captions[direction].clear()

    def session(self, direction: Direction) -> int:
        with self._lock:
            return self._sessions[direction]

    def record_caption(
        self, direction: Direction, session: int, trace: CaptionTrace, final: float
    ) -> None:
        source = trace.source
        translation = trace.translation if trace.translation is not None else final
        if source is None or not 0 <= trace.started <= source <= translation <= final:
            return
        sample = CaptionSample(
            round((source - trace.started) * 1000),
            round((translation - trace.started) * 1000),
            round((final - trace.started) * 1000),
        )
        with self._lock:
            if self._sessions[direction] == session:
                self._captions[direction].append(sample)

    def captions(self, direction: Direction) -> tuple[CaptionSample, ...]:
        with self._lock:
            return tuple(self._captions[direction])

    def record(self, trace: AudioTrace, backlog_ms: int) -> None:
        written = time.monotonic()
        if not 0 <= trace.last_pcm <= trace.translated <= trace.synthesized <= written:
            return
        with self._lock:
            samples = self._samples[trace.direction]
            if trace.session != self._sessions[trace.direction]:
                return
            if samples and samples[-1].trace.sentence >= trace.sentence:
                return
            samples.append(WriteSample(trace, written, backlog_ms))

    def snapshot(self, direction: Direction) -> tuple[WriteSample, ...]:
        with self._lock:
            return tuple(self._samples[direction])

    def summary(self) -> str:
        rows = []
        for direction, label in ((Direction.OUTBOUND, "说"), (Direction.INBOUND, "听")):
            captions = self.captions(direction)
            if captions:
                latest_caption = captions[-1]
                rows.append(
                    f"{label} · 首文 {latest_caption.source_ms} · 首译 {latest_caption.translation_ms} · 定稿 {latest_caption.final_ms} ms"
                )
            samples = self.snapshot(direction)
            if not samples:
                continue
            values = sorted(s.elapsed_ms for s in samples)
            n = len(values)
            latest = samples[-1]
            trace = latest.trace
            mt = round((trace.translated - trace.last_pcm) * 1000)
            tts = round((trace.synthesized - trace.translated) * 1000)
            rows.append(
                f"{label} · 首写 {latest.elapsed_ms} ms（积压 {latest.backlog_ms} ms）\n"
                f"句尾至定稿 {mt} ms · 合成 +{tts} ms\n"
                f"P50/P95 {values[(n - 1) // 2]}/{values[math.ceil(0.95 * n) - 1]} ms · {n} 条"
            )
        return "\n".join(rows)


class InferenceStage(StrEnum):
    FIRST_PREVIEW = "first_preview_asr"
    REPEAT_PREVIEW = "repeat_preview_asr"
    PAUSE_ASR = "pause_asr"
    FINAL_ASR = "final_asr"
    WHOLE_ASR = "whole_asr"
    DECODE_WAIT = "decode_wait"
    PREVIEW_MT_WAIT = "preview_mt_wait"
    PREVIEW_MT = "preview_mt"
    FINAL_MT_WAIT = "final_mt_wait"
    FINAL_MT = "final_mt"


class InferenceMetrics:
    """Rolling successful calls for this engine only; retain neither PCM nor text."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._asr: dict[Direction, deque[tuple[float, float]]] = {
            d: deque(maxlen=30) for d in Direction
        }
        self._mt: dict[Direction, deque[float]] = {d: deque(maxlen=30) for d in Direction}

        self._stages = {d: dict.fromkeys(InferenceStage, (0, 0)) for d in Direction}
        self._reused = dict.fromkeys(Direction, 0)

    def reused_preview(self, direction: Direction) -> None:
        with self._lock:
            self._reused[direction] += 1

    def _record(self, direction: Direction, stage: InferenceStage, started: int) -> None:
        elapsed = time.perf_counter_ns() - started
        with self._lock:
            count, total = self._stages[direction][stage]
            self._stages[direction][stage] = (count + 1, total + elapsed)

    @contextmanager
    def measure(self, direction: Direction, stage: InferenceStage) -> Iterator[None]:
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            self._record(direction, stage, start)

    @contextmanager
    def acquire(
        self, direction: Direction, stage: InferenceStage, lock: threading.Lock
    ) -> Iterator[None]:
        start = time.perf_counter_ns()
        with lock:
            self._record(direction, stage, start)
            yield

    def profile(self, direction: Direction) -> dict[str, object]:
        """Lifetime totals of completed operations, independent of the rolling load policy."""
        with self._lock:
            return {
                "reused_previews": self._reused[direction],
                "stages": {
                    stage.value: {"calls": n, "total_ms": round(ns / 1_000_000, 2)}
                    for stage, (n, ns) in self._stages[direction].items()
                },
            }

    def recognition(self, direction: Direction, elapsed_ms: float, audio_ms: float) -> None:
        if audio_ms > 0 and elapsed_ms >= 0:
            with self._lock:
                self._asr[direction].append((elapsed_ms, audio_ms))

    def preview_overloaded(self, direction: Direction) -> bool:
        return self._recent_rtf(direction) >= 1.0

    def _recent_rtf(self, direction: Direction) -> float:
        with self._lock:
            recent = list(self._asr[direction])[-3:]
        if len(recent) < 3:
            return 0.0
        return sum(t for t, _ in recent) / sum(a for _, a in recent)

    def allow_preview(self, direction: Direction, *, repeat: bool) -> bool:
        """Protect the first draft until finals themselves fall behind real time."""
        rtf = self._recent_rtf(direction)
        if not repeat:
            return rtf < 1.0
        # A second pass re-decodes the whole prefix. At half real-time that can
        # already exhaust a lane's budget. Slow local MT also consumes shared time.
        with self._lock:
            recent_mt = list(self._mt[direction])[-3:]
        return rtf < 0.5 and (len(recent_mt) < 3 or sum(recent_mt) < 3 * 500)

    def translation(self, direction: Direction, elapsed_ms: float) -> None:
        with self._lock:
            self._mt[direction].append(elapsed_ms)

    def summary(self) -> str:
        rows = []
        with self._lock:
            for direction, title in ((Direction.INBOUND, "游戏"), (Direction.OUTBOUND, "麦克风")):
                samples = self._asr[direction]
                if not samples:
                    continue
                elapsed = sum(x for x, _ in samples)
                ratio = elapsed / sum(x for _, x in samples)
                row = f"{title} · 识别 {elapsed / len(samples):.0f} ms（{len(samples)} 段，RTF {ratio:.2f}）"
                mt = self._mt[direction]
                if mt:
                    row += f" · 翻译 {sum(mt) / len(mt):.0f} ms（{len(mt)} 句）"
                if len(samples) >= 3 and ratio >= 1:
                    row += " · 识别慢于实时，可试轻量"
                rows.append(row)
        return "\n".join(rows)
