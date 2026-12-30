"""Bounded, content-free caption and playback timings."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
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


@dataclass(frozen=True, slots=True)
class CaptionPipelineBreakdown:
    """Per-caption pipeline durations from one monotonic clock.

    A missing timestamp is represented by ``None`` rather than inferred as zero.
    ``complete`` is true only when every measured stage is present and valid.
    """

    segment_wait_ms: int | None
    asr_queue_ms: int | None
    asr_ms: int | None
    recognition_to_source_ms: int | None
    stability_ms: int | None
    mt_queue_ms: int | None
    mt_dispatch_ms: int | None
    mt_ms: int | None

    @property
    def complete(self) -> bool:
        return all(
            value is not None
            for value in (
                self.segment_wait_ms,
                self.asr_queue_ms,
                self.asr_ms,
                self.recognition_to_source_ms,
                self.stability_ms,
                self.mt_queue_ms,
                self.mt_dispatch_ms,
                self.mt_ms,
            )
        )


@dataclass(slots=True)
class CaptionTrace:
    """Shared by one buffered segment and its previews; never contains speech."""

    started: float
    source: float | None = None
    translation: float | None = None
    committed: float | None = None
    submitted: float | None = None
    dequeued: float | None = None
    first_mt_started: float | None = None
    # Optional absolute edges used for per-caption pipeline attribution.
    last_pcm: float | None = None
    asr_queued: float | None = None
    asr_dequeued: float | None = None
    asr_started: float | None = None
    asr_finished: float | None = None

    @staticmethod
    def _duration(start: float | None, end: float | None) -> int | None:
        if start is None or end is None or not 0 <= start <= end < math.inf:
            return None
        return round((end - start) * 1000)

    def pipeline_breakdown(self, first_translation_end: float) -> CaptionPipelineBreakdown | None:
        """Return measured stage durations, leaving unobserved stages as ``None``."""
        end = self.translation if self.translation is not None else first_translation_end
        if not 0 <= self.started <= end < math.inf:
            return None
        values = CaptionPipelineBreakdown(
            self._duration(self.last_pcm, self.asr_queued),
            self._duration(self.asr_queued, self.asr_dequeued),
            self._duration(self.asr_started, self.asr_finished),
            self._duration(self.asr_finished, self.source),
            self._duration(self.source, self.committed),
            self._duration(self.submitted, self.dequeued),
            self._duration(self.dequeued, self.first_mt_started),
            self._duration(self.first_mt_started, end),
        )
        return (
            values
            if any(
                value is not None
                for value in (
                    values.segment_wait_ms,
                    values.asr_queue_ms,
                    values.asr_ms,
                    values.recognition_to_source_ms,
                    values.stability_ms,
                    values.mt_queue_ms,
                    values.mt_dispatch_ms,
                    values.mt_ms,
                )
            )
            else None
        )

    def first_translation(self, end: float) -> FirstTranslation | None:
        """Difference rounded offsets, not independently rounded stage durations."""
        source, mt = self.source, self.first_mt_started
        if source is None or mt is None or not self.started <= source <= mt <= end:
            return None

        def ms(at: float) -> int:
            return round((at - self.started) * 1000)

        if self.translation is not None:
            return FirstTranslation(ms(mt) - ms(source), 0, 0, 0, ms(end) - ms(mt))
        commit, submit, dequeue = self.committed, self.submitted, self.dequeued
        if commit is None or submit is None or dequeue is None:
            return None
        if not source <= commit <= submit <= dequeue <= mt:
            return None
        return FirstTranslation(
            ms(commit) - ms(source),
            ms(submit) - ms(commit),
            ms(dequeue) - ms(submit),
            ms(mt) - ms(dequeue),
            ms(end) - ms(mt),
        )


@dataclass(frozen=True, slots=True)
class FirstTranslation:
    """After first source. Drafts go straight from prefix/retry to MT."""

    prefix_or_boundary_ms: int
    review_ms: int
    queue_ms: int
    dispatch_ms: int
    mt_ms: int


@dataclass(frozen=True, slots=True)
class CaptionSample:
    source_ms: int
    translation_ms: int
    final_ms: int
    had_translation_preview: bool = False
    breakdown: FirstTranslation | None = None
    pipeline: CaptionPipelineBreakdown | None = field(default=None, compare=False)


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
        if source is None or not 0 <= trace.started <= source <= translation <= final < math.inf:
            return
        sample = CaptionSample(
            round((source - trace.started) * 1000),
            round((translation - trace.started) * 1000),
            round((final - trace.started) * 1000),
            had_translation_preview=trace.translation is not None,
            breakdown=trace.first_translation(translation),
            pipeline=trace.pipeline_breakdown(translation),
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


class PreviewEvent(StrEnum):
    FIRST_SOURCE = "first_source"
    LOCK_BUSY = "lock_busy"
    FINAL_PRIORITY = "final_priority"
    RETRY_EXPIRED = "retry_expired"
    RETRY_REPLACED = "retry_replaced"
    RETRY_SHOWN = "retry_shown"
    STALE_RESULT = "stale_result"


class InferenceStage(StrEnum):
    STABILITY_WAIT = "source_to_commit_start"
    SEGMENT_WAIT = "last_pcm_to_queue"
    QUEUE_WAIT = "asr_queue_wait"
    FIRST_PREVIEW = "first_preview_asr"
    REPEAT_PREVIEW = "repeat_preview_asr"
    PAUSE_ASR = "pause_asr"
    FINAL_ASR = "final_asr"
    WHOLE_ASR = "whole_asr"
    TAIL_RECHECK = "tail_recheck"
    DECODE_WAIT = "decode_wait"
    PREVIEW_MT_WAIT = "preview_mt_wait"
    PREVIEW_MT = "preview_mt"
    MT_QUEUE = "final_mt_queue"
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
        self._preview_events = {d: dict.fromkeys(PreviewEvent, 0) for d in Direction}
        self._reused = dict.fromkeys(Direction, 0)
        self._restored_tails = dict.fromkeys(Direction, 0)
        self._boundary_checks = dict.fromkeys(Direction, (0, 0))
        self._durations: dict[Direction, dict[InferenceStage, deque[int]]] = {
            d: {stage: deque(maxlen=1024) for stage in InferenceStage} for d in Direction
        }

    def boundary_check(self, direction: Direction, *, confirmed: bool) -> None:
        """A boundary check is a whole ASR pass, not a separate inference stage."""
        with self._lock:
            checked, accepted = self._boundary_checks[direction]
            self._boundary_checks[direction] = checked + 1, accepted + int(confirmed)

    def preview_event(self, direction: Direction, event: PreviewEvent) -> None:
        with self._lock:
            self._preview_events[direction][event] += 1

    def restored_tail(self, direction: Direction) -> None:
        with self._lock:
            self._restored_tails[direction] += 1

    def reused_preview(self, direction: Direction) -> None:
        with self._lock:
            self._reused[direction] += 1

    def _record(self, direction: Direction, stage: InferenceStage, started: int) -> None:
        self._observe(direction, stage, time.perf_counter_ns() - started)

    def record_queue(
        self, direction: Direction, last_pcm: float | None, queued: float, taken: float
    ) -> None:
        """Record first dequeue only. Deferred retries are not new audio."""
        if taken < queued:
            return
        if last_pcm is not None and 0 <= last_pcm <= queued:
            self._observe(direction, InferenceStage.SEGMENT_WAIT, round((queued - last_pcm) * 1e9))
        self._observe(direction, InferenceStage.QUEUE_WAIT, round((taken - queued) * 1e9))

    def record_mt_queue(self, direction: Direction, queued_at: int) -> None:
        self._record(direction, InferenceStage.MT_QUEUE, queued_at)

    def record_stability(self, direction: Direction, updated_at: float) -> None:
        elapsed = time.monotonic() - updated_at
        if elapsed >= 0:
            self._observe(direction, InferenceStage.STABILITY_WAIT, round(elapsed * 1e9))

    def durations_ms(self, direction: Direction) -> dict[str, list[float]]:
        with self._lock:
            return {
                s.value: [ns / 1e6 for ns in times]
                for s, times in self._durations[direction].items()
            }

    def _observe(self, direction: Direction, stage: InferenceStage, elapsed: int) -> None:
        with self._lock:
            self._durations[direction][stage].append(elapsed)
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
                "preview_events": dict(self._preview_events[direction]),
                "reused_previews": self._reused[direction],
                "restored_tails": self._restored_tails[direction],
                "boundary_checks": self._boundary_checks[direction][0],
                "confirmed_boundaries": self._boundary_checks[direction][1],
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
            for direction, title in (
                (Direction.INBOUND, "同传字幕"),
                (Direction.OUTBOUND, "麦克风"),
            ):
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
                    row += " · 识别慢于实时"
                rows.append(row)
        return "\n".join(rows)
