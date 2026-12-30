"""Replay-only observations of the interval after the first English ASR job."""

from __future__ import annotations

import threading
import time
import weakref
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

from scripts.replay_jobs import TracedEngine
from src.core.latency import CaptionTrace
from src.engines.pipeline.engine import (
    _FinalTranslation,
    _Job,
    _PendingText,
    _PreviewOutcome,
    _PreviewState,
)
from src.models.enums import Direction

GAME = Direction.INBOUND


@dataclass
class _Window:
    pending: weakref.ReferenceType[_PendingText]
    caption: CaptionTrace
    merged: float
    mid_speech: bool
    session: int
    generation: int
    seq: int
    translated: bool
    before_merge: Counter[str] = field(default_factory=Counter)
    ticks: Counter[str] = field(default_factory=Counter)
    closed: str | None = None
    first_free_ms: int | None = None
    free_since: float | None = None
    longest_ms: int = 0
    chunks: int | None = None
    commit_ms: int | None = None
    attempt: str | None = None
    cost_ms: int | None = None
    final_lane: str | None = None
    overlap_ms: int | None = None

    def ms(self, now: float) -> int:
        return round(1000 * (now - self.merged))

    def observe(self, reason: str, now: float, *, tick: bool) -> None:
        if tick:
            self.ticks[reason] += 1
        if reason != "free":
            self.free_since = None
        elif tick and self.free_since is None:
            self.free_since = now
            if self.first_free_ms is None:
                self.first_free_ms = self.ms(now)
        if self.free_since is not None:
            self.longest_ms = max(self.longest_ms, self.ms(now) - self.ms(self.free_since))

    def report(self) -> dict[str, object]:
        return {
            "chunks": self.chunks,
            "mid_speech": self.mid_speech,
            "translated_at_merge": self.translated,
            "previewed": self.caption.translation is not None,
            "seq": self.seq,
            "before_merge": dict(self.before_merge),
            "ticks": dict(self.ticks),
            "first_free_ms": self.first_free_ms,
            "longest_sampled_free_ms": self.longest_ms,
            "closed": self.closed,
            "commit_ms": self.commit_ms,
            "attempt": self.attempt,
            "cost_ms": self.cost_ms,
            "final_lane": self.final_lane,
            "overlap_ms": self.overlap_ms,
        }


class FirstChunkEngine(TracedEngine):
    """Measure real preview ticks; intermediate frame samples can break, not start, a gap."""

    def __init__(self, *, rescue: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._probe_lock = threading.Lock()
        self._windows: deque[_Window] = deque(maxlen=200)
        self._rescue = rescue
        self._local = threading.local()
        self._running: _Window | None = None
        self._final_at: float | None = None
        self._early: tuple[CaptionTrace, Counter[str]] | None = None

    def _translate_preview(
        self,
        direction: Direction,
        state: _PreviewState,
        session: int,
        caption: CaptionTrace | None,
        started: float,
        *,
        retry: bool = False,
    ) -> _PreviewOutcome | None:
        attempts = None
        if direction == GAME and caption is not None and caption.translation is None:
            with self._probe_lock:
                # A decode can enter MT just before the cut and return after merge.
                # Count by start, keeping a reference to the same anonymous counter.
                if not self._windows or self._windows[-1].caption is not caption:
                    if self._early is None or self._early[0] is not caption:
                        self._early = caption, Counter()
                    attempts = self._early[1]
        outcome = "exception"
        try:
            result = super()._translate_preview(
                direction, state, session, caption, started, retry=retry
            )
            outcome = result.value if result is not None else "skipped"
            return result
        finally:
            if attempts is not None:
                attempts[outcome] += 1

    def _buffer_recognized_text(self, job: _Job, text: str, *, overlap: bool = False) -> None:
        super()._buffer_recognized_text(job, text, overlap=overlap)
        if job.direction != GAME:
            return
        pending = self._pending_text.get(GAME)
        if pending is None or pending.caption is None or pending.chunk_count != 1:
            return
        with self._probe_lock:
            with self._preview_lock:
                window = _Window(
                    weakref.ref(pending),
                    pending.caption,
                    pending.updated_at,
                    pending.mid_speech,
                    pending.session,
                    self._preview_gen[GAME],
                    self._chunk_seq[GAME],
                    pending.caption.translation is not None,
                )
            if self._early is not None and self._early[0] is window.caption:
                window.before_merge = self._early[1]
                self._early = None
            if window.translated:
                window.closed = "translated_at_merge"
            elif not self._lane[GAME].jobs.empty() or GAME in self._deferred_asr_jobs:
                window.closed = "backlog"
            self._windows.append(window)

    def _commit(self, direction: Direction, pending: _PendingText) -> None:
        if direction == GAME:
            with self._probe_lock:
                if self._windows:
                    window = self._windows[-1]
                    if window.commit_ms is None and pending.session == window.session:
                        if pending.caption is window.caption:
                            window.chunks = pending.chunk_count
                            window.commit_ms = window.ms(time.monotonic())
                            window.closed = window.closed or "commit"
                        elif pending.caption is None:
                            window.closed = window.closed or "split"
        super()._commit(direction, pending)

    def _expired(self, w: _Window) -> str | None:
        if self._stale_text(GAME, w.session) or GAME not in self._active:
            return "session"
        if self._preview_gen[GAME] != w.generation:
            return "generation"
        if self._chunk_seq[GAME] != w.seq:
            return "next_chunk"
        if (pending := w.pending()) is None or self._pending_text.get(GAME) is not pending:
            return "replaced"
        if w.caption.translation is not None:
            return "translated"
        state = self._preview_state.get(GAME)
        if state and (state.generation, state.chunk_seq) == (w.generation, w.seq) and state.shown:
            return "new_draft"
        return None

    def _pressure(self) -> str:
        if any(lane.waiting_for_mt.is_set() for lane in self._lanes):
            return "final_mt"
        if self._mt_lock.locked():
            return "mt_busy"
        if any(lane.has_priority_work() for lane in self._lanes) or self._deferred_asr_jobs:
            return "asr_work"
        if getattr(self._mt, "warming_up", False):
            return "warming_up"
        return "free"

    def sample_chunk(self, *, tick: bool = False) -> _Window | None:
        with self._probe_lock:
            if not self._windows or (w := self._windows[-1]).closed:
                return None
            with self._preview_lock:
                w.closed = self._expired(w)
                if w.closed:
                    return None
                reason = self._pressure()
                w.observe(reason, time.monotonic(), tick=tick)
                return w if tick and reason == "free" else None

    def _run_translation(self, job: _FinalTranslation) -> None:
        # A single FIFO worker cannot take a second final while waiting on MT.
        with self._probe_lock:
            if self._running is not None and self._final_at is None:
                self._final_at = time.monotonic()
                self._running.final_lane = job.direction.value
        super()._run_translation(job)

    def _translate_sentence(
        self, sentence: str, *, source_lang: str, target_lang: str
    ) -> str | None:
        # Only instrument the rescue call, inside the engine's shared MT lock.
        window = getattr(self._local, "rescue", None)
        if window is None:
            return super()._translate_sentence(
                sentence, source_lang=source_lang, target_lang=target_lang
            )
        with self._probe_lock:
            self._running = window
            self._final_at = None
            start = time.monotonic()
        try:
            return super()._translate_sentence(
                sentence, source_lang=source_lang, target_lang=target_lang
            )
        finally:
            with self._probe_lock:
                end = time.monotonic()
                window.cost_ms = round(1000 * (end - start))
                if self._final_at is not None:
                    window.overlap_ms = round(1000 * (end - self._final_at))
                self._running = None

    def _preview_once(self, direction: Direction) -> None:
        w = self.sample_chunk(tick=True) if direction == GAME else None
        if w is None or not self._rescue or not self._preview_mt or w.attempt is not None:
            return super()._preview_once(direction)
        pending = w.pending()
        if pending is None or w.closed or pending.end_turn:
            return super()._preview_once(direction)
        # Do not seed the next chunk's ASR state, retry queue or pacing interval.
        # The engine rechecks the session, generation and sequence before publishing.
        state = _PreviewState(generation=w.generation, chunk_seq=w.seq, shown=pending.text)
        self._local.rescue = w
        w.attempt = "exception"
        try:
            result = super()._translate_preview(
                GAME, state, w.session, w.caption, time.perf_counter()
            )
            w.attempt = result.value if result is not None else "skipped"
        finally:
            self._local.rescue = None

    def chunk_report(self) -> list[dict[str, object]]:
        # Called after joining workers. Never serialize the pending text or PCM.
        return [w.report() for w in self._windows]
