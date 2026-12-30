"""Replay-only experiments for the shared translator; never installed as an app policy."""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from scripts.replay_coverage import percentiles
from scripts.replay_jobs import TracedEngine
from src.core.latency import CaptionTrace
from src.engines.base import CaptionUpdate
from src.engines.pipeline.engine import _PreviewOutcome, _PreviewState
from src.models.enums import Direction

# Deliberately lexical: these are triggers for an experiment, not a semantic score.
_MARKERS = re.compile(
    r"(?P<negation>\b(?:no|not|never|without|cannot|[a-z]+n't)\b|不要|没有|不是|不|没|别|勿|禁止)"
    r"|(?P<direction>\b(?:left|right|up|down|forward|back|backward|north|south|east|west)\b|[左右上下前后东西南北])"
    r"|(?P<number>\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|"
    r"fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b|\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万亿]+)"
)


def key_markers(source: str) -> tuple[tuple[str, str], ...]:
    text = unicodedata.normalize("NFKC", source).casefold().replace("’", "'")
    return tuple((m.lastgroup or "", m[0]) for m in _MARKERS.finditer(text))


@dataclass
class _Revision:
    caption: CaptionTrace
    session: int
    generation: int
    markers: tuple[tuple[str, str], ...]


class FirstTranslationEngine(TracedEngine):
    """Yield shared MT after the first draft, optionally allowing one key correction."""

    def __init__(
        self,
        *,
        one_key_revision: bool = False,
        continuity: dict[Direction, DraftContinuity] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._one_key_revision = one_key_revision
        self._continuity = continuity or {}
        self.revision_outcomes = {
            d: {**dict.fromkeys(_PreviewOutcome, 0), "exception": 0} for d in Direction
        }
        self._available: dict[Direction, _Revision] = {}
        self.revision_attempts = dict.fromkeys(Direction, 0)
        self.published_revisions = dict.fromkeys(Direction, 0)
        self.skipped_revisions = dict.fromkeys(Direction, 0)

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
        # A pending sentence can span chunks. A new _PreviewState is not evidence
        # that the listener still needs a first translation for that sentence.
        revision = caption is not None and caption.translation is not None
        probe = self._continuity.get(direction)
        if revision:
            slot = self._available.get(direction)
            if (
                slot is None
                or slot.caption is not caption
                or slot.session != session
                or slot.generation != state.generation
                or slot.markers == key_markers(state.shown)
            ):
                state.retry = None
                self.skipped_revisions[direction] += 1
                if probe is not None:
                    probe.visit(session, state, attempted=False)
                return None
            self.revision_attempts[direction] += 1
            if probe is not None:
                probe.visit(session, state, attempted=True)
        try:
            result = super()._translate_preview(
                direction, state, session, caption, started, retry=retry
            )
        except Exception:
            # The preview loop tolerates transient errors. Do not lose that attempt.
            if revision:
                self.revision_outcomes[direction]["exception"] += 1
            raise
        if revision and result is not None:
            self.revision_outcomes[direction][result] += 1
        if not self._one_key_revision or caption is None or result != _PreviewOutcome.PUBLISHED:
            return result
        if revision:
            self.published_revisions[direction] += 1
            del self._available[direction]
        else:
            self._available[direction] = _Revision(
                caption, session, state.generation, key_markers(state.shown)
            )
        return result


@dataclass
class _Gaps:
    start: float | None = None
    recovered: list[int] = field(default_factory=list)
    interrupted: list[int] = field(default_factory=list)

    def finish(self, now: float, recovered: bool = False) -> None:
        if self.start is not None:
            samples = self.recovered if recovered else self.interrupted
            samples.append(round((now - self.start) * 1000))
            self.start = None

    def report(self) -> dict[str, object]:
        return {
            "recovered_ms": percentiles(self.recovered),
            "interrupted_ms": percentiles(self.interrupted),
            "interrupted": len(self.interrupted),
            "open": self.start is not None,
        }


class DraftContinuity:
    """Measure callback gaps, including how long a changed marker sequence survives."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[int, int] | None = None
        self._translated_source: str | None = None
        self._gaps = _Gaps()
        self._critical = _Gaps()
        self._pending: tuple[tuple[str, str], ...] = ()
        self._changes = dict.fromkeys(_MARKERS.groupindex, 0)
        self._preview_recoveries = 0
        self._reach = dict.fromkeys(("not_visited", "skipped_only", "attempted"), 0)
        self._current_reach = "not_visited"

    def visit(self, session: int, state: _PreviewState, *, attempted: bool) -> None:
        """Count each changed marker sequence once, even across retries or chunks."""
        with self._lock:
            if (
                self._critical.start is None
                or self._key != (session, state.generation)
                or self._pending != key_markers(state.shown)
                or self._current_reach == "attempted"
            ):
                return
            self._reach[self._current_reach] -= 1
            self._current_reach = "attempted" if attempted else "skipped_only"
            self._reach[self._current_reach] += 1

    def revision_coverage(self) -> dict[str, int]:
        with self._lock:
            return self._reach.copy()

    def record(self, update: CaptionUpdate) -> None:
        with self._lock:
            key = update.session, update.generation
            if self._key is not None and key < self._key:
                # A late final must not refill the newer draft.
                return
            now = time.monotonic()
            if key != self._key:
                self._gaps.finish(now)
                self._critical.finish(now)
                self._key = key
                self._translated_source = None
            markers = key_markers(update.source)
            if self._critical.start is not None and markers != self._pending:
                # Even a translated final cannot confirm a retracted number or polarity.
                self._critical.finish(now)
            if update.translation or update.final:
                if self._critical.start is not None and update.translation and not update.final:
                    self._preview_recoveries += 1
                self._critical.finish(now, bool(update.translation))
                self._gaps.finish(now, bool(update.translation))
                self._translated_source = None if update.final else update.source
            elif self._translated_source is not None:
                if self._gaps.start is None and self._translated_source != update.source:
                    self._gaps.start = now
                original = key_markers(self._translated_source)
                if markers != original and self._critical.start is None:
                    self._critical.start = now
                    self._current_reach = "not_visited"
                    self._reach[self._current_reach] += 1
                    self._pending = markers
                    for kind in self._changes:
                        before = [v for k, v in original if k == kind]
                        after = [v for k, v in markers if k == kind]
                        self._changes[kind] += int(before != after)

    def report(self) -> dict[str, object]:
        with self._lock:
            return {
                **self._gaps.report(),
                "key_changes": {
                    **self._critical.report(),
                    "by_kind": self._changes.copy(),
                    "preview_recoveries": self._preview_recoveries,
                },
            }
