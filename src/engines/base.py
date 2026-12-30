"""Shared contracts for translation engines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from src.core.latency import AudioTrace, WriteMetrics
from src.models.enums import Direction

EngineMode = Literal["volc", "economy"]


@dataclass(frozen=True, slots=True)
class CaptionUpdate:
    """One atomic local caption. Generation is scoped to a direction and session."""

    session: int
    generation: int
    source: str
    translation: str = ""
    final: bool = False
    source_at: float | None = None


@dataclass
class EngineCallbacks:
    """Pipeline-owned callbacks; engines only own transport."""

    on_source_text: Callable[[Direction, str, bool], None]
    on_translated_text: Callable[[Direction, str, bool], None]
    on_audio: Callable[[Direction, bytes], None]
    on_error: Callable[[str], None]
    on_status: Callable[[str], None]
    on_usage: Callable[[str, dict[str, Any]], None]
    on_engine_status: Callable[[Direction, str, str], None]
    should_defer_rotate: Callable[[Direction], bool]
    # The engine can no longer serve this direction (e.g. reconnects exhausted).
    on_channel_lost: Callable[[Direction, str], None] | None = None
    write_metrics: WriteMetrics | None = None
    on_traced_audio: Callable[[Direction, bytes, AudioTrace], None] | None = None
    # Split callbacks remain available for streaming transports and legacy consumers.
    on_caption: Callable[[Direction, CaptionUpdate], None] | None = None
    # Continuations and multi-sentence chunks have a session but no first-write trace.
    on_session_audio: Callable[[Direction, bytes, int], None] | None = None


class TranslationEngine(Protocol):
    """Transport adapter: one engine instance may serve both directions."""

    @property
    def engine_id(self) -> EngineMode: ...

    @property
    def active_directions(self) -> frozenset[Direction]: ...

    def start_direction(self, direction: Direction, *, play_voice: bool = False) -> bool: ...

    def stop_direction(self, direction: Direction) -> None: ...

    def send_pcm(self, direction: Direction, pcm: bytes) -> None: ...

    def close(self) -> None: ...
