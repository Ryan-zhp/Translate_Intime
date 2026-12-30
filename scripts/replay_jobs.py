"""Freeze worker boundaries without persisting waveforms or recognition text."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from typing import Any

from src.core.latency import CaptionTrace, WriteMetrics
from src.engines.pipeline.engine import _ASR_OVERLAP_BYTES, EconomyPipelineEngine, _Job
from src.models.enums import Direction


@dataclass(frozen=True)
class Boundary:
    end_byte: int  # Exclusive, in the gated stream; excludes re-used context.
    overlap_bytes: int
    mid_speech: bool
    session: int
    decode_sha256: str  # Includes context, before backend-specific preprocessing.


@dataclass
class JobTrace:
    boundaries: list[Boundary] = field(default_factory=list)
    incomplete: bool = False
    _digest: Any = field(default_factory=hashlib.sha256, repr=False)

    def append(self, job: _Job, overlap: bytes) -> None:
        start = self.boundaries[-1].end_byte if self.boundaries else 0
        self._digest.update(job.pcm)
        self.boundaries.append(
            Boundary(
                start + len(job.pcm),
                len(overlap),
                job.mid_speech,
                job.session,
                hashlib.sha256(overlap + job.pcm).hexdigest(),
            )
        )

    def report(self, sent_digest: str, ranges: list[tuple[int, int]]) -> dict[str, object]:
        return {
            "complete": not self.incomplete and self._digest.hexdigest() == sent_digest,
            "sent_ranges": ranges,
            "boundaries": [asdict(b) for b in self.boundaries],
        }


@dataclass(frozen=True)
class _LastChunk:
    trace: CaptionTrace
    queued: float
    recognized: float
    chunks: int

    def split(self) -> dict[str, int] | None:
        """Partition the final-only boundary wait, never the preview retry path."""
        trace = self.trace
        source, commit = trace.source, trace.committed
        if (
            trace.translation is not None
            or source is None
            or commit is None
            or not 0 <= trace.started <= source <= commit < math.inf
            or not trace.started <= self.queued <= self.recognized <= commit
            or self.chunks < 1
        ):
            return None

        def ms(at: float) -> int:
            return round((max(source, at) - trace.started) * 1000)

        return {
            "chunks": self.chunks,
            "to_last_enqueue_ms": ms(self.queued) - ms(source),
            "last_job_ms": ms(self.recognized) - ms(self.queued),
            "to_commit_ms": ms(commit) - ms(self.recognized),
        }


class ReplayMetrics(WriteMetrics):
    """Join the last contributing ASR job to a delivered single sentence by identity."""

    def __init__(self) -> None:
        super().__init__()
        self._chunks: dict[Direction, OrderedDict[int, _LastChunk]] = {
            d: OrderedDict() for d in Direction
        }
        self._boundaries: dict[Direction, deque[dict[str, int] | None]] = {
            d: deque(maxlen=200) for d in Direction
        }

    def buffered(self, direction: Direction, session: int, chunk: _LastChunk) -> None:
        with self._lock:
            if session != self._sessions[direction]:
                return
            chunks = self._chunks[direction]
            chunks[id(chunk.trace)] = chunk
            if len(chunks) > 200:
                chunks.popitem(last=False)

    def record_caption(
        self, direction: Direction, session: int, trace: CaptionTrace, final: float
    ) -> None:
        super().record_caption(direction, session, trace, final)
        with self._lock:
            if session != self._sessions[direction]:
                return
            chunk = self._chunks[direction].pop(id(trace), None)
            translation = final if trace.translation is None else trace.translation
            if (
                trace.source is None
                or not 0 <= trace.started <= trace.source <= translation <= final < math.inf
            ):
                return
            # Keep the same 200-caption horizon as WriteMetrics, not 200 finals
            # plus however many successful previews occurred between them.
            split = chunk.split() if chunk is not None else None
            path = trace.first_translation(final) if split is not None else None
            if split is not None and path is not None:
                split["translation_ms"] = round((final - trace.started) * 1000)
                split["boundary_ms"] = path.prefix_or_boundary_ms
            else:
                split = None
            self._boundaries[direction].append(split)

    def reset(self, direction: Direction) -> None:
        super().reset(direction)
        with self._lock:
            self._chunks[direction].clear()
            self._boundaries[direction].clear()

    def boundaries(self, direction: Direction) -> list[dict[str, int]]:
        with self._lock:
            return [row.copy() for row in self._boundaries[direction] if row is not None]


class TracedEngine(EconomyPipelineEngine):
    """One worker owns each direction. Read traces only after joining the workers."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.traces = {d: JobTrace() for d in Direction}

    def _buffer_recognized_text(self, job: _Job, text: str, *, overlap: bool = False) -> None:
        super()._buffer_recognized_text(job, text, overlap=overlap)
        metrics = self._callbacks.write_metrics
        pending = self._pending_text.get(job.direction)
        if (
            isinstance(metrics, ReplayMetrics)
            and pending is not None
            and pending.caption is not None
            and job.queued_at is not None
        ):
            metrics.buffered(
                job.direction,
                pending.session,
                _LastChunk(pending.caption, job.queued_at, pending.updated_at, pending.chunk_count),
            )

    def _process_job(self, job: _Job, *, retry: bool = False) -> None:
        # A retry is a second attempt on the same captured bytes, not a new job.
        if retry or self._stale_text(job.direction, job.session):
            self.traces[job.direction].incomplete = True
        else:
            self.traces[job.direction].append(job, self._asr_audio_tail[job.direction])
        super()._process_job(job, retry=retry)
        if job.direction in self._deferred_asr_jobs:
            self.traces[job.direction].incomplete = True


def restore_jobs(pcm: bytes, channel: dict, *, tail_ms: int) -> list[bytes]:
    """Rebuild the exact inputs or fail before scoring any job. No model or clock needed."""
    if not 3000 <= tail_ms <= 30000:
        raise ValueError("尾部时长无效")
    trace = channel["job_trace"]
    if (
        trace["complete"] is not True
        or hashlib.sha256(hashlib.sha256(pcm).digest()).hexdigest() != channel["sha256"]
    ):
        raise ValueError("作业未排空或原始音频不匹配")
    gated = bytearray()
    previous = 0
    for start, end in trace["sent_ranges"]:
        if not previous <= start < end <= len(pcm) or start % 2 or end % 2:
            raise ValueError("门控区间无效")
        gated.extend(pcm[start:end])
        previous = end
    boundaries = [Boundary(**entry) for entry in trace["boundaries"]]
    size = boundaries[-1].end_byte if boundaries else 0
    # sent_ranges stops at the WAV end; the scheduler pads the last frame and tail.
    if not 0 <= size - len(gated) <= tail_ms * 32 + 1279:
        raise ValueError("尾部填充长度无效")
    gated.extend(bytes(size - len(gated)))
    if hashlib.sha256(gated).hexdigest() != channel["sent_sha256"]:
        raise ValueError("门控音频不匹配")
    jobs = []
    start = 0
    prev = None
    for boundary in boundaries:
        end, overlap = boundary.end_byte, boundary.overlap_bytes
        if not start < end <= size or end % 2 or not 0 <= overlap <= start or overlap % 2:
            raise ValueError("作业边界无效")
        if overlap and (
            not prev
            or not prev.mid_speech
            or prev.session != boundary.session
            or overlap > min(_ASR_OVERLAP_BYTES, len(jobs[-1]))
        ):
            raise ValueError("跨会话或非硬切重叠")
        chunk = bytes(gated[start - overlap : end])
        if hashlib.sha256(chunk).hexdigest() != boundary.decode_sha256:
            raise ValueError("作业音频不匹配")
        jobs.append(chunk)
        start, prev = end, boundary
    return jobs
