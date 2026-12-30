"""Replay-only TTS instrumentation. No transcripts, synthesized bytes or sound device."""

from __future__ import annotations

import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

from scripts import benchmark_local as bench
from scripts import benchmark_local_tts as local
from scripts.replay_coverage import percentiles
from src.core.audio_player import _MAX_QUEUED_SECONDS, _TTS_SR
from src.engines.pipeline.engine import EconomyPipelineEngine, _TtsJob
from src.models.config import AppConfigModel
from src.models.enums import Direction


class Row(TypedDict):
    source: str
    caption: int
    final_ms: int
    queued_ms: int
    started_ms: int | None
    returned_ms: int | None
    samples: int
    status: str


@dataclass
class Segment:
    direction: Direction
    caption: int
    final: float
    queued: float
    started: float | None = None
    returned: float | None = None
    samples: int = 0
    status: str = "queued"


class VoiceQueue(queue.Queue[_TtsJob | None]):
    """Observe actual FIFO insertions and evictions under the queue's existing mutex."""

    def __init__(self, limit: int, worker: Callable[[], threading.Thread | None]) -> None:
        super().__init__(maxsize=limit)
        self.worker = worker
        self.finals: dict[Direction, list[float]] = {d: [] for d in Direction}
        self.segments: list[Segment] = []
        self.pending: deque[Segment] = deque()
        self.current: Segment | None = None
        self.peak = 0

    def caption(self, direction: Direction) -> None:
        with self.mutex:
            self.finals[direction].append(time.monotonic())

    def _put(self, item: _TtsJob | None) -> None:
        if item is not None:
            finals = self.finals[item.direction]
            seg = Segment(item.direction, len(finals), finals[-1], time.monotonic())
            self.segments.append(seg)
            self.pending.append(seg)
            self.peak = max(self.peak, len(self.pending))
        super()._put(item)

    def _get(self) -> _TtsJob | None:
        item = super()._get()
        if item is not None:
            seg = self.pending.popleft()
            if threading.current_thread() is self.worker():
                seg.status = "dequeued"
                self.current = seg
            else:
                # Snapshot precedes close(), so shutdown draining is never an eviction.
                seg.status = "evicted"
        return item

    def task_done(self) -> None:
        if threading.current_thread() is self.worker():
            with self.mutex:
                if self.current and self.current.status in ("dequeued", "synthesizing"):
                    self.current.status = "cancelled"
                self.current = None
        super().task_done()

    def audio(self, direction: Direction, pcm: bytes) -> None:
        with self.mutex:
            seg = self.current
            if not seg or seg.direction != direction or seg.status != "synthesizing":
                raise RuntimeError("语音回调无法与合成任务配对")
            seg.returned = time.monotonic()
            seg.samples = len(pcm) // 2
            seg.status = "delivered"

    def snapshot(self, origin: float) -> dict[str, object]:
        with self.mutex:
            end = time.monotonic()
            rows: list[Row] = []
            for seg in self.segments:
                rows.append(
                    {
                        "source": "en" if seg.direction == Direction.INBOUND else "zh",
                        "caption": seg.caption,
                        "final_ms": round(1000 * (seg.final - origin)),
                        "queued_ms": round(1000 * (seg.queued - origin)),
                        "started_ms": round(1000 * (seg.started - origin))
                        if seg.started is not None
                        else None,
                        "returned_ms": round(1000 * (seg.returned - origin))
                        if seg.returned is not None
                        else None,
                        "samples": seg.samples,
                        "status": seg.status,
                    }
                )
            counts = {
                "en" if d == Direction.INBOUND else "zh": len(v) for d, v in self.finals.items()
            }
            peak = self.peak
        end_ms = round(1000 * (end - origin))
        return {
            "end_ms": end_ms,
            "channels": {lang: channel_stats(rows, lang, count) for lang, count in counts.items()},
            "estimated_shared_playback": estimate_playback(rows, end_ms),
            "estimated_separate_playback": {
                lang: estimate_playback([row for row in rows if row["source"] == lang], end_ms)
                for lang in counts
            },
            "queue_limit": self.maxsize,
            "queue_peak": peak,
            "finals": counts,
            "segments": rows,
            "status": dict(Counter(str(s["status"]) for s in rows)),
        }


class VoiceProbe:
    """Wrap a verified local adapter; leave engine splitting and worker scheduling intact."""

    def __init__(self, config: AppConfigModel, model: local.Model) -> None:
        if config.economy_tts_backend != model:
            raise ValueError("语音评测模型与已选后端不一致")
        self.model = model
        self.signature = local.verify_files(model)
        self.runner = local.backend(config)
        self.queue: VoiceQueue
        self.origin = 0.0

    def attach(self, engine: EconomyPipelineEngine) -> None:
        self.queue = VoiceQueue(engine._tts_queue.maxsize, lambda: engine._tts_worker)
        engine._tts_queue = self.queue
        engine._callbacks.on_audio = self.queue.audio

    @property
    def configured(self) -> bool:
        return self.runner.ready()

    @property
    def warming_up(self) -> bool:
        return self.runner.loading()

    def start(self) -> None:
        self.runner.start()

    def stop(self) -> None:
        self.runner.stop()

    def warm(self) -> None:
        deadline = time.monotonic() + 120
        while self.warming_up and time.monotonic() < deadline:
            time.sleep(0.02)
        if self.warming_up or not self.configured:
            raise RuntimeError("离线语音未就绪")
        for lang in ("en", "zh"):
            pcm = self.runner.infer(bench.Sample(bench.lines(lang, bench.CORPUS)[0]))
            if not pcm or len(pcm) % 2 or not any(pcm):
                raise RuntimeError("离线语音预热失败")
        self.origin = time.monotonic()

    def synthesize(self, text: str, *, language: str) -> bytes | None:
        with self.queue.mutex:
            seg = self.queue.current
            if not seg:
                raise RuntimeError("缺少语音任务")
            target: local.Language = "zh" if seg.direction == Direction.INBOUND else "en"
            if language != target:
                raise RuntimeError("语音任务目标语言与方向不一致")
            seg.started = time.monotonic()
            seg.status = "synthesizing"
        line = bench.Line(id="tts", lang=target, text=text)
        pcm = self.runner.infer(bench.Sample(line))
        if not pcm or len(pcm) % 2 or not any(pcm):
            with self.queue.mutex:
                seg.status = "invalid_pcm"
            return None
        return pcm

    def report(self) -> dict[str, object]:
        data = self.queue.snapshot(self.origin)
        return {"model": self.model, "files_sha256": self.signature, **data}


def channel_stats(rows: list[Row], lang: str, finals: int) -> dict[str, object]:
    """Do not backfill a missing first clause with a later clause's PCM."""
    first: dict[int, Row] = {}
    enqueue: list[float] = []
    waits: list[float] = []
    synth: list[float] = []
    first_pcm: list[float] = []
    samples = 0
    for row in rows:
        if row["source"] != lang:
            continue
        first.setdefault(row["caption"], row)
        enqueue.append(row["queued_ms"] - row["final_ms"])
        start, end = row["started_ms"], row["returned_ms"]
        if start is not None:
            waits.append(start - row["queued_ms"])
        if start is not None and end is not None:
            synth.append(end - start)
            samples += row["samples"]
            if first[row["caption"]] is row:
                first_pcm.append(end - row["final_ms"])
    return {
        "without_job": finals - len(first),
        "without_first_pcm": finals - len(first_pcm),
        "final_to_first_pcm_ms": percentiles(first_pcm),
        "final_to_queue_ms": percentiles(enqueue),
        "queue_wait_ms": percentiles(waits),
        "start_to_callback_ms": percentiles(synth),
        "audio_s": round(samples / _TTS_SR, 3),
    }


def estimate_playback(
    rows: list[Row], end_ms: int, *, on_start: Callable[[Row, int], None] | None = None
) -> dict[str, object]:
    """Counterfactual single 1x output, not sound-card observations.

    Like AudioPlayer.play(), cap only waiting audio. Never interrupt a playing
    segment and accept one oversized segment when the waiting queue is empty.
    The optional observer sees retained rows and their start times in samples.
    """
    limit = round(_MAX_QUEUED_SECONDS * _TTS_SR)
    waiting: deque[tuple[int, Row]] = deque()
    playing_until = queued = peak = arrivals_busy = 0
    first: dict[tuple[str, int], Row] = {}
    delivered: Counter[tuple[str, int]] = Counter()
    evicted: Counter[tuple[str, int]] = Counter()
    dropped: Counter[str] = Counter()
    lost = lost_first = 0
    waits: list[float] = []
    first_starts: list[float] = []

    def play(arrival: int, row: Row) -> None:
        nonlocal playing_until
        start = max(playing_until, arrival)
        if on_start is not None:
            on_start(row, start)
        waits.append(1000 * (start - arrival) / _TTS_SR)
        if first[row["source"], row["caption"]] is row:
            first_starts.append(1000 * start / _TTS_SR - row["final_ms"])
        playing_until = start + row["samples"]

    # Integer sample clock avoids repeated rounding when many short clauses join.
    for row in rows:
        key = row["source"], row["caption"]
        first.setdefault(key, row)
        at = row["returned_ms"]
        if at is None:
            continue
        delivered[key] += 1
        now = round(at * _TTS_SR / 1000)
        while waiting and playing_until <= now:
            arrival, ready = waiting.popleft()
            queued -= ready["samples"]
            play(arrival, ready)
        if playing_until <= now:
            play(now, row)
            continue
        arrivals_busy += 1
        while waiting and queued + row["samples"] > limit:
            _, stale = waiting.popleft()
            queued -= stale["samples"]
            lost += stale["samples"]
            dropped[stale["source"]] += 1
            stale_key = stale["source"], stale["caption"]
            evicted[stale_key] += 1
            if first[stale_key] is stale:
                lost_first += 1
        waiting.append((now, row))
        queued += row["samples"]
        peak = max(peak, queued)
    # Project the drain of already delivered PCM only, without any further arrivals.
    for arrival, ready in waiting:
        play(arrival, ready)
    # Count playback losses only, never attribute upstream synthesis failures to the player.
    whole = sum(count == delivered[key] for key, count in evicted.items())
    return {
        "waiting_cap_s": _MAX_QUEUED_SECONDS,
        "arrivals_while_busy": arrivals_busy,
        "waiting_peak_s": round(peak / _TTS_SR, 3),
        "dropped_by_source": dict(dropped),
        "dropped_s": round(lost / _TTS_SR, 3),
        "captions_fully_dropped": whole,
        "captions_partly_dropped": len(evicted) - whole,
        "first_clauses_dropped": lost_first,
        "final_to_retained_first_start_ms": percentiles(first_starts),
        "retained_wait_ms": percentiles(waits),
        "remaining_s": round(max(0.0, playing_until / _TTS_SR - end_ms / 1000), 3),
    }
