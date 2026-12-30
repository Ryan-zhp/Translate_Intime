"""Offline scheduling probe: python -m scripts.soak_duplex --seconds 120.

Real economy workers, fake ASR/MT. No sound devices, model downloads or TTS.
Submit a 400 ms utterance every 100 ms per direction (4x audio time).
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import deque
from tempfile import TemporaryDirectory

import psutil

from src.engines.base import EngineCallbacks
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.models.config import AppConfigModel
from src.models.enums import Direction


class SimulatedAsr:
    configured = True
    warming_up = False

    def __init__(self, direction: Direction) -> None:
        self.direction = direction
        self.calls = 0
        self.stall = False
        self.started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def recognize(self, pcm: bytes, *, language: str) -> str:
        self.calls += 1
        time.sleep(0.32 if self.stall else 0.015)
        self.stall = False
        return f"Check point {self.direction.value} {self.calls}"


class SimulatedMt:
    configured = True
    warming_up = False
    started = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def translate(self, text: str, *, source_lang: str, target_lang: str) -> str:
        time.sleep(0.005)
        return f"译文 {text}"


def ignore(*args: object) -> None:
    pass


def run(seconds: int, log_dir: str) -> None:
    process = psutil.Process()
    directions = (Direction.INBOUND, Direction.OUTBOUND)
    models = {d: SimulatedAsr(d) for d in directions}
    mt = SimulatedMt()
    pending = {d: deque() for d in directions}
    latency = {d: [] for d in directions}
    errors: list[str] = []
    initial_threads = set(threading.enumerate())

    def translated(direction: Direction, text: str, final: bool) -> None:
        if final:
            if not pending[direction]:
                errors.append("unexpected final")
                return
            seq, stamp = pending[direction].popleft()
            if text != f"译文 Check point {direction.value} {seq}":
                errors.append(f"{direction.value}: expected {seq}, got {text!r}")
            latency[direction].append((time.monotonic() - stamp) * 1000)

    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=log_dir,
            translation_mode="economy",
            economy_asr_backend="local",
            economy_mt_backend="nllb",
        ),
        callbacks=EngineCallbacks(
            on_source_text=ignore,
            on_translated_text=translated,
            on_audio=ignore,
            on_error=errors.append,
            on_status=ignore,
            on_usage=ignore,
            on_engine_status=ignore,
            should_defer_rotate=lambda _: False,
        ),
        asr=models,
        mt=mt,
    )
    queues = [lane.jobs for lane in engine._lanes]
    all_queues = [*queues, engine._mt_jobs]
    pcm = b"\x00\x01" * 6400
    steps = seconds * 10
    try:
        for d in directions:
            if not engine.start_direction(d):
                raise RuntimeError(errors)
        start = time.monotonic()
        peak_queue = peak_jobs = 0
        for tick in range(steps):
            if tick == steps // 2:
                engine.stop_direction(Direction.INBOUND)
                if not engine.start_direction(Direction.INBOUND):
                    raise RuntimeError("restart failed")
            if tick == steps // 4:
                models[Direction.INBOUND].stall = True
            for d in directions:
                pending[d].append((tick + 1, time.monotonic()))
                engine.send_pcm(d, pcm)
                engine.finish_utterance(d)
            peak_queue = max(peak_queue, *(q.qsize() for q in queues))
            peak_jobs = max(peak_jobs, *(q.unfinished_tasks for q in queues))
            time.sleep(max(0, start + (tick + 1) / 10 - time.monotonic()))
            if (tick + 1) % (steps // 5) == 0:
                deadline = time.monotonic() + 3
                while any(q.unfinished_tasks for q in all_queues) and time.monotonic() < deadline:
                    time.sleep(0.005)
                report = {
                    "seconds": round(time.monotonic() - start, 2),
                    "rss_mib": round(process.memory_info().rss / 2**20, 2),
                    "threads_added": len(set(threading.enumerate()) - initial_threads),
                    "peak_queue_per_lane": peak_queue,
                    "peak_jobs_per_lane": peak_jobs,
                    "remaining_jobs": sum(q.unfinished_tasks for q in all_queues),
                }
                for d in directions:
                    samples = sorted(latency[d])
                    report[d.value] = {
                        "n": len(samples),
                        "max_ms": round(samples[-1], 2) if samples else None,
                        "p50_p95_ms": [
                            round(samples[math.ceil(p * len(samples)) - 1], 2) for p in (0.5, 0.95)
                        ]
                        if samples
                        else [],
                    }
                    if pending[d] or len(samples) != steps // 5:
                        errors.append(f"{d.value}: incomplete window")
                    latency[d].clear()
                print(json.dumps(report), flush=True)
                if errors or report["remaining_jobs"]:
                    raise RuntimeError(errors[:3] or "queue not drained")
                peak_queue = peak_jobs = 0
    finally:
        engine.close()
    remaining = [t.name for t in set(threading.enumerate()) - initial_threads]
    if (
        remaining
        or any(m.started for m in [*models.values(), mt])
        or any(q.unfinished_tasks for q in all_queues)
    ):
        raise RuntimeError(f"resources not released: {remaining}")
    print(
        json.dumps({"finals": steps * 2, "threads_remaining": remaining, "backends_stopped": True})
    )


if __name__ == "__main__":
    from loguru import logger

    logger.disable("src.engines.pipeline.engine")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    if args.seconds < 5:
        parser.error("use at least 5 seconds")
    with TemporaryDirectory() as root:
        run(args.seconds, root)
