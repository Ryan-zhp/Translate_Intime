"""Offline, wall-clock PCM replay through Silero and the economy subtitle workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import threading
import time
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import median

import psutil

from scripts import benchmark_local as bench
from scripts.first_chunk_probe import FirstChunkEngine
from scripts.preview_probe import DraftContinuity, FirstTranslationEngine
from scripts.replay_coverage import clip_report, percentiles
from scripts.replay_jobs import ReplayMetrics, TracedEngine
from src.core.latency import CaptionSample, WriteMetrics
from src.core.silero_vad import SILERO_VAD_SHA256, SileroVadEngine, default_model_path
from src.core.speech_gate import SpeechGate
from src.engines.base import CaptionUpdate, EngineCallbacks
from src.engines.pipeline.engine import EconomyPipelineEngine, build_channel_asr
from src.engines.pipeline.model_catalog import supports_asr_language
from src.engines.pipeline.model_sources import asr_source
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.logger import logger

FRAME = 1280  # 40 ms of mono 16 kHz PCM16
VAD_TIMINGS = ("vad_open_ms", "vad_hangover_ms", "vad_preroll_ms")
TIMINGS = (
    *VAD_TIMINGS,
    "economy_utterance_silence_ms",
    "economy_sentence_pause_ms",
    "economy_sentence_max_wait_ms",
    "economy_utterance_soft_split_ms",
)
LANG = {Direction.INBOUND: "en", Direction.OUTBOUND: "zh"}


@dataclass
class Window:
    pcm: bytes
    line: bench.Line | None
    source: float | None = None
    translation: float | None = None
    final: float | None = None
    outputs: list[str] = field(default_factory=list, repr=False)
    committed: list[str] = field(default_factory=list, repr=False)
    committed_ms: list[int] = field(default_factory=list, repr=False)
    sent_ranges: list[tuple[int, int]] = field(default_factory=list, repr=False)
    _worker: threading.local = field(
        default_factory=threading.local, init=False, repr=False, compare=False
    )
    stream_lang: str | None = None
    sent_digest: str = ""
    openings: int = 0
    previews: int = 0
    cancellations_ms: list[int] = field(default_factory=list, repr=False)
    noise_callbacks: list[dict[str, int | bool]] | None = None
    sent: int = 0
    finals: int = 0
    longest_gap: float = 0.0
    captions: tuple[CaptionSample, ...] = ()
    start_delay_ms: int = 0

    def record(self, elapsed: float, text: str, *, translated: bool, final: bool) -> None:
        # The final worker sends a source immediately before MT. Concurrent preview
        # callbacks run on a different thread and must not replace that source.
        scoring = self.line is not None or self.stream_lang is not None
        if final and not translated and not text.strip():
            self.cancellations_ms.append(round(elapsed * 1000))
        if not translated and scoring:
            self._worker.source = text
        if not text.strip():
            return
        if not translated:
            if self.source is None:
                self.source = elapsed
            return
        if self.noise_callbacks is not None:
            self.noise_callbacks.append({"at_ms": round(1000 * elapsed), "final": final})
        if not final:
            self.previews += 1
        if self.translation is None:
            self.translation = elapsed
        if final:
            self.longest_gap = max(self.longest_gap, elapsed - (self.final or 0.0))
            self.final = elapsed
            self.finals += 1
            if scoring and (source := getattr(self._worker, "source", "")).strip():
                self.committed.append(source)
                self.committed_ms.append(round(elapsed * 1000))
                self._worker.source = ""
            if self.line is not None and self.line.checks:
                self.outputs.append(text)


def windows(items: list[bench.Sample], continuous: bool) -> list[Window]:
    if continuous:
        return [
            Window(
                bytes(4 * FRAME).join(i.pcm for i in items), None, stream_lang=items[0].line.lang
            )
        ]
    return [Window(i.pcm, i.line) for i in items]


def repeat_streams(tracks: dict[Direction, list[Window]], cycles: int) -> None:
    """Align cycles without resetting the gate, engine, or session between them."""
    if cycles == 1:
        return
    if not 2 <= cycles <= 60 or any(len(t) != 1 or t[0].line is not None for t in tracks.values()):
        raise ValueError("重复回放仅支持连续模式，最多 60 轮")
    stride = max(len(t[0].pcm) for t in tracks.values()) + 4 * FRAME
    if stride * cycles * len(tracks) > 128 * 1024**2:
        raise ValueError("连续回放超过 128 MiB")
    for track in tracks.values():
        pcm = track[0].pcm
        track[0].pcm = pcm.ljust(stride, b"\0") * (cycles - 1) + pcm


def checkpoint(
    batch: dict[Direction, Window],
    engine: EconomyPipelineEngine,
    metrics: WriteMetrics,
    elapsed: float,
    cpu: float,
    rss: int,
) -> dict[str, object]:
    channels = {}
    for d, row in batch.items():
        lane = engine._lane[d]
        with lane.jobs.mutex:
            pending = [job for job in lane.jobs.queue if job is not None and job.direction == d]
        samples = metrics.captions(d)
        local_elapsed = max(0.0, elapsed - row.start_delay_ms / 1000)
        gap = max(0.0, local_elapsed - (row.final or 0.0))
        channels[LANG[d]] = {
            "finals": row.finals,
            "queued": len(pending),
            "lane_busy": lane.busy.is_set(),
            "buffered": bool(engine._buffers[d].has_audio),
            "pending_text": d in engine._pending_text,
            "deferred_asr": d in engine._deferred_asr_jobs,
            "waiting_for_mt": lane.waiting_for_mt.is_set(),
            "mt_outstanding": engine.pending_translations(d),
            "last_caption_ms": samples[-1].final_ms if samples else None,
            "since_final_ms": round(1000 * gap),
            "max_gap_ms": round(1000 * max(row.longest_gap, gap)),
        }
    return {
        "elapsed_s": round(elapsed, 2),
        "cpu_s": round(cpu, 2),
        "rss_mib": round(rss / 1024**2, 1),
        "channels": channels,
    }


def summary(rows: list[Window]) -> dict[str, object]:
    result: dict[str, object] = {
        "sha256": hashlib.sha256(
            b"".join(hashlib.sha256(w.pcm).digest() for w in rows)
        ).hexdigest(),
        "sent_ms": round(sum(w.sent for w in rows) / 32),
        "final_callbacks": sum(w.finals for w in rows),
        "preview_callbacks": sum(w.previews for w in rows),
        "gate_openings": sum(w.openings for w in rows),
    }
    for name, values in {
        "first_source": [w.source for w in rows if w.source is not None],
        "first_translation": [w.translation for w in rows if w.translation is not None],
        "last_final": [w.final for w in rows if w.final is not None],
        "after_wav": [w.final - len(w.pcm) / 32000 for w in rows if w.final is not None],
    }.items():
        result[f"{name}_count"] = len(values)
        result[f"{name}_ms_p50"] = round(1000 * median(values)) if values else None
        result[f"{name}_ms_p95"] = (
            round(1000 * sorted(values)[math.ceil(0.95 * len(values)) - 1]) if values else None
        )
    if rows[0].line is not None:
        result.update(
            windows=len(rows),
            gate_closed=sum(not w.sent for w in rows),
            no_final=sum(not w.finals for w in rows),
        )
        unpaired = sum(w.finals - len(w.committed) for w in rows)
        result["unpaired_finals"] = unpaired
        if not unpaired:
            errors = total = 0
            for row in rows:
                assert row.line is not None
                ref = bench.units(row.line.text, row.line.lang)
                errors += bench.edits(ref, bench.units(" ".join(row.committed), row.line.lang))
                total += len(ref)
            result.update(
                source_metric="WER" if rows[0].line.lang == "en" else "CER",
                source_errors=errors,
                source_units=total,
                source_error_rate=round(errors / total, 5) if total else None,
            )
        scored = [w for w in rows if w.line is not None and w.line.checks]
        if scored:
            result.update(
                checks_total=len(scored),
                checks_passed=sum(
                    bool(w.outputs)
                    and w.line is not None
                    and bench.matches(w.line, " ".join(w.outputs))
                    for w in scored
                ),
            )
    return result


def stream_score(
    row: Window, items: list[bench.Sample], cycles: int, *, commands: bool = False
) -> dict[str, object]:
    """Score the entire delivered source, not artificial per-clip boundaries."""
    result: dict[str, object] = {"sent_sha256": row.sent_digest}
    if row.noise_callbacks is not None:
        # Time of delivery, not forced alignment to whichever clip is playing.
        result["noise_translation_callbacks"] = row.noise_callbacks
        result["noise_cancellations_ms"] = row.cancellations_ms
    if row.stream_lang is None or row.finals != len(row.committed):
        return {**result, "stream_score_skipped": "unpaired"}
    lang = row.stream_lang
    reference = bench.units(" ".join(i.line.text for i in items), lang) * cycles
    delivered = bench.units(" ".join(row.committed), lang)
    # The rolling edit-distance implementation is quadratic. Bound soak-report work.
    if not reference:
        return {**result, "stream_score_skipped": "no_reference"}
    if max(len(reference), len(delivered)) > 4000:
        return {**result, "stream_score_skipped": "size"}
    if cycles == 1 and len(row.committed_ms) == row.finals:
        coverage = clip_report(items, row.sent_ranges, row.committed, row.committed_ms, 4 * FRAME)
        if commands:
            from scripts.benchmark_commands import command_diagnostics, command_report

            result["command_energy"], result["command_loss_position"] = command_diagnostics(
                items, row.sent_ranges, 4 * FRAME
            )
            result["speech_commands"] = command_report(
                items, coverage["clips"], row.committed, row.committed_ms
            )
        else:
            result["coverage"] = coverage
    errors = bench.edits(reference, delivered)
    # A repeated callout can be intentional. Report, never filter, adjacent
    # normalized repeats; raw captions remain in memory only.
    normalized = [bench.units(text, lang) for text in row.committed]
    result.update(
        adjacent_source_repeats=sum(
            bool(left) and left == right for left, right in pairwise(normalized)
        ),
        stream_metric="WER" if lang == "en" else "CER",
        stream_errors=errors,
        stream_units=len(reference),
        stream_error_rate=round(errors / len(reference), 5),
    )
    return result


def gate_for(direction: Direction, path: Path, config: AppConfigModel) -> SpeechGate:
    model = SileroVadEngine(path)
    model._load_background()
    if not model.is_available():
        raise RuntimeError("Silero 未就绪")
    return SpeechGate.from_config(
        config, "game" if direction == Direction.INBOUND else "mic", silero_engine=model
    )


def has_unfinished_work(engine: EconomyPipelineEngine, batch: dict[Direction, Window]) -> bool:
    """An idle worker can still be waiting for a phrase boundary or a model retry."""
    return any(
        engine._lane[d].has_priority_work()
        or engine.pending_translations(d)
        or engine._buffers[d].has_audio
        or d in engine._pending_text
        or d in engine._deferred_asr_jobs
        for d in batch
    )


def replay(
    tracks: dict[Direction, list[Window]],
    gates: dict[Direction, SpeechGate],
    engine: EconomyPipelineEngine,
    metrics: WriteMetrics,
    active: dict[Direction, tuple[Window, float]],
    *,
    tail_ms: int = 3000,
    drain_ms: int = 0,
) -> dict[str, object]:
    process = psutil.Process()
    rss = late = 0
    checkpoints = []
    boundaries = []
    mt_peak = {LANG[d]: 0 for d in tracks}
    queue_peak = {LANG[d]: 0 for d in tracks}
    unfinished_windows = 0
    psutil.cpu_percent(interval=None)  # Prime this thread before timing the host.
    start = time.monotonic()
    cpu = time.process_time()
    for index in range(len(next(iter(tracks.values())))):
        batch = {d: track[index] for d, track in tracks.items()}
        for d in batch:
            metrics.reset(d)  # A late worker must not attribute a previous job to this window.
        origin = time.monotonic()
        # The scheduler runs on one clock; callback and coverage times are track-local.
        active.update({d: (row, origin + row.start_delay_ms / 1000) for d, row in batch.items()})
        size = max(len(row.pcm) + 32 * row.start_delay_ms for row in batch.values())
        gate_end = max(len(row.pcm) for row in batch.values()) + 32 * tail_ms
        end = size + 32 * tail_ms
        sent_hash = {d: hashlib.sha256() for d in batch}
        for offset in range(0, end, FRAME):
            deadline = origin + (offset + FRAME) / 32000
            time.sleep(max(0, deadline - time.monotonic()))
            for d, row in batch.items():
                # Never warm the delayed VAD with synthetic leading silence, or
                # feed extra trailing frames to the other gate just because we shifted.
                local = offset - 32 * row.start_delay_ms
                if not 0 <= local < gate_end:
                    continue
                frame = row.pcm[local : local + FRAME].ljust(FRAME, b"\0")
                result = gates[d].process(frame)
                if gates[d].backend != "silero":
                    raise RuntimeError("Silero 回退")
                if result.passed:
                    row.openings += int(result.opened_now)
                    data = result.preroll + frame
                    engine.send_pcm(d, data)
                    if row.stream_lang is not None:
                        start_byte = max(0, local - len(result.preroll))
                        end_byte = min(len(row.pcm), local + FRAME)
                        if start_byte < end_byte:
                            if row.sent_ranges and row.sent_ranges[-1][1] >= start_byte:
                                start_byte = row.sent_ranges.pop()[0]
                            row.sent_ranges.append((start_byte, end_byte))
                    sent_hash[d].update(data)
                    row.sent += len(data)
            if isinstance(engine, FirstChunkEngine):
                engine.sample_chunk()
            # Count each direction separately even when both share a worker.
            for d in tracks:
                jobs = engine._lane[d].jobs
                with jobs.mutex:
                    depth = sum(job is not None and job.direction == d for job in jobs.queue)
                queue_peak[LANG[d]] = max(queue_peak[LANG[d]], depth)
                mt_peak[LANG[d]] = max(mt_peak[LANG[d]], engine.pending_translations(d))
            late += time.monotonic() - deadline >= 0.04
            current_rss = process.memory_info().rss
            rss = max(rss, current_rss)
            if all(row.line is None for row in batch.values()) and (
                (offset + FRAME) % (30 * 32000) == 0
                or offset + FRAME >= end
                or offset < size + 3000 * 32 <= offset + FRAME
            ):
                checkpoints.append(
                    checkpoint(
                        batch,
                        engine,
                        metrics,
                        time.monotonic() - origin,
                        time.process_time() - cpu,
                        current_rss,
                    )
                )
        for d, row in batch.items():
            row.sent_digest = sent_hash[d].hexdigest()
        busy = has_unfinished_work(engine, batch)
        if busy:
            unfinished_windows += 1
        if drain_ms:
            # Keep the same session alive, without feeding additional silence to the VAD.
            counts = {d: row.finals for d, row in batch.items()}
            buffered = {d: engine._buffers[d].has_audio for d in batch}
            pending = {d: d in engine._pending_text for d in batch}
            time.sleep(drain_ms / 1000)
            rss = max(rss, process.memory_info().rss)
            boundaries.append(
                {
                    "window": index + 1,
                    "busy_before": busy,
                    "busy_after": has_unfinished_work(engine, batch),
                    "channels": {
                        LANG[d]: {
                            "sent_sha256": sent_hash[d].hexdigest(),
                            "sent_ms": round(row.sent / 32),
                            "buffered_before": buffered[d],
                            "pending_before": pending[d],
                            "finals_before": counts[d],
                            "finals_after": row.finals,
                            "last_after_wav_ms": round(1000 * (row.final - len(row.pcm) / 32000))
                            if row.final is not None
                            else None,
                        }
                        for d, row in batch.items()
                    },
                }
            )
        for d, row in batch.items():
            row.captions = metrics.captions(d)
        active.clear()
    return {
        "wall_s": round(time.monotonic() - start, 2),
        "host_cpu_percent": psutil.cpu_percent(interval=None),
        **(
            {"final_only_boundaries": {LANG[d]: metrics.boundaries(d) for d in tracks}}
            if isinstance(metrics, ReplayMetrics)
            else {}
        ),
        "cpu_s": round(time.process_time() - cpu, 2),
        "max_sampled_rss_mib": round(rss / 1024**2, 1),
        "late_frames": late,
        "queue_peak": queue_peak,
        "mt_outstanding_peak": mt_peak,
        "unfinished_windows": unfinished_windows,
        "drain_ms": drain_ms,
        "boundaries": boundaries,
        "checkpoints": checkpoints,
        "inference": {LANG[d]: engine.inference.profile(d) for d in tracks},
        "latency_ms": {
            LANG[d]: {
                "stages": {k: percentiles(v) for k, v in engine.inference.durations_ms(d).items()},
                "translation_preview": translation_preview_stats(track),
                "caption_pipeline": caption_pipeline_trace(track),
                "caption_from_first_pcm": {
                    key: percentiles([getattr(c, key) for w in track for c in w.captions])
                    for key in ("source_ms", "translation_ms", "final_ms")
                },
            }
            for d, track in tracks.items()
        },
    }


def first_translation_trace(track: list[Window]) -> dict[str, object]:
    """Only report stages of the path that actually delivered the first translation."""
    samples = [c for w in track for c in w.captions]
    rows = [
        {
            "preview": c.had_translation_preview,
            "source_ms": c.source_ms,
            **asdict(c.breakdown),
            "translation_ms": c.translation_ms,
        }
        for c in samples
        if c.breakdown is not None
    ]
    return {"eligible": len(samples), "missing": len(samples) - len(rows), "rows": rows}


def caption_pipeline_trace(track: list[Window]) -> dict[str, object]:
    """Export only observed per-caption pipeline stages; missing values stay null."""
    samples = [c for w in track for c in w.captions]
    rows = []
    for sample in samples:
        if sample.pipeline is None:
            continue
        rows.append(
            {
                "source_ms": sample.source_ms,
                "translation_ms": sample.translation_ms,
                "complete": sample.pipeline.complete,
                **asdict(sample.pipeline),
            }
        )
    return {
        "eligible": len(samples),
        "observed": len(rows),
        "missing": len(samples) - len(rows),
        "complete": sum(1 for row in rows if row["complete"]),
        "partial": sum(1 for row in rows if not row["complete"]),
        "rows": rows,
    }


def translation_preview_stats(track: list[Window]) -> dict[str, object]:
    """Only uniquely timed finals are eligible; multiple previews count once."""
    samples = [c for w in track for c in w.captions]
    early = [c.translation_ms for c in samples if c.had_translation_preview]
    return {
        "eligible": len(samples),
        "previewed": len(early),
        "coverage": round(len(early) / len(samples), 4) if samples else None,
        "with_preview_ms": percentiles(early),
        "final_only_ms": percentiles(
            [c.translation_ms for c in samples if not c.had_translation_preview]
        ),
    }


def routes(args: argparse.Namespace) -> dict[Direction, str]:
    """Only validate and load the channels being measured."""
    overrides = {Direction.INBOUND: args.game_asr, Direction.OUTBOUND: args.mic_asr}
    selected = {}
    for direction, lang in LANG.items():
        if args.lang not in ("both", lang):
            if overrides[direction]:
                raise ValueError("指定了未启用通道的模型")
            continue
        model = overrides[direction] or args.asr
        if not supports_asr_language(bench.ASR[model], lang):
            raise ValueError("识别模型与通道语言不兼容")
        selected[direction] = model
    return selected


def run(args: argparse.Namespace) -> dict[str, object]:
    selected = routes(args)
    incremental = getattr(args, "incremental_game_preview", False) is True
    hybrid = getattr(args, "hybrid_game_preview", False) is True
    first_only = getattr(args, "first_translation_only", False) is True
    key_revision = getattr(args, "one_key_revision", False) is True
    trace_jobs = getattr(args, "trace_jobs", False) is True
    chunk_probe = getattr(args, "probe_first_chunk", False) is True
    rescue = getattr(args, "rescue_first_chunk", False) is True
    voice_model = getattr(args, "tts", None)
    voice_channel = getattr(args, "tts_channel", None)
    if voice_channel not in (None, "game", "mic", "both"):
        raise ValueError("--tts-channel 仅支持 game、mic 或 both")
    if voice_channel is not None and not voice_model:
        raise ValueError("--tts-channel 需要 --tts")
    voice_directions = {
        d
        for d, name in ((Direction.INBOUND, "game"), (Direction.OUTBOUND, "mic"))
        if voice_model and voice_channel in (None, "both", name)
    }
    if voice_model and (
        not trace_jobs
        or not args.continuous
        or args.cycles != 1
        or args.lang != "both"
        or getattr(args, "serial_mt", False)
        or any((incremental, hybrid, first_only, key_revision, chunk_probe, rescue))
    ):
        raise ValueError("--tts 仅适用于常规异步双路单轮连续作业跟踪")
    if sum((incremental, hybrid, first_only, key_revision, chunk_probe, rescue)) > 1:
        raise ValueError("预览实验互斥")
    if (chunk_probe or rescue) and (
        not trace_jobs
        or getattr(args, "serial_mt", False)
        or selected.get(Direction.INBOUND) != "zip-en"
    ):
        mode = "rescue" if rescue else "probe"
        raise ValueError(f"--{mode}-first-chunk 需要英文 zip-en、--trace-jobs 和异步翻译")
    if (first_only or key_revision) and (not trace_jobs or getattr(args, "serial_mt", False)):
        mode = "one-key-revision" if key_revision else "first-translation-only"
        raise ValueError(f"--{mode} 需要 --trace-jobs 和异步翻译")
    if (incremental or hybrid) and (selected.get(Direction.INBOUND) != "zip-en" or not trace_jobs):
        mode = "hybrid" if hybrid else "incremental"
        raise ValueError(f"--{mode}-game-preview 需要英文 zip-en 和 --trace-jobs")
    directions = tuple(selected)
    if not matches_sha256(args.model, SILERO_VAD_SHA256, cache=False):
        raise ValueError("Silero 校验失败")
    background = getattr(args, "esc10_only", False)
    reverse = getattr(args, "reverse", False)
    commands = getattr(args, "speech_commands", False)
    if commands:
        from scripts.benchmark_commands import replay_samples

        samples = {Direction.INBOUND: replay_samples(args.audio)}
    elif background:
        from scripts.esc10 import background_samples

        samples = {d: background_samples(args.audio, LANG[d]) for d in selected}
    else:
        samples = {
            d: bench.samples(model, args.audio, LANG[d], args.corpus)
            for d, model in selected.items()
        }
    if reverse:
        for group in samples.values():
            group.reverse()
    if len({len(s) for s in samples.values()}) != 1:
        raise ValueError("双路需要等量的中英文样本")
    tracks = {d: windows(s, args.continuous) for d, s in samples.items()}
    if background and args.cycles == 1:
        for track in tracks.values():
            track[0].noise_callbacks = []
    repeat_streams(tracks, args.cycles)
    mic_offset_ms = getattr(args, "mic_offset_ms", 0)
    if mic_offset_ms:
        tracks[Direction.OUTBOUND][0].start_delay_ms = mic_offset_ms
    ids = {d: bench.ASR[name] for d, name in selected.items()}
    for mid in dict.fromkeys(ids.values()):
        bench.require_files(asr_source(mid))
    # Mirror the active model for the unused slot to avoid constructing an extra adapter.
    first = ids[directions[0]]
    mt_name = args.mt
    hymt = mt_name != "nllb"
    cfg = AppConfigModel(
        translation_mode="economy",
        source_language=LANG[Direction.OUTBOUND],
        target_language=LANG[Direction.INBOUND],
        economy_asr_backend="local",
        economy_asr_game_model=ids.get(Direction.INBOUND, first),
        economy_asr_mic_model=ids.get(Direction.OUTBOUND, first),
        economy_mt_backend="hymt" if hymt else "nllb",
        **({"economy_tts_backend": voice_model} if voice_model else {}),
        **({"economy_hymt_model": mt_name} if hymt else {}),
        device_preference="cpu",
        hotwords=[],
        **tuning(args, TIMINGS),
    )
    gates = {d: gate_for(d, args.model, cfg) for d in directions}
    active: dict[Direction, tuple[Window, float]] = {}
    metrics = ReplayMetrics() if trace_jobs else WriteMetrics()
    errors: list[bool] = []
    voice = None
    if voice_model:
        from scripts.replay_voice import VoiceProbe

        voice = VoiceProbe(cfg, voice_model)

    def record(d: Direction, text: str, final: bool, translated: bool) -> None:
        if current := active.get(d):
            row, origin = current
            row.record(time.monotonic() - origin, text, translated=translated, final=final)

    paired_trace = trace_jobs and not getattr(args, "serial_mt", False)
    continuity = {d: DraftContinuity() for d in directions} if paired_trace else {}

    def record_caption(d: Direction, update: CaptionUpdate) -> None:
        if voice and d in voice_directions and update.final and update.translation:
            voice.queue.caption(d)
        if d in continuity and d in active:
            continuity[d].record(update)
        record(d, update.source, update.final and not update.translation, False)
        if update.translation:
            record(d, update.translation, update.final, True)

    callbacks = EngineCallbacks(
        on_caption=record_caption,
        on_source_text=lambda d, t, f: record(d, t, f, False),
        on_translated_text=lambda d, t, f: record(d, t, f, True),
        on_audio=lambda *_: None,
        on_error=lambda _: errors.append(True),
        on_status=lambda _: None,
        on_usage=lambda *_: None,
        on_engine_status=lambda *_: None,
        should_defer_rotate=lambda _: False,
        write_metrics=metrics,
    )
    asrs = build_channel_asr(cfg)
    mt = bench.verified_mt(mt_name)
    engine_type = TracedEngine if trace_jobs else EconomyPipelineEngine
    if voice:
        engine = TracedEngine(config=cfg, callbacks=callbacks, asr=asrs, mt=mt, tts=voice)
        voice.attach(engine)
    elif incremental or hybrid:
        from scripts.incremental_preview import IncrementalGameEngine

        engine = IncrementalGameEngine(
            config=cfg, callbacks=callbacks, asr=asrs, mt=mt, hybrid=hybrid
        )
    elif chunk_probe or rescue:
        engine = FirstChunkEngine(config=cfg, callbacks=callbacks, asr=asrs, mt=mt, rescue=rescue)
    elif first_only or key_revision:
        engine = FirstTranslationEngine(
            config=cfg,
            callbacks=callbacks,
            asr=asrs,
            mt=mt,
            one_key_revision=key_revision,
            continuity=continuity if key_revision else None,
        )
    else:
        engine = engine_type(config=cfg, callbacks=callbacks, asr=asrs, mt=mt)
    if getattr(args, "serial_mt", False):
        engine._async_mt = False
    if (retry_ms := getattr(args, "first_draft_retry_ms", None)) is not None:
        engine._untranslated_retry_s = retry_ms / 1000
    try:
        engine.preload_local(directions)
        deadline = time.monotonic() + 90
        while not engine.preloaded:
            if time.monotonic() > deadline:
                raise RuntimeError("加载超时")
            time.sleep(0.05)
        for d in directions:
            if not engine.start_direction(d, play_voice=d in voice_directions):
                raise RuntimeError("通道未就绪")
            asrs[d].recognize(samples[d][0].pcm[:32000], language=LANG[d])
            if not mt.translate(
                "Hello." if LANG[d] == "en" else "你好。",
                source_lang=LANG[d],
                target_lang="zh" if LANG[d] == "en" else "en",
            ):
                raise RuntimeError("预热失败")
        if voice:
            voice.warm()
        report = replay(
            tracks,
            gates,
            engine,
            metrics,
            active,
            tail_ms=args.tail_ms,
            drain_ms=args.drain_ms,
        )
        if voice:
            report["voice"] = {
                **voice.report(),
                "enabled_sources": sorted(LANG[d] for d in voice_directions),
            }
    finally:
        engine.close()
        # close() has a short UI deadline; the CLI must not exit while a native
        # decoder is still running. Do not count this drain as replay or coverage.
        deadline = time.monotonic() + 60
        threads = [t for lane in engine._lanes for t in (lane.worker, lane.preview)]
        if voice:
            threads.append(engine._tts_worker)
        for thread in [*threads, engine._mt_worker]:
            if thread is not None:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
                if thread.is_alive():
                    raise RuntimeError("原生推理未停止")
    if incremental or hybrid:
        if engine.stats["errors"]:
            raise RuntimeError("增量解码失败")
        report["hybrid_game_preview" if hybrid else "incremental_game_preview"] = engine.stats
    if chunk_probe or rescue:
        report["rescue_first_chunk"] = rescue
        report["first_chunk"] = engine.chunk_report()
    if first_only:
        report["first_translation_only"] = {
            LANG[d]: {"skipped_revision_attempts": engine.skipped_revisions[d]} for d in directions
        }
    if key_revision:
        report["one_key_revision"] = {
            LANG[d]: {
                "skipped_revision_attempts": engine.skipped_revisions[d],
                "key_revision_attempts": engine.revision_attempts[d],
                "published_revisions": engine.published_revisions[d],
                "attempt_outcomes": engine.revision_outcomes[d],
                "change_coverage": continuity[d].revision_coverage(),
            }
            for d in directions
        }
    if continuity:
        report["draft_continuity"] = {LANG[d]: probe.report() for d, probe in continuity.items()}
    if errors:
        raise RuntimeError("工作线程异常")
    job_reports = {
        d: engine.traces[d].report(track[0].sent_digest, track[0].sent_ranges)
        for d, track in tracks.items()
        if trace_jobs
    }
    if trace_jobs and commands:
        from scripts.benchmark_commands import command_job_groups

        game = Direction.INBOUND
        row = tracks[game][0]
        trace = engine.traces[game]
        if job_reports[game]["complete"]:
            report["command_job_groups"] = command_job_groups(
                samples[game], row.sent_ranges, 4 * FRAME, [b.end_byte for b in trace.boundaries]
            )
    return dict(
        report,
        asr=first if len(set(ids.values())) == 1 else "mixed",
        vad_sensitivity=cfg.vad_sensitivity,
        timings_ms={k: getattr(cfg, k) for k in TIMINGS},
        asr_by_language={LANG[d]: mid for d, mid in ids.items()},
        tail_ms=args.tail_ms,
        mt=cfg.economy_hymt_model if hymt else cfg.economy_nllb_model,
        continuous=args.continuous,
        mic_offset_ms=mic_offset_ms,
        mt_scheduling="queued" if engine._async_mt else "serial",
        first_draft_retry_ms=round(engine._untranslated_retry_s * 1000)
        if engine._async_mt and engine._preview_mt
        else None,
        reverse=reverse,
        esc10_only=background,
        cycles=args.cycles,
        clips_per_channel=len(samples[directions[0]]) * args.cycles,
        game_vad=game_policy(cfg),
        channels={
            LANG[d]: {
                **summary(track),
                **(
                    {
                        "first_translation": first_translation_trace(track),
                        "job_trace": job_reports[d],
                    }
                    if trace_jobs
                    else {}
                ),
                **(
                    stream_score(track[0], samples[d], args.cycles, commands=commands)
                    if args.continuous
                    else {}
                ),
            }
            for d, track in tracks.items()
        },
    )


def game_policy(cfg: AppConfigModel) -> dict[str, int | str]:
    sensitivity, preroll = cfg.vad_policy("game")
    return {"sensitivity": sensitivity, "preroll_ms": preroll}


def add_tuning_options(parser: argparse.ArgumentParser, timings: tuple[str, ...]) -> None:
    parser.add_argument("--vad-game-sensitivity", choices=("low", "medium", "high"))
    parser.add_argument("--vad-game-preroll-ms", type=int)
    parser.add_argument("--vad-sensitivity", choices=("low", "medium", "high"))
    for key in timings:
        parser.add_argument(
            "--" + key.removeprefix("economy_").replace("_", "-"), dest=key, type=int
        )


def tuning(args: argparse.Namespace, timings: tuple[str, ...]) -> dict[str, int | str]:
    return {
        key: value
        for key in (*timings, "vad_sensitivity", "vad_game_sensitivity", "vad_game_preroll_ms")
        if (value := getattr(args, key, None)) is not None
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--corpus", type=Path, default=bench.CORPUS)
    parser.add_argument("--asr", choices=bench.ASR, default="x-asr")
    parser.add_argument("--mt", choices=bench.MT, default="nllb")
    parser.add_argument("--tts", choices=("kokoro", "melo"), help="双路离线合成到 PCM 回调，不播放")
    parser.add_argument(
        "--tts-channel",
        choices=("both", "game", "mic"),
        help="仅切换语音合成方向，保留双路识别和翻译，默认 both",
    )
    parser.add_argument("--drain-ms", type=int, default=0, help="窗口末额外等待回调，不再输入音频")
    parser.add_argument("--game-asr", choices=bench.ASR, help="英文游戏声，优先于 --asr")
    parser.add_argument("--mic-asr", choices=bench.ASR, help="中文麦克风，优先于 --asr")
    parser.add_argument("--tail-ms", type=int, default=3000, help="每个窗口的尾部静音毫秒数")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument(
        "--mic-offset-ms", type=int, default=0, help="双路连续单轮回放时延后麦克风起点，不填充音频"
    )
    parser.add_argument(
        "--first-draft-retry-ms",
        type=int,
        choices=(1500, 2500, 3000),
        help="仅对照 Hy-MT3 1.8B 异步模式下未出过译文的首条草稿",
    )
    parser.add_argument("--serial-mt", action="store_true", help="对照组：由识别线程同步翻译定稿")
    parser.add_argument("--reverse", action="store_true", help="各通道按语料逆序播放")
    parser.add_argument(
        "--speech-commands",
        action="store_true",
        help="将 --audio 指向 mini Speech Commands ZIP，连续回放英文确认组",
    )
    parser.add_argument(
        "--trace-jobs",
        action="store_true",
        help="记录单轮连续回放的作业边界和摘要，不保存语音或正文",
    )
    preview_modes = parser.add_mutually_exclusive_group()
    preview_modes.add_argument(
        "--rescue-first-chunk",
        action="store_true",
        help="仅基准：英文首块未出首译时尝试一次空闲补译",
    )
    preview_modes.add_argument(
        "--probe-first-chunk", action="store_true", help="仅跟踪英文首块合并后的首译空档"
    )
    preview_modes.add_argument(
        "--one-key-revision",
        action="store_true",
        help="仅用于异步单轮跟踪，首译后允许一次否定、方向或数字变化的译文预览",
    )
    preview_modes.add_argument(
        "--first-translation-only",
        action="store_true",
        help="仅用于异步单轮跟踪，每条可追踪字幕只翻译首个成功预览，保留原文更新和定稿",
    )
    preview_modes.add_argument(
        "--hybrid-game-preview",
        action="store_true",
        help="仅用于 zip-en 单轮跟踪，首次完整预览后改用增量识别",
    )
    preview_modes.add_argument(
        "--incremental-game-preview",
        action="store_true",
        help="仅用于 zip-en 单轮跟踪，麦克风与最终识别不变",
    )
    parser.add_argument("--esc10-only", action="store_true", help="只回放 --audio 中已校验的环境音")
    parser.add_argument("--cycles", type=int, default=1, help="连续回放轮数，轮间不重置会话")
    add_tuning_options(parser, TIMINGS)
    args = parser.parse_args(argv)
    try:
        AppConfigModel(**tuning(args, TIMINGS))
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= args.mic_offset_ms <= 30000 or args.mic_offset_ms % 40:
        parser.error("--mic-offset-ms 需为 0–30000 之间的 40 ms 整数倍")
    if args.mic_offset_ms and (not args.continuous or args.lang != "both" or args.cycles != 1):
        parser.error("--mic-offset-ms 需要 --continuous --lang both --cycles 1")
    if args.first_draft_retry_ms is not None and (args.mt != "hy-mt3-1.8b" or args.serial_mt):
        parser.error("--first-draft-retry-ms 仅适用于异步 Hy-MT3 1.8B")
    if args.trace_jobs and (not args.continuous or args.cycles != 1):
        parser.error("--trace-jobs 需要 --continuous --cycles 1")
    if args.speech_commands and (
        not args.continuous
        or args.lang != "en"
        or args.cycles != 1
        or args.esc10_only
        or args.corpus != bench.CORPUS
    ):
        parser.error("--speech-commands 需要 --continuous --lang en --cycles 1，不能与其他语料混用")
    if args.esc10_only and (not args.continuous or args.corpus != bench.CORPUS):
        parser.error("--esc10-only 需要 --continuous 且不能搭配语音语料")
    if args.lang == "zh" and (
        args.vad_game_sensitivity is not None or args.vad_game_preroll_ms is not None
    ):
        parser.error("游戏声专用参数需要启用英文通道")
    if not 1 <= args.cycles <= 60 or (args.cycles != 1 and not args.continuous):
        parser.error("--cycles 需为 1–60，重复播放需指定 --continuous")
    if not 3000 <= args.tail_ms <= 30000 or args.tail_ms % 40:
        parser.error("--tail-ms 需为 3000–30000 之间的 40 ms 整数倍")
    if not 0 <= args.drain_ms <= 30000 or (args.continuous and args.drain_ms):
        parser.error("--drain-ms 仅用于分窗回放，范围为 0–30000 ms")
    offline.enable()
    logger.remove()
    try:
        print(json.dumps(run(args), indent=2))
    except (ValueError, RuntimeError, ImportError, OSError, EOFError, wave.Error) as exc:
        print(
            f"实时回放失败（{type(exc).__name__}），请检查权重、运行库和配对语料。", file=sys.stderr
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
