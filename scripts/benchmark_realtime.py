"""Offline, wall-clock PCM replay through Silero and the economy subtitle workers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import psutil

from scripts import benchmark_local as bench
from src.core.latency import WriteMetrics
from src.core.silero_vad import SILERO_VAD_SHA256, SileroVadEngine, default_model_path
from src.core.speech_gate import SpeechGate
from src.engines.base import EngineCallbacks
from src.engines.pipeline.engine import EconomyPipelineEngine, build_channel_asr
from src.engines.pipeline.model_catalog import supports_asr_language
from src.engines.pipeline.model_sources import asr_source
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.logger import logger

FRAME = 1280  # 40 ms of mono 16 kHz PCM16
LANG = {Direction.INBOUND: "en", Direction.OUTBOUND: "zh"}


@dataclass
class Window:
    pcm: bytes
    line: bench.Line | None
    source: float | None = None
    translation: float | None = None
    final: float | None = None
    outputs: list[str] = field(default_factory=list, repr=False)
    sent: int = 0
    finals: int = 0
    longest_gap: float = 0.0

    def record(self, elapsed: float, text: str, *, translated: bool, final: bool) -> None:
        if not text.strip():
            return
        if not translated:
            if self.source is None:
                self.source = elapsed
            return
        if self.translation is None:
            self.translation = elapsed
        if final:
            self.longest_gap = max(self.longest_gap, elapsed - (self.final or 0.0))
            self.final = elapsed
            self.finals += 1
            if self.line is not None:
                self.outputs.append(text)


def windows(items: list[bench.Sample], continuous: bool) -> list[Window]:
    if continuous:
        return [Window(bytes(4 * FRAME).join(i.pcm for i in items), None)]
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
        channels[LANG[d]] = {
            "finals": row.finals,
            "queued": len(pending),
            "lane_busy": lane.busy.is_set(),
            "last_caption_ms": samples[-1].final_ms if samples else None,
            "since_final_ms": round(1000 * (elapsed - (row.final or 0))),
            "max_gap_ms": round(1000 * max(row.longest_gap, elapsed - (row.final or 0))),
        }
    return {
        "elapsed_s": round(elapsed, 2),
        "cpu_s": round(cpu, 2),
        "rss_mib": round(rss / 1024**2, 1),
        "channels": channels,
    }


def summary(rows: list[Window]) -> dict[str, object]:
    def ms(values: list[float]) -> int | None:
        return round(1000 * median(values)) if values else None

    result: dict[str, object] = {
        "sha256": hashlib.sha256(
            b"".join(hashlib.sha256(w.pcm).digest() for w in rows)
        ).hexdigest(),
        "sent_ms": round(sum(w.sent for w in rows) / 32),
        "final_callbacks": sum(w.finals for w in rows),
        "first_source_ms_p50": ms([w.source for w in rows if w.source is not None]),
        "first_translation_ms_p50": ms([w.translation for w in rows if w.translation is not None]),
        "last_final_ms_p50": ms([w.final for w in rows if w.final is not None]),
        "after_wav_ms_p50": ms([w.final - len(w.pcm) / 32000 for w in rows if w.final is not None]),
    }
    if rows[0].line is not None:
        result.update(
            windows=len(rows),
            gate_closed=sum(not w.sent for w in rows),
            no_final=sum(not w.outputs for w in rows),
            checks_passed=sum(
                bool(w.outputs)
                and w.line is not None
                and bench.matches(w.line, " ".join(w.outputs))
                for w in rows
            ),
        )
    return result


def gate_for(direction: Direction, path: Path, config: AppConfigModel) -> SpeechGate:
    model = SileroVadEngine(path)
    model._load_background()
    if not model.is_available():
        raise RuntimeError("Silero 未就绪")
    return SpeechGate(
        profile="game" if direction == Direction.INBOUND else "mic",
        backend="silero",
        silero_engine=model,
        sensitivity=config.vad_sensitivity,
        open_ms=config.vad_open_ms,
        hangover_ms=config.vad_hangover_ms,
        preroll_ms=config.vad_preroll_ms,
    )


def replay(
    tracks: dict[Direction, list[Window]],
    gates: dict[Direction, SpeechGate],
    engine: EconomyPipelineEngine,
    metrics: WriteMetrics,
    active: dict[Direction, tuple[Window, float]],
    *,
    tail_ms: int = 3000,
) -> dict[str, object]:
    process = psutil.Process()
    rss = late = 0
    checkpoints = []
    start = time.monotonic()
    cpu = time.process_time()
    for index in range(len(next(iter(tracks.values())))):
        batch = {d: track[index] for d, track in tracks.items()}
        for d in batch:
            metrics.reset(d)  # A late worker must not attribute a previous job to this window.
        origin = time.monotonic()
        active.update({d: (row, origin) for d, row in batch.items()})
        size = max(len(row.pcm) for row in batch.values())
        end = size + 32 * tail_ms
        for offset in range(0, end, FRAME):
            deadline = origin + (offset + FRAME) / 32000
            time.sleep(max(0, deadline - time.monotonic()))
            for d, row in batch.items():
                frame = row.pcm[offset : offset + FRAME].ljust(FRAME, b"\0")
                result = gates[d].process(frame)
                if gates[d].backend != "silero":
                    raise RuntimeError("Silero 回退")
                if result.passed:
                    data = result.preroll + frame
                    engine.send_pcm(d, data)
                    row.sent += len(data)
            late += time.monotonic() - deadline >= 0.04
            current_rss = process.memory_info().rss
            rss = max(rss, current_rss)
            if all(row.line is None for row in batch.values()) and (
                (offset + FRAME) % (30 * 32000) == 0 or offset + FRAME >= end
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
        active.clear()
    return {
        "wall_s": round(time.monotonic() - start, 2),
        "cpu_s": round(time.process_time() - cpu, 2),
        "max_sampled_rss_mib": round(rss / 1024**2, 1),
        "late_frames": late,
        "checkpoints": checkpoints,
        "inference": {LANG[d]: engine.inference.profile(d) for d in tracks},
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
    directions = tuple(selected)
    if not matches_sha256(args.model, SILERO_VAD_SHA256, cache=False):
        raise ValueError("Silero 校验失败")
    samples = {
        d: bench.samples(model, args.audio, LANG[d], args.corpus) for d, model in selected.items()
    }
    if len({len(s) for s in samples.values()}) != 1:
        raise ValueError("双路需要等量的中英文样本")
    tracks = {d: windows(s, args.continuous) for d, s in samples.items()}
    repeat_streams(tracks, args.cycles)
    ids = {d: bench.ASR[name] for d, name in selected.items()}
    for mid in dict.fromkeys(ids.values()):
        bench.require_files(asr_source(mid))
    # Mirror the active model for the unused slot to avoid constructing an extra adapter.
    first = ids[directions[0]]
    cfg = AppConfigModel(
        translation_mode="economy",
        source_language=LANG[Direction.OUTBOUND],
        target_language=LANG[Direction.INBOUND],
        economy_asr_backend="local",
        economy_asr_game_model=ids.get(Direction.INBOUND, first),
        economy_asr_mic_model=ids.get(Direction.OUTBOUND, first),
        economy_mt_backend="nllb",
        device_preference="cpu",
        hotwords=[],
    )
    gates = {d: gate_for(d, args.model, cfg) for d in directions}
    active: dict[Direction, tuple[Window, float]] = {}
    metrics = WriteMetrics()
    errors: list[bool] = []

    def record(d: Direction, text: str, final: bool, translated: bool) -> None:
        if current := active.get(d):
            row, origin = current
            row.record(time.monotonic() - origin, text, translated=translated, final=final)

    callbacks = EngineCallbacks(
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
    mt = bench.verified_mt("nllb")
    engine = EconomyPipelineEngine(config=cfg, callbacks=callbacks, asr=asrs, mt=mt)
    try:
        engine.preload_local(directions)
        deadline = time.monotonic() + 90
        while not engine.preloaded:
            if time.monotonic() > deadline:
                raise RuntimeError("加载超时")
            time.sleep(0.05)
        for d in directions:
            if not engine.start_direction(d, play_voice=False):
                raise RuntimeError("通道未就绪")
            asrs[d].recognize(samples[d][0].pcm[:32000], language=LANG[d])
            if not mt.translate(
                "Hello." if LANG[d] == "en" else "你好。",
                source_lang=LANG[d],
                target_lang="zh" if LANG[d] == "en" else "en",
            ):
                raise RuntimeError("预热失败")
        report = replay(tracks, gates, engine, metrics, active, tail_ms=args.tail_ms)
    finally:
        engine.close()
        # close() has a short UI deadline; the CLI must not exit while a native
        # decoder is still running. Do not count this drain as replay or coverage.
        deadline = time.monotonic() + 60
        for lane in engine._lanes:
            for thread in (lane.worker, lane.preview):
                if thread is not None:
                    thread.join(timeout=max(0.0, deadline - time.monotonic()))
                    if thread.is_alive():
                        raise RuntimeError("原生推理未停止")
    if errors:
        raise RuntimeError("工作线程异常")
    return dict(
        report,
        asr=first if len(set(ids.values())) == 1 else "mixed",
        asr_by_language={LANG[d]: mid for d, mid in ids.items()},
        tail_ms=args.tail_ms,
        mt=cfg.economy_nllb_model,
        continuous=args.continuous,
        cycles=args.cycles,
        clips_per_channel=len(samples[directions[0]]) * args.cycles,
        channels={LANG[d]: summary(track) for d, track in tracks.items()},
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--corpus", type=Path, default=bench.CORPUS)
    parser.add_argument("--asr", choices=bench.ASR, default="x-asr")
    parser.add_argument("--game-asr", choices=bench.ASR, help="英文游戏声，优先于 --asr")
    parser.add_argument("--mic-asr", choices=bench.ASR, help="中文麦克风，优先于 --asr")
    parser.add_argument("--tail-ms", type=int, default=3000, help="每个窗口的尾部静音毫秒数")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--cycles", type=int, default=1, help="连续回放轮数，轮间不重置会话")
    args = parser.parse_args(argv)
    if not 1 <= args.cycles <= 60 or (args.cycles != 1 and not args.continuous):
        parser.error("--cycles 需为 1–60，重复播放需指定 --continuous")
    if not 3000 <= args.tail_ms <= 30000 or args.tail_ms % 40:
        parser.error("--tail-ms 需为 3000–30000 之间的 40 ms 整数倍")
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
