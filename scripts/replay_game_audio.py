"""Replay paired game clips through the local CPU subtitle engine, offline and unpaced."""

from __future__ import annotations

import argparse
import hashlib
import json
import queue
import sys
import time
import wave
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from scripts import benchmark_local as bench
from src.engines.base import EngineCallbacks
from src.engines.pipeline.asr import AsrBackend
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.engines.pipeline.mt import MtBackend
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.logger import logger


def mix(pcm: bytes, background: bytes, snr_db: float) -> bytes:
    """Loop the background, match whole-clip RMS, attenuate both together to avoid clipping."""
    if not -30 <= snr_db <= 60 or not pcm or not background:
        raise ValueError("需要非空音频，信噪比范围为 -30 到 60 dB")
    speech = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    noise = np.resize(np.frombuffer(background, dtype="<i2"), speech.size).astype(np.float64)
    speech_rms = float(np.sqrt(np.mean(speech**2)))
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    if not speech_rms or not noise_rms:
        raise ValueError("静音片段无法按指定信噪比混音")
    mixed = speech + noise * (speech_rms / noise_rms * 10 ** (-snr_db / 20))
    mixed /= max(1.0, float(np.max(np.abs(mixed))) / 32767)
    return np.rint(mixed).astype("<i2").tobytes()


@dataclass
class ClipResult:
    id: str
    lang: str
    pcm_sha256: str
    audio_ms: float
    chunks: int = 0
    finals: int = 0
    first_source_ms: float | None = None
    first_final_ms: float | None = None
    last_final_ms: float | None = None
    passed: bool = False


def replay(
    pcm: bytes, lang: str, line: bench.Line | None, asr: AsrBackend, mt: MtBackend
) -> ClipResult:
    """One isolated clip, without capture/VAD, preview, playback, or live pacing."""
    result = ClipResult(
        line.id if line else "background", lang, hashlib.sha256(pcm).hexdigest(), len(pcm) / 32
    )
    finals: list[str] = []
    direction = Direction.INBOUND if lang == "en" else Direction.OUTBOUND

    def source(_: Direction, text: str, final: bool) -> None:
        if text.strip() and result.first_source_ms is None:
            result.first_source_ms = round((time.perf_counter() - start) * 1000, 2)

    def translated(_: Direction, text: str, final: bool) -> None:
        if final and text.strip():
            result.last_final_ms = round((time.perf_counter() - start) * 1000, 2)
            if result.first_final_ms is None:
                result.first_final_ms = result.last_final_ms
            finals.append(text)

    def error(_: str) -> None:
        raise RuntimeError("回放期间识别后端不可用")

    callbacks = EngineCallbacks(
        on_source_text=source,
        on_translated_text=translated,
        on_error=error,
        on_status=lambda *_: None,
        on_usage=lambda *_: None,
        on_audio=lambda *_: None,
        on_engine_status=lambda *_: None,
        should_defer_rotate=lambda *_: False,
    )
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            translation_mode="economy",
            economy_asr_backend="local",
            source_language="zh",
            target_language="en",
            glossary={},
            economy_live_preview=False,
        ),
        callbacks=callbacks,
        asr=asr,
        mt=mt,
    )

    def drain() -> None:
        while True:
            try:
                job = engine._lane[direction].jobs.get_nowait()
            except queue.Empty:
                return
            try:
                if job is not None:
                    result.chunks += 1
                    engine._process_job(job)
            finally:
                engine._lane[direction].jobs.task_done()

    # Own the queue synchronously. Backends are started once by run(), not by this engine.
    engine._active.add(direction)
    start = time.perf_counter()
    try:
        for offset in range(0, len(pcm), 640):  # 20 ms PCM16 frames
            engine.send_pcm(direction, pcm[offset : offset + 640])
            drain()
        engine.finish_utterance(direction)
        drain()
        engine._flush_stable_text(force=True)
        if (
            engine._deferred_asr_jobs
            or engine._pending_text
            or not asr.configured
            or not mt.configured
        ):
            raise RuntimeError("回放结束时模型未就绪或仍有未处理任务")
    finally:
        engine.close()
    result.finals = len(finals)
    result.passed = (
        (result.first_source_ms is None and not finals)
        if line is None
        else bool(finals) and bench.matches(line, " ".join(finals))
    )
    return result


def run(
    items: list[bench.Sample],
    asr: AsrBackend,
    mt: MtBackend,
    background: bytes | None,
    snr_db: float,
) -> dict[str, list[ClipResult]]:
    groups: dict[str, list[ClipResult]] = {"original": []}
    if background is not None:
        groups.update(mixed=[], background_only=[])
    try:
        for model in (asr, mt):
            model.start()
            deadline = time.monotonic() + 120
            while getattr(model, "warming_up", False) and time.monotonic() < deadline:
                time.sleep(0.02)
            if not model.configured or getattr(model, "warming_up", False):
                raise RuntimeError("模型未就绪，未回退")
        for sample in items:
            lang = sample.line.lang
            groups["original"].append(replay(sample.pcm, lang, sample.line, asr, mt))
            if background is not None:
                mixed = mix(sample.pcm, background, snr_db)
                groups["mixed"].append(replay(mixed, lang, sample.line, asr, mt))
        if background is not None:
            for lang in sorted({sample.line.lang for sample in items}):
                groups["background_only"].append(replay(background, lang, None, asr, mt))
        return groups
    finally:
        try:
            mt.stop()
        finally:
            asr.stop()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", choices=bench.ASR, required=True)
    parser.add_argument("--mt", choices=bench.MT, required=True)
    parser.add_argument("--corpus", type=Path, default=bench.CORPUS)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--background", type=Path)
    parser.add_argument("--snr-db", type=float)
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()  # ASR debug messages may contain speech.
    snr = args.snr_db if args.snr_db is not None else 5.0
    if (args.snr_db is not None and not args.background) or not -30 <= snr <= 60:
        parser.error("--snr-db 需提供 --background，范围为 -30 到 60 dB")
    try:
        items = bench.samples(args.asr, args.audio, args.lang, args.corpus)
        background = bench.read_pcm(args.background) if args.background else None
        # Native wrappers and already configured app loggers may print diagnostics.
        # Reserve stdout strictly for a single JSON report.
        with redirect_stdout(None):
            groups = run(
                items, bench.verified_asr(args.asr), bench.verified_mt(args.mt), background, snr
            )
    except (OSError, EOFError, ValueError, RuntimeError, ImportError, wave.Error) as exc:
        print(
            f"回放失败（{type(exc).__name__}）：请检查语料、WAV、模型文件和本地运行库；未下载或回退。",
            file=sys.stderr,
        )
        return 2
    report = {
        "mode": "offline-unpaced-cpu",
        "asr": args.asr,
        "mt": args.mt,
        "snr_db": snr if background else None,
        "corpus_sha256": hashlib.sha256(
            b"\n".join(s.line.model_dump_json().encode() for s in items)
        ).hexdigest(),
        "groups": {
            name: {
                "count": len(rows),
                "passed": sum(r.passed for r in rows),
                "no_final": sum(not r.finals for r in rows),
                "clips": [asdict(r) for r in rows],
            }
            for name, rows in groups.items()
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(not r.passed for rows in groups.values() for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
