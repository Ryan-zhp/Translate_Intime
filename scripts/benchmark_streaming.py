"""Paired raw Zipformer decodes on verified, frozen single-cycle ASR jobs."""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts import benchmark_local as bench
from scripts.benchmark_realtime import FRAME, windows
from scripts.replay_coverage import percentiles
from scripts.replay_jobs import restore_jobs
from src.engines.pipeline.sherpa_asr import _STREAMING_TAIL_PADDING, SherpaOnnxAsr
from src.utils import offline
from src.utils.logger import logger


def decode(recognizer: Any, pcm: bytes, *, incremental: bool) -> tuple[str, list[tuple[int, str]]]:
    """One fresh stream per job. Neither arm uses whole-utterance gain or trimming."""
    stream = recognizer.create_stream()
    observations = []

    def drain() -> str:
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        result = recognizer.get_result(stream)
        return (result if isinstance(result, str) else result.text).strip()

    step = FRAME if incremental else len(pcm)
    for start in range(0, len(pcm), step):
        frame = pcm[start : start + step]
        stream.accept_waveform(16000, np.frombuffer(frame, "<i2").astype(np.float32) / 32768.0)
        if incremental:
            observations.append((start + len(frame), drain()))
    stream.accept_waveform(16000, _STREAMING_TAIL_PADDING)
    stream.input_finished()
    return drain(), observations


def compare(
    recognizer: Any, jobs: list[bytes], lang: str, reference: list[str]
) -> dict[str, object]:
    first = []
    stable = []
    outputs: dict[str, list[str]] = {"batch": [], "incremental": []}
    cpu = dict.fromkeys(outputs, 0.0)
    for index, pcm in enumerate(jobs):
        # Alternate the order to balance cache effects. Each call includes stream creation.
        for arm in list(outputs) if index % 2 == 0 else list(reversed(outputs)):
            started = time.process_time()
            text, observations = decode(recognizer, pcm, incremental=arm == "incremental")
            cpu[arm] += time.process_time() - started
            outputs[arm].append(text)
            if arm == "batch":
                continue
            final = bench.units(text, lang)
            prefixes = [(end, bench.units(partial, lang)) for end, partial in observations]
            onset = next((end for end, units in prefixes if units), None)
            if onset is not None:
                first.append(onset / 32)
            # Retrospective only: the first complete final unit survives all later reads.
            stable_end = None
            for end, units in reversed(prefixes):
                if not final or units[:1] != final[:1]:
                    break
                stable_end = end
            if stable_end is not None:
                stable.append(stable_end / 32)
    result: dict[str, object] = {
        "jobs": len(jobs),
        "reference_units": len(reference),
        "different_finals": sum(a != b for a, b in zip(*outputs.values(), strict=True)),
        "first_unit_audio_ms": percentiles(first),
        "stable_first_unit_audio_ms": percentiles(stable),
    }
    for arm, texts in outputs.items():
        units = bench.units(" ".join(texts), lang)
        if max(len(reference), len(units)) > 4000:
            raise ValueError("语料过长")
        result[arm] = {
            "cpu_s": round(cpu[arm], 3),
            "nonempty": sum(bool(t) for t in texts),
            "raw_edits": bench.edits(reference, units) if reference else None,
        }
    return result


def run(args: argparse.Namespace) -> dict[str, object]:
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report["cycles"] != 1 or not report["continuous"] or not 3000 <= report["tail_ms"] <= 30000:
        raise ValueError("需要单轮连续回放")
    if args.lang == "zh" and (args.asr == "zip-en" or args.speech_commands):
        raise ValueError("模型或语料不支持中文")
    if report["esc10_only"]:
        from scripts.esc10 import background_samples

        items = background_samples(args.audio, args.lang)
    elif args.speech_commands:
        from scripts.benchmark_commands import replay_samples

        items = replay_samples(args.audio)
    else:
        items = bench.samples(args.asr, args.audio, args.lang, args.corpus)
    if report["reverse"]:
        items.reverse()
    channel = report["channels"][args.lang]
    jobs = restore_jobs(windows(items, True)[0].pcm, channel, tail_ms=report["tail_ms"])
    if not jobs:
        raise ValueError("没有可回放的作业")
    reference = (
        [] if report["esc10_only"] else bench.units(" ".join(i.line.text for i in items), args.lang)
    )
    asr = bench.verified_asr(args.asr)
    if not isinstance(asr, SherpaOnnxAsr):
        raise RuntimeError("需要 Sherpa")
    try:
        asr.start()
        deadline = time.monotonic() + 90
        while asr.warming_up and time.monotonic() < deadline:
            time.sleep(0.05)
        if not asr.configured:
            raise RuntimeError("模型未就绪")
        recognizer = asr._recognizers[asr._lang_key_for_language(args.lang)]
        decode(recognizer, jobs[0], incremental=False)
        return dict(
            compare(recognizer, jobs, args.lang, reference),
            model=args.asr,
            lang=args.lang,
            sent_sha256=channel["sent_sha256"],
            overlap_jobs=sum(bool(b["overlap_bytes"]) for b in channel["job_trace"]["boundaries"]),
        )
    finally:
        asr.stop()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, required=True, help="使用 --trace-jobs 的实时回放报告"
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--lang", choices=["en", "zh"], required=True)
    parser.add_argument("--asr", choices=["zip-en", "zip-zh-en"], required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--speech-commands", action="store_true")
    group.add_argument("--corpus", type=Path, default=bench.CORPUS)
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()
    try:
        print(json.dumps(run(args), indent=2))
    except (
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        RuntimeError,
        OSError,
        EOFError,
        wave.Error,
    ) as exc:
        print(
            f"固定边界回放失败（{type(exc).__name__}），请检查报告、配对语料和本地权重。",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
