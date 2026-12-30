"""Paired reference-vs-recognized translation checks for short local audio, not timing."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import wave
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from scripts import benchmark_local as bench
from scripts.benchmark_realtime import FRAME, LANG, gate_for
from src.core.silero_vad import SILERO_VAD_SHA256, default_model_path
from src.core.speech_gate import SpeechGate
from src.engines.pipeline.sentence_split import split_sentences
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.file_integrity import matches_sha256
from src.utils.logger import logger


@contextmanager
def loaded(model: str) -> Iterator[bench.Runner[str]]:
    runner = bench.backend(model)
    try:
        runner.start()
        deadline = time.monotonic() + 120
        while runner.loading() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not runner.ready():
            raise RuntimeError("模型未就绪")
        yield runner
    finally:
        runner.stop()


def gated(gate: SpeechGate, pcm: bytes, size: int) -> bytes:
    """Use the same paired window and silent tail as benchmark_realtime, without sleeps."""
    if size >= 8 * 32000 or gate.is_open:
        raise ValueError("仅支持独立短句")
    sent = bytearray()
    opened = 0
    for pos in range(0, size + 3 * 32000, FRAME):
        frame = pcm[pos : pos + FRAME].ljust(FRAME, b"\0")
        result = gate.process(frame)
        if gate.backend != "silero":
            raise RuntimeError("Silero 回退")
        opened += result.opened_now
        if result.passed:
            sent.extend(result.preroll)
            sent.extend(frame)
    if opened > 1 or gate.is_open or len(sent) >= 8 * 32000:
        raise ValueError("单个窗口内存在多段或未结束的音频")
    return bytes(sent)


def compare(pairs: list[tuple[bench.Sample, str]], mt: bench.Runner[str]) -> dict[str, object]:
    cache: dict[tuple[str, str], str] = {}

    def translate(line: bench.Line, text: str) -> str:
        parts = []
        for sentence in split_sentences(text, min_chars=4):
            key = line.lang, sentence
            if key not in cache:
                item = bench.Sample(line.model_copy(update={"text": sentence}))
                cache[key] = (mt.infer(item) or "").strip()
            if not cache[key]:
                return ""
            parts.append(cache[key])
        return " ".join(parts)

    counts = {"both_pass": 0, "reference_only": 0, "audio_only": 0, "neither": 0}
    closed = no_asr = no_reference_mt = no_audio_mt = changed = 0
    for sample, hypothesis in pairs:
        line = sample.line
        reference = translate(line, line.text)
        actual = translate(line, hypothesis) if hypothesis else ""
        closed += not sample.pcm
        no_asr += bool(sample.pcm) and not hypothesis
        no_reference_mt += not reference
        no_audio_mt += bool(hypothesis) and not actual
        changed += bool(hypothesis) and bench.units(hypothesis, line.lang) != bench.units(
            line.text, line.lang
        )
        ref_hit = bool(reference) and bench.matches(line, reference)
        audio_hit = bool(actual) and bench.matches(line, actual)
        if ref_hit:
            counts["both_pass" if audio_hit else "reference_only"] += 1
        else:
            counts["audio_only" if audio_hit else "neither"] += 1
    return dict(
        counts,
        windows=len(pairs),
        gate_closed=closed,
        empty_asr=no_asr,
        empty_reference_mt=no_reference_mt,
        empty_audio_mt=no_audio_mt,
        changed_asr=changed,
        sent_ms=round(sum(len(s.pcm) for s, _ in pairs) / 32),
        gated_sha256=hashlib.sha256(
            b"".join(hashlib.sha256(s.pcm).digest() for s, _ in pairs)
        ).hexdigest(),
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    if not matches_sha256(args.model, SILERO_VAD_SHA256, cache=False):
        raise ValueError("Silero 校验失败")
    rows = bench.samples(args.asr, args.audio, args.lang, args.corpus)
    if any(
        not s.line.text.strip() or not s.line.checks or any(not c.strip() for c in s.line.checks)
        for s in rows
    ):
        raise ValueError("缺少参考原文或关键词")
    tracks = {
        d: [s for s in rows if s.line.lang == lang]
        for d, lang in LANG.items()
        if args.lang in (lang, "both")
    }
    if len({len(track) for track in tracks.values()}) != 1:
        raise ValueError("双路样本数不一致")
    cfg = AppConfigModel()
    gates = {d: gate_for(d, args.model, cfg) for d in tracks}
    results: dict[str, list[tuple[bench.Sample, str]]] = {LANG[d]: [] for d in tracks}
    with loaded(args.asr) as asr:
        for batch in zip(*tracks.values(), strict=True):
            size = max(len(s.pcm) for s in batch)
            for d, item in zip(tracks, batch, strict=True):
                sample = bench.Sample(item.line, gated(gates[d], item.pcm, size))
                text = (asr.infer(sample) or "").strip() if sample.pcm else ""
                results[LANG[d]].append((sample, text))
    with loaded(args.mt) as mt:
        channels = {lang: compare(pairs, mt) for lang, pairs in results.items()}
    return {"asr": args.asr, "mt": args.mt, "channels": channels}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=default_model_path())
    parser.add_argument("--corpus", type=Path, default=bench.CORPUS)
    parser.add_argument("--asr", choices=bench.ASR, default="x-asr")
    parser.add_argument("--mt", choices=bench.MT, default="nllb")
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()
    try:
        print(json.dumps(run(args), indent=2))
    except (ValueError, RuntimeError, ImportError, OSError, EOFError, wave.Error) as exc:
        print(
            f"配对诊断失败（{type(exc).__name__}），请检查权重、运行库和短句语料。", file=sys.stderr
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
