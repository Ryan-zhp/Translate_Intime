"""Run one verified CPU model per process on fixed audio or annotated text (no downloads)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
import unicodedata
import wave
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.engines.pipeline.asr import AsrBackend
from src.engines.pipeline.engine import build_channel_asr
from src.engines.pipeline.llm_mt import HYMT_MODELS, HyMtLocal, hymt_model
from src.engines.pipeline.model_catalog import (
    SENSEVOICE,
    XASR,
    ZIPFORMER_EN,
    ZIPFORMER_ZH_EN,
    supports_asr_language,
)
from src.engines.pipeline.model_sources import ModelSource, asr_source, hymt_source, nllb_source
from src.engines.pipeline.nllb_mt import DEFAULT_NLLB_MODEL, NllbCt2Mt
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline

CORPUS = Path(__file__).resolve().parents[1] / "tests/fixtures/local_dialogue.jsonl"
ASR = {
    "zip-en": ZIPFORMER_EN,
    "zip-zh-en": ZIPFORMER_ZH_EN,
    "x-asr": XASR,
    "sensevoice": SENSEVOICE,
    "turbo": "faster-whisper-large-v3-turbo",
    "qwen-06": "qwen3-asr-0.6b",
    "qwen-17": "qwen3-asr-1.7b",
}
MT = ["nllb", *(m.id for m in HYMT_MODELS)]


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    lang: Literal["zh", "en", "ja", "ko"]
    text: str = Field(min_length=1)
    checks: list[str] | None = Field(default=None, min_length=1)


@dataclass(frozen=True)
class Sample:
    line: Line
    pcm: bytes = b""


def read_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
            16000,
            1,
            2,
        ) or not 0 < f.getnframes() <= 16_000 * 60:
            raise ValueError(f"{path.name}: 需要不超过 60 秒的单声道 16 kHz PCM16")
        pcm = f.readframes(f.getnframes())
        if len(pcm) != f.getnframes() * 2:
            raise ValueError(f"{path.name}: 音频截断")
        return pcm


def lines(lang: str, corpus: Path) -> list[Line]:
    rows = [
        Line.model_validate_json(s)
        for s in corpus.read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("语料 ID 重复")
    rows = [
        r
        for r in rows
        if lang == "all" or (lang == "both" and r.lang in {"zh", "en"}) or r.lang == lang
    ]
    if not rows or any(
        not units(r.text, r.lang) or any(not c.strip() for c in (r.checks or [])) for r in rows
    ):
        raise ValueError("语料为空或缺少有效原文、关键词")
    return rows


def synthesize(audio: Path, lang: str) -> None:
    """Create one set of paired inputs, never replacing existing recordings."""
    from src.engines.pipeline.sherpa_tts import MeloSherpaTts, melo_model_ready

    if not melo_model_ready():
        raise ValueError("缺少本地 MeloTTS，未下载")
    rows = lines(lang, CORPUS)
    audio.mkdir(parents=True, exist_ok=False)
    voice = MeloSherpaTts()
    try:
        voice.start()
        deadline = time.monotonic() + 120
        while voice.warming_up and time.monotonic() < deadline:
            time.sleep(0.05)
        if not voice.configured:
            raise ValueError("MeloTTS 未就绪")
        for row in rows:
            pcm = voice.synthesize(row.text, language=row.lang)
            if not pcm:
                raise ValueError(f"{row.id}: 合成失败")
            with (audio / f"{row.id}.wav").open("xb") as handle, wave.open(handle, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                wav.writeframes(pcm)
    finally:
        voice.stop()


def samples(model: str, audio: Path | None, lang: str, corpus: Path = CORPUS) -> list[Sample]:
    if (model in ASR) != (audio is not None):
        raise ValueError("识别必须指定 --audio；翻译直接使用语料原文，不接受音频")
    rows = lines(lang, corpus)
    if model in MT and any(not r.checks for r in rows):
        raise ValueError("纯转写语料不能用于翻译评分")
    if model in ASR and any(not supports_asr_language(ASR[model], r.lang) for r in rows):
        raise ValueError("模型不支持所选语言；纯英文模型需指定 --lang en")
    return [Sample(r, read_pcm(audio / f"{r.id}.wav") if audio else b"") for r in rows]


def units(text: str, lang: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    if lang == "en":
        return re.findall(r"[a-z0-9]+(?:'[a-z]+)?|[^\W_a-z0-9]", text)
    return [c for c in text if c.isalnum()]


def edits(reference: list[str], hypothesis: list[str]) -> int:
    prev = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        row = [i]
        for j, actual in enumerate(hypothesis, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (word != actual)))
        prev = row
    return prev[-1]


def matches(line: Line, output: str) -> bool:
    text = unicodedata.normalize("NFKC", output).casefold().replace("’", "'")
    if not line.checks:
        raise ValueError("缺少翻译关键词")
    return all(any(term and term in text for term in group.split("|")) for group in line.checks)


def require_files(source: ModelSource | None) -> None:
    if not source or not source.manifest or not source.manifest.ready(source.path):
        raise ValueError("模型文件缺失或校验失败；未下载、未回退")


@dataclass
class Runner[Output]:
    start: Callable[[], None]
    ready: Callable[[], bool]
    loading: Callable[[], bool]
    infer: Callable[[Sample], Output | None]
    stop: Callable[[], None]


def verified_asr(model: str) -> AsrBackend:
    mid = ASR[model]
    require_files(asr_source(mid))
    cfg = AppConfigModel(
        economy_asr_backend="local",
        economy_asr_game_model=mid,
        economy_asr_mic_model=mid,
        device_preference="cpu",
        hotwords=[],
    )
    return build_channel_asr(cfg)[Direction.INBOUND]


def verified_mt(model: str) -> HyMtLocal | NllbCt2Mt:
    mt: HyMtLocal | NllbCt2Mt
    if model == "nllb":
        require_files(nllb_source(DEFAULT_NLLB_MODEL))
        mt = NllbCt2Mt(auto_download=False, device_preference="cpu")
    elif model in MT:
        spec = hymt_model(model)
        require_files(hymt_source(model))
        mt = HyMtLocal(
            repo_id=spec.repo_id,
            filename=spec.filename,
            auto_download=False,
            device_preference="cpu",
        )
    else:
        raise ValueError("未知型号")
    return mt


def backend(model: str, *, use_callouts: bool = False) -> Runner[str]:
    if use_callouts and model != "nllb":
        raise ValueError("口令规则只适用于 NLLB")
    if model in ASR:
        asr = verified_asr(model)
        return Runner(
            asr.start,
            lambda: asr.configured,
            lambda: bool(getattr(asr, "warming_up", False)),
            lambda s: asr.recognize(s.pcm, language=s.line.lang),
            asr.stop,
        )
    mt = verified_mt(model)

    def translate(sample: Sample) -> str | None:
        line = sample.line
        target = "en" if line.lang == "zh" else "zh"
        if isinstance(mt, NllbCt2Mt):
            return mt.translate(
                line.text, source_lang=line.lang, target_lang=target, use_callouts=use_callouts
            )
        return mt.translate(line.text, source_lang=line.lang, target_lang=target)

    return Runner(
        mt.start,
        lambda: mt.configured,
        lambda: mt.warming_up,
        translate,
        mt.stop,
    )


def measure(
    group: list[Sample], infer: Callable[[Sample], str | None], show: bool
) -> dict[str, object]:
    durations = []
    errors = total = audio_bytes = 0
    failed = []
    empty = []
    outputs = {}
    digest = hashlib.sha256()
    lang = group[0].line.lang
    cpu_start = time.process_time()
    for sample in group:
        line = sample.line
        digest.update(hashlib.sha256(line.model_dump_json().encode()).digest())
        digest.update(hashlib.sha256(sample.pcm).digest())
        start = time.perf_counter()
        text = (infer(sample) or "").strip()
        durations.append((time.perf_counter() - start) * 1000)
        if not text:
            empty.append(line.id)
        if show:
            outputs[line.id] = text
        if sample.pcm:
            audio_bytes += len(sample.pcm)
            ref = units(line.text, lang)
            total += len(ref)
            distance = edits(ref, units(text, lang))
            errors += distance
            passed = distance == 0
        else:
            passed = matches(line, text)
        if not passed:
            failed.append(line.id)
    report: dict[str, object] = {
        "sha256": digest.hexdigest(),
        "count": len(group),
        "cpu_s": round(time.process_time() - cpu_start, 3),
        "empty": empty,
        "failed": failed,
        "p50_ms": round(statistics.median(durations), 1),
        "p95_ms": round(sorted(durations)[math.ceil(0.95 * len(group)) - 1], 1),
    }
    if show:
        report["outputs"] = outputs
    if audio_bytes:
        report.update(
            metric="WER" if lang == "en" else "CER",
            errors=errors,
            units=total,
            error_rate=round(errors / total, 4),
            audio_s=round(audio_bytes / 32000, 3),
            rtf=round(sum(durations) * 32 / audio_bytes, 4),
        )
    else:
        report.update(metric="all_keyword_groups", hits=len(group) - len(failed))
    return report


@contextmanager
def ready_backend[Output](runner: Runner[Output]) -> Iterator[float]:
    """One verified process-local backend; stop even on failed load or inference."""
    start = time.perf_counter()
    try:
        runner.start()
        while runner.loading():
            if time.perf_counter() - start > 120:
                raise ValueError("模型未就绪")
            time.sleep(0.02)
        if not runner.ready():
            raise ValueError("模型加载失败，请检查运行库；未回退")
        yield round((time.perf_counter() - start) * 1000, 1)
    finally:
        runner.stop()


def run(model: str, items: list[Sample], show: bool = False) -> dict[str, object]:
    runner = backend(model)
    with ready_backend(runner) as load_ms:
        result: dict[str, object] = {
            "model": model,
            "device": "cpu",
            "path": "model_only",
            "load_ms": load_ms,
        }
        for lang in ("en", "zh", "ja", "ko"):
            group = [s for s in items if s.line.lang == lang]
            if group:
                runner.infer(group[0])
                result[lang] = measure(group, runner.infer, show)
        if sys.platform == "linux":
            import resource

            result["process_peak_mib"] = round(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
            )
        return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["make-audio", *ASR, *MT])
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--lang", choices=["en", "zh", "ja", "ko", "both", "all"], default="both")
    parser.add_argument(
        "--show-outputs",
        action="store_true",
        help="Include recognized or translated text in stdout",
    )
    args = parser.parse_args(argv)
    offline.enable()
    try:
        if args.model == "make-audio":
            if args.corpus != CORPUS:
                parser.error("make-audio 仅支持内置语料")
            if args.audio is None:
                parser.error("请用 --audio 指定新的输出目录")
            synthesize(args.audio, args.lang)
            return 0
        report = run(
            args.model, samples(args.model, args.audio, args.lang, args.corpus), args.show_outputs
        )
    except (ValueError, OSError, EOFError, wave.Error, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False))
    return int(any(isinstance(part, dict) and part["empty"] for part in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
