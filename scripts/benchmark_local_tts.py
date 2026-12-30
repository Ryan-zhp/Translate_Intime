"""Time complete local TTS responses, not playback. One CPU model/language per process."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path
from typing import Literal

import numpy as np

from scripts import benchmark_local as bench
from scripts.replay_coverage import percentiles
from src.engines.pipeline import kokoro_tts, sherpa_tts
from src.engines.pipeline.engine import build_tts
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.file_integrity import sha256_file
from src.utils.logger import logger

Model = Literal["kokoro", "melo"]
Language = Literal["en", "zh"]
# Entire unpacked tree from the pinned sherpa archive (826530766943…), including
# lexicon, dictionaries and FSTs. Application downloads discard the archive.
_MELO_TREE = "429bdf328ed708fa725583625a46321b070000e207f0635d029e2d3fb8f969d1"


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def verify_files(model: Model) -> str:
    if model == "melo":
        if sherpa_tts.melo_model_ready() and tree_digest(sherpa_tts.melo_model_dir()) == _MELO_TREE:
            return _MELO_TREE
    elif model == "kokoro":
        # The adapter loads both languages even when only English is requested.
        root = kokoro_tts.kokoro_cache_root()
        digest = hashlib.sha256()
        for name, allowed in sorted(kokoro_tts._FILE_SHA256.items()):
            if not (root / name).is_file():
                break
            actual = sha256_file(root / name)
            if actual not in ((allowed,) if isinstance(allowed, str) else allowed):
                break
            digest.update(name.encode() + b"\0" + bytes.fromhex(actual))
        else:
            return digest.hexdigest()
    raise ValueError("语音模型文件缺失或与固定版本不符，未下载、未回退")


def backend(config: AppConfigModel) -> bench.Runner[bytes]:
    if not offline.enabled():
        raise ValueError("语音评测只允许离线模式")
    tts = build_tts(config)
    if not (
        (config.economy_tts_backend == "kokoro" and isinstance(tts, kokoro_tts.KokoroOnnxTts))
        or (config.economy_tts_backend == "melo" and isinstance(tts, sherpa_tts.MeloSherpaTts))
    ):
        raise ValueError("不能使用自动回退的合成引擎")

    def ready() -> bool:
        if not tts.configured:
            return False
        if isinstance(tts, kokoro_tts.KokoroOnnxTts):
            return tts._zh_ready and all(
                voice.sess.get_providers() == ["CPUExecutionProvider"]
                for voice in (tts._kokoro_en, tts._kokoro_zh)
            )
        return True

    return bench.Runner(
        tts.start,
        ready,
        lambda: tts.warming_up,
        lambda s: tts.synthesize(s.line.text, language=s.line.lang),
        tts.stop,
    )


def measure(runner: bench.Runner[bytes], group: list[bench.Sample]) -> dict[str, object]:
    durations: list[float] = []
    audio_bytes = 0
    failures: Counter[str] = Counter()
    cpu = 0.0
    for sample in group:
        before = time.process_time()
        start = time.perf_counter()
        pcm = runner.infer(sample)
        elapsed = time.perf_counter() - start
        cpu += time.process_time() - before
        if not pcm:
            failures["empty"] += 1
        elif len(pcm) % 2:
            failures["malformed"] += 1
        elif not np.frombuffer(pcm, "<i2").any():
            failures["silent"] += 1
        else:
            durations.append(elapsed * 1000)
            audio_bytes += len(pcm)
    return {
        "attempted": len(group),
        "failures": dict(failures),
        "latency_ms": percentiles(durations),
        "audio_s": round(audio_bytes / 32000, 4),
        "rtf": round(sum(durations) * 32 / audio_bytes, 4) if audio_bytes else None,
        "cpu_s": round(cpu, 4),
    }


def run(model: Model, lang: Language, *, reverse: bool = False) -> dict[str, object]:
    if lang not in ("en", "zh"):
        raise ValueError("仅比较中英文")
    samples = [bench.Sample(row) for row in bench.lines(lang, bench.CORPUS)]
    config = AppConfigModel(economy_tts_backend=model, device_preference="cpu")
    signature = verify_files(model)
    runner = backend(config)
    with bench.ready_backend(runner) as load_ms:
        # Same first request in both orders; this is also the warm-up, never a retry.
        first = measure(runner, samples[:1])
        warm = measure(runner, samples[::-1] if reverse else samples)
    result: dict[str, object] = {
        "model": model,
        "files_sha256": signature,
        "device": "cpu",
        "speed": config.economy_kokoro_speed,
        "lang": lang,
        "reverse": reverse,
        "corpus_sha256": hashlib.sha256(bench.CORPUS.read_bytes()).hexdigest(),
        "load_ms": load_ms,
        "first": first,
        "warm": warm,
    }
    if sys.platform == "linux":
        import resource

        result["process_peak_mib"] = round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("kokoro", "melo"))
    parser.add_argument("--lang", required=True, choices=("en", "zh"))
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args(argv)
    offline.enable()
    logger.remove()
    try:
        # Misaki prints diagnostics while loading. Keep stdout valid JSON.
        with redirect_stdout(sys.stderr):
            report = run(args.model, args.lang, reverse=args.reverse)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return int(any(isinstance(part, dict) and part.get("failures") for part in report.values()))


if __name__ == "__main__":
    raise SystemExit(main())
