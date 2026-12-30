"""Extract fixed Google FLEURS test clips from local, verified Parquet files.

Obtain parquet-data/<config>/test-00000-of-00001.parquet at REVISION as
<config>.parquet. Requires pyarrow and soundfile only when extracting.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FILES = {
    "en": ("en_us", 401722686, "6428a4d04d3aac29e16b45e039bb1470a8bd7aa334cf92f7984c9c520d1f234d"),
    "zh": (
        "cmn_hans_cn",
        695674033,
        "87c0aebbe183f3a36ac87b5c3421b6ab57036824744ff695029a3f858e7622fd",
    ),
    "ja": ("ja_jp", 541651710, "e954b67e934b9a31d7a74a070a75225379660d50c8d1aacdb755852c57f23e6b"),
    "ko": ("ko_kr", 291159866, "1a8319fc61c7996e8c15acde633786de97054e28ae1e463eb13901716176a7ec"),
}


def records(path: Path) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    columns = ["id", "transcription", "num_samples", "audio"]
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns):
        yield from batch.to_pylist()


def decode(data: bytes, frames: int) -> bytes:
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(data)) as audio:
        if (audio.samplerate, audio.channels, len(audio)) != (16000, 1, frames):
            raise ValueError("FLEURS 音频元数据不符")
        values = audio.read(dtype="float32")
        return (values * 32768).round().clip(-32768, 32767).astype("<i2").tobytes()


def boost_quiet(pcm: bytes) -> bytes:
    """Offline amplitude control only. Never apply this to live microphone input."""
    import numpy as np

    values = np.frombuffer(pcm, dtype="<i2").astype(float)
    peak = abs(values).max()
    if not 0 < peak < 16384:
        return pcm
    return np.rint(values * (16384 / peak)).astype("<i2").tobytes()


def extract(
    source: Path, output: Path, languages: Sequence[str], count: int, *, boost: bool = False
) -> None:
    if count < 1 or not languages or len(set(languages)) != len(languages):
        raise ValueError("样本数须为正数，语言不可为空或重复")
    if output.exists():
        raise FileExistsError(output)
    rows = []
    clips = []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        for lang in languages:
            config, size, expected = FILES[lang]
            path = source / f"{config}.parquet"
            with path.open("rb") as file:
                if (
                    path.stat().st_size != size
                    or hashlib.file_digest(file, "sha256").hexdigest() != expected
                ):
                    raise ValueError(f"{config} 文件大小或 SHA-256 校验失败")
            seen = set()
            for row in records(path):
                frames = row["num_samples"]
                key = int(row["id"])
                text = row["transcription"].strip()
                if key in seen or not text or not 3 * 16000 <= frames <= 10 * 16000:
                    continue
                seen.add(key)
                name = f"{lang}_{key}"
                pcm = decode(row["audio"]["bytes"], frames)
                if boost:
                    pcm = boost_quiet(pcm)
                with wave.open(str(root / f"{name}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                    wav.writeframes(pcm)
                rows.append(
                    json.dumps({"id": name, "lang": lang, "text": text}, ensure_ascii=False)
                )
                clips.append(
                    {"id": name, "frames": frames, "pcm_sha256": hashlib.sha256(pcm).hexdigest()}
                )
                if len(seen) == count:
                    break
            if len(seen) < count:
                raise ValueError(f"{config} 可用样本不足")
        manifest = {
            "dataset": "google/fleurs",
            "revision": REVISION,
            "split": "test",
            "license": "CC-BY-4.0",
            "boost_quiet": boost,
            "clips": clips,
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (root / "corpus.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--langs", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--count", type=int, default=20, help="每语言按文件顺序选取的不同句子数")
    parser.add_argument(
        "--boost-quiet", action="store_true", help="仅对照实验：将低峰值片段提升至 -6 dBFS"
    )
    args = parser.parse_args()
    extract(args.source, args.output, args.langs, args.count, boost=args.boost_quiet)
