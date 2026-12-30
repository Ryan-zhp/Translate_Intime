"""Offline input selection tests; no Parquet runtime or downloaded speech required."""

import hashlib
import json

import pytest

from scripts import benchmark_local as bench
from scripts import prepare_fleurs as prep


def test_prepare_verify_before_reading_and_never_overwrite(tmp_path, monkeypatch):
    output = tmp_path / "clips"
    source = tmp_path / "en_us.parquet"
    source.write_bytes(b"bad")
    monkeypatch.setitem(prep.FILES, "en", ("en_us", 3, hashlib.sha256(b"abc").hexdigest()))
    monkeypatch.setattr(prep, "records", lambda _: pytest.fail("unverified input"))
    with pytest.raises(ValueError, match="SHA-256"):
        prep.extract(tmp_path, output, ["en"], 1)
    assert not output.exists()
    output.mkdir()
    with pytest.raises(FileExistsError):
        prep.extract(tmp_path, output, ["en"], 1)


def test_prepare_unique_ids_lengths_and_missing_samples(tmp_path, monkeypatch):
    data = b"fixture"
    (tmp_path / "ja_jp.parquet").write_bytes(data)
    monkeypatch.setitem(prep.FILES, "ja", ("ja_jp", len(data), hashlib.sha256(data).hexdigest()))
    rows = [
        {"id": i, "transcription": "テスト", "num_samples": n, "audio": {"bytes": data}}
        for i, n in [(1, 47999), (2, 48000), (2, 64000), (3, 160001), (4, 160000)]
    ]
    monkeypatch.setattr(prep, "records", lambda _: iter(rows))
    monkeypatch.setattr(prep, "decode", lambda _, n: bytes(n * 2))
    output = tmp_path / "clips"
    with pytest.raises(ValueError, match="不足"):
        prep.extract(tmp_path, output, ["ja"], 3)
    assert not output.exists()
    prep.extract(tmp_path, output, ["ja"], 2)
    manifest = json.loads((output / "manifest.json").read_text())
    items = bench.samples("sensevoice", output, "all", output / "corpus.jsonl")
    assert [i.line.id for i in items] == ["ja_2", "ja_4"]
    assert [hashlib.sha256(i.pcm).hexdigest() for i in items] == [
        c["pcm_sha256"] for c in manifest["clips"]
    ]


def test_boost_control_leaves_silence_and_loud_clips_unchanged():
    import struct

    for pcm in [bytes(8), struct.pack("<hh", -32768, 10), struct.pack("<hh", 0, 16384)]:
        assert prep.boost_quiet(pcm) == pcm
    assert prep.boost_quiet(struct.pack("<hh", -64, 32)) == struct.pack("<hh", -16384, 8192)
