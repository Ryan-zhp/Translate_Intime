"""Silero VAD model file recovery (download faked, no network)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from src.core import silero_vad
from src.core.silero_vad import SileroVadEngine


def test_truncated_model_is_redownloaded_once(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "silero_vad.onnx"
    model.write_bytes(b"truncated")
    downloads: list[Path] = []
    opened: list[bytes] = []

    def fake_urlretrieve(url: str, target: Path, *, reporthook=None) -> None:
        del url
        downloads.append(Path(target))
        Path(target).write_bytes(b"good")

    def fake_open(self: SileroVadEngine) -> None:
        data = self.model_path.read_bytes()
        opened.append(data)
        if data != b"good":
            raise RuntimeError("INVALID_PROTOBUF")

    monkeypatch.setattr(silero_vad, "_fetch", fake_urlretrieve)
    monkeypatch.setattr(SileroVadEngine, "_open_session", fake_open)
    monkeypatch.setattr(silero_vad, "SILERO_VAD_SHA256", hashlib.sha256(b"good").hexdigest())

    assert SileroVadEngine(model)._load() is True
    assert opened == [b"truncated", b"good"]
    assert downloads == [model.with_name("silero_vad.onnx.part")]
    assert model.read_bytes() == b"good"
    assert not model.with_name("silero_vad.onnx.part").exists()


def test_download_with_wrong_hash_is_rejected(tmp_path: Path, monkeypatch) -> None:
    model = tmp_path / "silero_vad.onnx"
    fetched: list[str] = []

    def tampered(url: str, target: Path, *, reporthook=None) -> None:
        fetched.append(url)
        Path(target).write_bytes(b"<html>mirror error</html>")

    monkeypatch.setattr(silero_vad, "_fetch", tampered)

    assert SileroVadEngine(model)._load() is False
    assert len(fetched) == len(silero_vad.silero_vad_urls())
    assert not model.exists()
    assert not model.with_name("silero_vad.onnx.part").exists()


@pytest.mark.parametrize("existing", [False, True])
def test_failed_download_leaves_no_partial_file(tmp_path: Path, monkeypatch, existing) -> None:
    model = tmp_path / "silero_vad.onnx"
    if existing:
        model.write_bytes(b"truncated")

    def broken_urlretrieve(url: str, target: Path, *, reporthook=None) -> None:
        del url
        Path(target).write_bytes(b"half")
        raise OSError("connection reset")

    def fake_open(self: SileroVadEngine) -> None:
        raise RuntimeError("INVALID_PROTOBUF")

    monkeypatch.setattr(silero_vad, "_fetch", broken_urlretrieve)
    monkeypatch.setattr(SileroVadEngine, "_open_session", fake_open)

    assert SileroVadEngine(model)._load() is False
    assert not model.exists()
    assert not model.with_name("silero_vad.onnx.part").exists()


def test_new_stream_shares_session_but_not_recurrent_state() -> None:
    from unittest.mock import Mock

    import numpy as np

    model = SileroVadEngine()
    with pytest.raises(RuntimeError, match="not ready"):
        model.new_stream()
    model._input_names = {"input", "state", "sr"}
    model._available = True
    model._session = Mock()
    model._session.run.side_effect = lambda _, inputs: (np.array([0.3]), inputs["state"] + 1)
    x = np.zeros(512, dtype=np.float32)
    model.prob(x)
    other = model.new_stream()
    assert other._session is model._session and other._state is None
    other.prob(x)
    other.prob(x)
    np.testing.assert_array_equal(model._state, 1)
    np.testing.assert_array_equal(other._state, 2)
    other.reset()
    np.testing.assert_array_equal(model._state, 1)
