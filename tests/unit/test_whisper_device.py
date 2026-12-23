"""faster-whisper picks CUDA from CTranslate2's own device count."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from src.engines.pipeline.whisper_asr import _resolve_device


@pytest.mark.parametrize(("count", "expected"), [(1, "cuda"), (0, "cpu")])
def test_auto_follows_ctranslate2_gpu_count(monkeypatch, count: int, expected: str) -> None:
    fake = SimpleNamespace(get_cuda_device_count=lambda: count)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake)

    assert _resolve_device("auto") == expected


def test_explicit_preference_wins(monkeypatch) -> None:
    fake = SimpleNamespace(get_cuda_device_count=lambda: 0)
    monkeypatch.setitem(sys.modules, "ctranslate2", fake)

    assert _resolve_device("cuda") == "cuda"
    assert _resolve_device("cpu") == "cpu"


def test_turbo_uses_its_pinned_multilingual_files_not_a_legacy_cache(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from src.engines.pipeline.cpu_budget import cpu_budget
    from src.engines.pipeline.engine import build_channel_asr
    from src.engines.pipeline.model_sources import asr_source
    from src.models.config import AppConfigModel
    from src.models.enums import Direction
    from src.utils.model_fetch import RepoManifest

    monkeypatch.setenv("SOUNDFERRY_RESOURCE_DIR", str(tmp_path))
    key = "faster-whisper-large-v3-turbo"
    cfg = AppConfigModel(
        economy_asr_backend="local", economy_asr_game_model=key, device_preference="cpu"
    )
    asr = build_channel_asr(cfg)[Direction.INBOUND]
    source = asr_source(key)
    assert source.path.name == key and source.size_mb == 1622
    assert {i.path for i in source.manifest.files} == {
        "config.json",
        "preprocessor_config.json",
        "model.bin",
        "tokenizer.json",
        "vocabulary.json",
    }
    fetch = Mock()
    load = Mock()
    monkeypatch.setattr(RepoManifest, "fetch", fetch)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=load))
    assert asr._load_model()
    assert fetch.call_args.args[0] == source.path
    load.assert_called_once_with(
        str(source.path),
        device="cpu",
        compute_type="int8",
        local_files_only=True,
        cpu_threads=cpu_budget().asr,
    )


@pytest.mark.parametrize(
    ("size", "device", "preview"),
    [("large-v3-turbo", "cpu", False), ("large-v3-turbo", "cuda", True), ("medium", "cpu", True)],
)
def test_preview_depends_on_loaded_device(tmp_path, monkeypatch, size, device, preview):
    from unittest.mock import Mock

    from src.engines.pipeline import whisper_asr
    from src.utils.model_fetch import RepoManifest

    monkeypatch.setenv("SOUNDFERRY_RESOURCE_DIR", str(tmp_path))
    monkeypatch.setattr(whisper_asr, "_resolve_device", lambda _: device)
    monkeypatch.setattr(RepoManifest, "ready", lambda *_: True)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Mock()))
    model = whisper_asr.FasterWhisperAsr(
        model_id=f"faster-whisper-{size}", device_preference="auto"
    )
    assert model._load_model()
    assert model.preview_supported is preview
    kwargs = sys.modules["faster_whisper"].WhisperModel.call_args.kwargs
    assert ("cpu_threads" in kwargs) == (device == "cpu")
