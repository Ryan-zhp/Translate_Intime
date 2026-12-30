"""Exercise the manual download path with tiny pinned files, never network or weights."""

from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from src.core.latency import InferenceMetrics
from src.core.model_management import (
    download_models,
    local_directions,
    remove_model,
    selected_sources,
)
from src.core.pipeline import TranslationPipeline
from src.engines.pipeline.engine import EconomyPipelineEngine, _Job
from src.engines.pipeline.llm_mt import CachedMt, FallbackMt
from src.engines.pipeline.model_catalog import SENSEVOICE
from src.engines.pipeline.model_sources import ModelSource
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import download_progress, offline
from src.utils.http_download import DownloadCancelledError, DownloadError
from src.utils.model_fetch import ModelFile, RepoManifest, model_write


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("SOUNDFERRY_RESOURCE_DIR", str(tmp_path))
    monkeypatch.setattr("src.utils.proxy_env.prepare_model_download_env", lambda: None)
    monkeypatch.setattr("src.utils.proxy_env.use_proxy_for_downloads", lambda: False)
    manifest = RepoManifest(
        "test/repo", "rev", (ModelFile("a.bin", 6, hashlib.sha256(b"abcdef").hexdigest()),)
    )
    path = tmp_path / "asr" / "sample"
    path.mkdir(parents=True)
    download_progress.clear()
    yield ModelSource("Sample", "", (), path, manifest=manifest)
    download_progress.clear()


def config(**kwargs):
    return AppConfigModel(
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
        economy_asr_game_model=SENSEVOICE,
        economy_asr_mic_model=SENSEVOICE,
        **kwargs,
    )


def test_management_deduplicates_and_excludes_direct_and_cloud():
    cfg = config()
    assert len(selected_sources(cfg)) == 2
    assert local_directions(config(mic_mode="direct")) == (Direction.INBOUND,)
    for values in (
        {"translation_mode": "volc"},
        {"economy_mt_backend": "auto"},
        {"enable_game": False, "mic_mode": "direct"},
        {"economy_asr_backend": "dashscope"},
    ):
        with pytest.raises(ValueError):
            selected_sources(cfg.model_copy(update=values))


def test_management_cancel_stops_mirror_and_retry_resumes(tiny, monkeypatch):
    cancel = threading.Event()
    seen = []

    def chunks():
        yield b"abc"
        cancel.set()
        yield b"def"

    @contextmanager
    def stream(*args, headers, **kwargs):
        seen.append(headers)
        resume = len(seen) > 1
        yield SimpleNamespace(
            status_code=206 if resume else 200,
            headers={"content-range": "bytes 3-5/6"} if resume else {},
            raise_for_status=lambda: None,
            iter_bytes=lambda n: iter([b"def"]) if resume else chunks(),
        )

    monkeypatch.setattr(httpx, "stream", stream)
    with pytest.raises(DownloadCancelledError):
        download_models((tiny,), cancel)
    assert seen == [{}] and download_progress.snapshot() == []
    assert (tiny.path / "a.bin.part").read_bytes() == b"abc"
    assert not (tiny.path / "a.bin").exists()
    download_models((tiny,), threading.Event())
    assert seen == [{}, {"Range": "bytes=3-"}] and tiny.manifest.ready(tiny.path)
    download_models((tiny,), threading.Event())
    assert len(seen) == 2


def test_management_offline_never_fetches(tiny, monkeypatch):
    monkeypatch.setattr(offline, "enabled", lambda: True)
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(offline.OfflineError):
        download_models((tiny,), threading.Event())
    assert not list(tiny.path.iterdir())


def test_management_remove_only_manifest_files_and_refuse_busy(tiny):
    for name in ("a.bin", "a.bin.sha256", "a.bin.part", "other.gguf", "notes.txt"):
        (tiny.path / name).write_bytes(b"abc")
    with model_write(tiny.path), pytest.raises(DownloadError):
        remove_model(tiny)
    assert remove_model(tiny) == 3
    assert sorted(p.name for p in tiny.path.iterdir()) == ["notes.txt", "other.gguf"]
    assert remove_model(tiny) == 0


def test_management_refuses_links_and_path_escape_before_deleting(tiny, tmp_path):
    target = tmp_path / "original"
    target.write_bytes(b"keep")
    (tiny.path / "a.bin").write_bytes(b"local")
    (tiny.path / "a.bin.part").symlink_to(target)
    with pytest.raises(ValueError):
        remove_model(tiny)
    assert (tiny.path / "a.bin").exists()
    outside = replace(tiny, path=tmp_path.parent)
    with pytest.raises(ValueError):
        remove_model(outside)
    link = tmp_path / "linked"
    link.symlink_to(tiny.path, target_is_directory=True)
    with pytest.raises(ValueError):
        remove_model(replace(tiny, path=link))
    with pytest.raises(ValueError):
        remove_model(
            replace(
                tiny, manifest=replace(tiny.manifest, files=(ModelFile("../../original", 4, ""),))
            )
        )
    assert target.read_bytes() == b"keep"


def test_management_inference_bounded_and_directional():
    metrics = InferenceMetrics()
    d = Direction.INBOUND
    metrics.recognition(d, 2, 0)
    assert not metrics.summary()
    for _ in range(3):
        metrics.recognition(d, 120, 100)
    assert "RTF 1.20" in metrics.summary() and "慢于实时" in metrics.summary()
    assert "轻量" not in metrics.summary()
    for _ in range(30):
        metrics.recognition(d, 20, 100)
        metrics.translation(d, 50)
    assert "30 段，RTF 0.20" in metrics.summary() and "50 ms" in metrics.summary()
    assert "麦克风" not in metrics.summary() and "慢于实时" not in metrics.summary()


def test_management_preload_reuses_backends_without_capture_or_tts(tiny, monkeypatch, tmp_path):
    from src.core import model_management

    cfg = config(log_dir=str(tmp_path / "logs"))
    pipeline = TranslationPipeline(cfg)
    monkeypatch.setattr(model_management, "selected_sources", lambda cfg: (tiny,))
    asr = Mock(configured=True, warming_up=False)
    mt = Mock(configured=True, warming_up=False, primary_ready=True)
    tts = Mock()
    engine = EconomyPipelineEngine(
        config=cfg, callbacks=Mock(write_metrics=None), asr=asr, mt=mt, tts=tts
    )
    factory = Mock(return_value=engine)
    monkeypatch.setattr("src.core.pipeline.create_engine", factory)
    with pytest.raises(ValueError, match="下载"):
        pipeline.preload_local(cfg)
    factory.assert_not_called()
    (tiny.path / "a.bin").write_bytes(b"abcdef")
    try:
        pipeline.preload_local(cfg)
        pipeline.preload_local(cfg)
        assert (
            pipeline.preloaded and not pipeline.active_channels() and not engine.active_directions
        )
        assert all(lane.worker is None and lane.preview is None for lane in engine._lanes)
        tts.start.assert_not_called()
        assert pipeline._ensure_engine() is engine and engine.start_direction(Direction.INBOUND)
        asr.start.assert_called_once()
        mt.start.assert_called_once()
        factory.assert_called_once()
        assert not pipeline.release_idle_engine()
        engine.stop_direction(Direction.INBOUND)
        asr.warming_up = True
        assert not pipeline.release_idle_engine()
        asr.warming_up = False
        assert pipeline.release_idle_engine() and not pipeline.local_engine
        asr.stop.assert_called_once()
        mt.stop.assert_called_once()
    finally:
        pipeline.close_engine()


def test_management_cached_fallback_does_not_claim_primary_ready():
    primary = Mock(configured=False, warming_up=False)
    mt = CachedMt(FallbackMt(primary, Mock(configured=True)))
    assert mt.configured and not mt.primary_ready
    primary.configured = True
    assert mt.primary_ready


def test_management_records_successful_live_calls_not_empty_results():
    asr = Mock(configured=True, warming_up=False)
    asr.recognize.side_effect = ["", "Hello world."]
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "你好。"
    engine = EconomyPipelineEngine(
        config=config(), callbacks=Mock(write_metrics=None), asr=asr, mt=mt, tts=Mock()
    )
    job = _Job(Direction.INBOUND, b"\x01\x00" * 16000, "en", "zh", False, end_turn=True)
    engine._process_job(job)
    assert not engine.inference.summary()
    engine._process_job(job)
    summary = engine.inference.summary()
    assert "1 段" in summary and "1 句" in summary and "Hello" not in summary


def test_management_repair_rechecks_same_size_file_despite_stale_sidecar(tiny, monkeypatch):
    from src.utils.file_integrity import remember_sha256

    path = tiny.path / "a.bin"
    path.write_bytes(b"broken")
    remember_sha256(path, tiny.manifest.files[0].sha256)
    assert tiny.manifest.ready(tiny.path)

    def fetch(url, dest, **kwargs):
        dest.write_bytes(b"abcdef")

    monkeypatch.setattr("src.utils.model_fetch.fetch_resumable", fetch)
    download_models((tiny,), threading.Event())
    assert path.read_bytes() == b"abcdef"


def test_closed_engine_cannot_preload_again(tmp_path):
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
    )
    asr, mt = Mock(configured=True), Mock(configured=True)
    engine = EconomyPipelineEngine(config=cfg, callbacks=Mock(write_metrics=None), asr=asr, mt=mt)
    engine.close()
    with pytest.raises(ValueError):
        engine.preload_local((Direction.INBOUND,))
    asr.start.assert_not_called()
    mt.start.assert_not_called()


@pytest.mark.parametrize("failed", ["asr", "mt", "tts"])
def test_partial_backend_start_is_released_and_retryable(tmp_path, failed):
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
    )
    backends = {name: Mock(configured=True, warming_up=False) for name in ("asr", "mt", "tts")}
    bad = backends[failed]
    bad.start.side_effect = [RuntimeError("partial load"), None]
    engine = EconomyPipelineEngine(config=cfg, callbacks=Mock(write_metrics=None), **backends)
    try:
        with pytest.raises(RuntimeError, match="partial load"):
            if failed == "tts":
                engine.start_direction(Direction.INBOUND, play_voice=True)
            else:
                engine.preload_local((Direction.INBOUND,))
        assert not engine.active_directions
        bad.stop.assert_called_once()
        assert engine.start_direction(Direction.INBOUND, play_voice=True)
        assert bad.start.call_count == 2
    finally:
        engine.close()
    assert bad.stop.call_count == 2


def test_management_checks_peak_disk_space_before_any_network(tiny, monkeypatch):
    from collections import namedtuple

    from src.core import model_management

    usage = namedtuple("Usage", "total used free")
    monkeypatch.setattr(model_management.shutil, "disk_usage", lambda _path: usage(10, 9, 128))
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(OSError, match="磁盘空间不足"):
        download_models((tiny,), threading.Event())
    assert not list(tiny.path.iterdir())


def test_management_space_estimate_accounts_for_resumable_partial(tiny):
    from src.core.model_management import _required_download_bytes

    part = tiny.path / "a.bin.part"
    part.write_bytes(b"abc")
    root, required = _required_download_bytes((tiny,))
    assert root == tiny.path and required == 3


def test_management_oversized_partial_is_estimated_as_full_restart(tiny):
    from src.core.model_management import _required_download_bytes

    part = tiny.path / "a.bin.part"
    part.write_bytes(b"abcdefg")
    _root, required = _required_download_bytes((tiny,))
    assert required == 6
