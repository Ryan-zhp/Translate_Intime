"""Offline entry points must refuse work before any request or device capture."""

import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from src.core.dota_coach import DotaCoachBridge
from src.core.pipeline import TranslationPipeline
from src.core.silero_vad import SileroVadEngine
from src.core.typed_translate import synthesize_edge_tts, translate_text
from src.engines.factory import create_engine
from src.engines.pipeline import engine, offline_resources
from src.engines.pipeline.model_manifests import NLLB
from src.engines.pipeline.nllb_mt import NllbCt2Mt
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.http_download import fetch_resumable


@pytest.fixture
def local(monkeypatch, tmp_path):
    monkeypatch.setattr(offline, "_enabled", True)
    monkeypatch.setenv("SOUNDFERRY_RESOURCE_DIR", str(tmp_path))
    return AppConfigModel(
        translation_mode="economy", economy_asr_backend="local", log_dir=str(tmp_path)
    )


def test_real_process_policy_blocks_tcp_and_dns():
    # Hooks are intentionally irreversible: exercise the actual switch only in a child.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import socket
from src.utils import offline
offline.enable()
offline.enable()
with socket.socket() as sock:
    for op in (lambda: socket.getaddrinfo('localhost', 80), lambda: sock.connect(('127.0.0.1', 1))):
        try:
            op()
        except PermissionError:
            continue
        raise AssertionError('network call escaped')
""",
        ],
        check=True,
        timeout=12,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("translation_mode", "volc"),
        ("economy_asr_backend", "dashscope"),
        ("economy_asr_backend", "qwen_flash"),
        ("economy_asr_backend", "doubao_flash"),
        ("economy_mt_backend", "llm"),
        ("economy_mt_backend", "auto"),
        ("economy_mt_backend", "mymemory"),
    ],
)
def test_pipeline_denies_nonlocal_backends(local, field, value):
    p = TranslationPipeline(local.model_copy(update={field: value}))
    ok, reason = p.can_start()
    assert not ok and "离线" in reason
    with pytest.raises(offline.OfflineError):
        create_engine(p.mode, p._config, p._engine_callbacks())


def test_no_cloud_fallback_or_model_fetch(local, monkeypatch, tmp_path):
    online = MagicMock(side_effect=AssertionError("unexpected online service"))
    monkeypatch.setattr("httpx.stream", online)
    monkeypatch.setattr("src.core.silero_vad.urlopen", online)
    monkeypatch.setattr(engine, "_build_edge", online)
    monkeypatch.setattr(engine, "AutoMt", online)
    assert isinstance(engine.build_economy_mt(local), NllbCt2Mt)
    for backend in ("kokoro", "melo"):
        engine.build_tts(local.model_copy(update={"economy_tts_backend": backend}))
    with pytest.raises(offline.OfflineError):
        engine.build_tts(local.model_copy(update={"economy_tts_backend": "edge"}))
    with pytest.raises(offline.OfflineError):
        fetch_resumable("https://example.invalid/", tmp_path / "file")
    with pytest.raises(offline.OfflineError):
        NLLB[local.economy_nllb_model].fetch(tmp_path, label="test", key="test")
    assert not SileroVadEngine(sample_rate=16000)._download_model()
    online.assert_not_called()


async def test_side_tools_do_not_make_requests(local, monkeypatch):
    online = MagicMock(side_effect=AssertionError("unexpected request"))
    monkeypatch.setattr("httpx.AsyncClient", online)
    monkeypatch.setattr("httpx.Client", online)
    with pytest.raises(offline.OfflineError):
        await translate_text("private", "en", "zh")
    with pytest.raises(offline.OfflineError):
        await synthesize_edge_tts("private", "en")
    assert not DotaCoachBridge().ask("private")
    online.assert_not_called()


def test_missing_files_stop_before_capture(local, monkeypatch):
    p = TranslationPipeline(local)
    capture = MagicMock(side_effect=AssertionError("opened device before preflight"))
    monkeypatch.setattr("src.core.pipeline.AudioCapture", capture)
    with pytest.raises(offline.OfflineError, match="识别模型"):
        p.start_channel(Direction.OUTBOUND, play_voice=False)
    capture.assert_not_called()
    p.close_engine()


def test_subtitles_need_no_voice_files(local, monkeypatch):
    monkeypatch.setattr(offline_resources, "_asr_ready", lambda _id: True)
    monkeypatch.setattr("src.utils.model_fetch.RepoManifest.ready", lambda self, path: True)
    cfg = local.model_copy(update={"economy_tts_backend": "edge"})
    offline_resources.check_channel(cfg, Direction.INBOUND, False)
    with pytest.raises(offline.OfflineError, match="朗读"):
        offline_resources.check_channel(cfg, Direction.INBOUND, True)


def test_offline_nllb_rejects_unverified_weights(local, tmp_path):
    mt = engine.build_economy_mt(local)
    mt.cache_dir.mkdir(parents=True, exist_ok=True)
    (mt.cache_dir / "model.bin").write_bytes(bytes(1_000_001))
    assert not mt._ensure_model_files()


def test_full_offline_factory_uses_local_backends_without_fallback(local, monkeypatch):
    from src.engines.pipeline.kokoro_tts import KokoroOnnxTts

    monkeypatch.setattr("src.utils.model_fetch.RepoManifest.ready", lambda self, path: True)
    monkeypatch.setattr(offline_resources, "matches_sha256", lambda path, digest: True)
    for direction in Direction:
        offline_resources.check_channel(local, direction, True)
    asrs, mt, tts = engine.build_economy_backends(local)
    assert set(asrs) == set(Direction)
    assert isinstance(mt, NllbCt2Mt) and not mt._auto_download
    assert isinstance(tts, KokoroOnnxTts) and not tts._auto_download


@pytest.mark.parametrize("language", ["en", "zh", "ja", "ko"])
def test_auto_checks_only_the_model_loaded_by_the_channel(local, monkeypatch, language):
    from src.engines.pipeline.model_catalog import resolve_asr_model
    from src.engines.pipeline.model_manifests import SHERPA_ASR
    from src.utils.model_fetch import RepoManifest

    other = "en" if language == "zh" else "zh"
    cfg = local.model_copy(
        update={
            "source_language": other,
            "target_language": language,
            "economy_asr_game_model": "auto",
            "economy_asr_mic_model": "auto",
        }
    )
    paths = []

    def ready(manifest, path):
        paths.append((manifest, path))
        return True

    monkeypatch.setattr(RepoManifest, "ready", ready)
    asrs = engine.build_channel_asr(cfg)
    for direction, lang in [(Direction.INBOUND, language), (Direction.OUTBOUND, other)]:
        paths.clear()
        offline_resources.check_channel(cfg, direction, False)
        model = resolve_asr_model("auto", lang)
        assert asrs[direction].model_id == model
        assert [m for m, _ in paths] == [SHERPA_ASR[model], NLLB[cfg.economy_nllb_model]]
        assert paths[0][1].name == model


def test_mismatched_fixed_model_is_not_loaded_or_silently_switched(local, monkeypatch):
    from src.engines.pipeline.model_catalog import XASR

    cfg = local.model_copy(update={"target_language": "ja", "economy_asr_game_model": XASR})
    monkeypatch.setattr(
        offline_resources, "_asr_ready", lambda model: pytest.fail("wrong language")
    )
    with pytest.raises(offline.OfflineError, match="不支持当前输入语言"):
        offline_resources.check_channel(cfg, Direction.INBOUND, False)


@pytest.mark.parametrize("name", ["hy-mt2-1.8b", "hy-mt3-1.8b"])
def test_offline_hymt_checks_selected_weights_and_never_falls_back(local, monkeypatch, name):
    from src.engines.pipeline.llm_mt import CachedMt, HyMtLocal, hymt_model
    from src.engines.pipeline.model_manifests import HYMT

    cfg = local.model_copy(update={"economy_mt_backend": "hymt", "economy_hymt_model": name})
    monkeypatch.setattr(offline_resources, "_asr_ready", lambda _: True)
    forbidden = MagicMock(side_effect=AssertionError("unexpected fallback or network"))
    monkeypatch.setattr(engine, "FallbackMt", forbidden)
    monkeypatch.setattr(engine, "AutoMt", forbidden)
    monkeypatch.setattr("src.utils.model_fetch.RepoManifest.fetch", forbidden)
    mt = engine.build_economy_mt(cfg)
    assert isinstance(mt, HyMtLocal) and not mt._auto_download
    assert mt.model_path.name == hymt_model(name).filename
    assert not mt._download()
    with pytest.raises(offline.OfflineError, match="Hy-MT"):
        offline_resources.check_channel(cfg, Direction.INBOUND, False)
    expected = HYMT[hymt_model(name).repo_id]
    monkeypatch.setattr(
        "src.utils.model_fetch.RepoManifest.ready",
        lambda self, path: self is expected and path == mt.model_path.parent,
    )
    monkeypatch.setattr(offline_resources, "find_spec", lambda _: None)
    with pytest.raises(offline.OfflineError, match="llama-cpp-python"):
        offline_resources.check_channel(cfg, Direction.INBOUND, False)
    monkeypatch.setattr(offline_resources, "find_spec", lambda _: object())
    offline_resources.check_channel(cfg, Direction.INBOUND, False)
    instance = engine.EconomyPipelineEngine(config=cfg, callbacks=MagicMock(), mt=mt)
    assert isinstance(instance._mt, CachedMt) and instance._mt.inner is mt
    instance.close()
    forbidden.assert_not_called()


def test_offline_unknown_hymt_does_not_substitute_default(local):
    cfg = local.model_copy(
        update={"economy_mt_backend": "hymt", "economy_hymt_model": "not-a-model"}
    )
    with pytest.raises(offline.OfflineError, match="未知"):
        offline_resources.check_settings(cfg)
    with pytest.raises(offline.OfflineError, match="未知"):
        engine.build_economy_mt(cfg)
