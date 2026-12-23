"""Unit tests for offline model catalog labels and defaults."""

from __future__ import annotations

from src.engines.pipeline.model_catalog import (
    KOKORO_OPTIONS,
    NLLB_OPTIONS,
    format_kokoro_info,
    format_option_label,
    format_ram_label,
    nllb_option_by_id,
    recommended_nllb_option,
)
from src.models.config import AppConfigModel


def test_nllb_options_include_recommended() -> None:
    assert any(opt.recommended for opt in NLLB_OPTIONS)
    rec = recommended_nllb_option()
    assert rec.recommended is True
    assert "600M" in rec.title


def test_format_option_label_contains_mb_and_ram() -> None:
    opt = recommended_nllb_option()
    label = format_option_label(opt)
    assert "MB" in label
    assert "内存" in label
    assert "★推荐" in label
    assert str(opt.download_mb) in label


def test_format_option_label_non_recommended() -> None:
    opt = next(o for o in NLLB_OPTIONS if not o.recommended)
    label = format_option_label(opt)
    assert "MB↓" in label
    assert "★推荐" not in label


def test_nllb_ids_match_config_default() -> None:
    cfg = AppConfigModel()
    assert nllb_option_by_id(cfg.economy_nllb_model) is not None
    assert cfg.economy_nllb_model == recommended_nllb_option().id
    assert cfg.economy_offline_setup_done is False


def test_nllb_option_by_id_unknown() -> None:
    assert nllb_option_by_id("does-not-exist") is None
    assert nllb_option_by_id(None) is None


def test_format_ram_label() -> None:
    assert format_ram_label(500) == "~500MB"
    assert format_ram_label(1200) == "~1.2GB"
    assert format_ram_label(2800) == "~2.8GB"


def test_kokoro_info_line() -> None:
    assert KOKORO_OPTIONS
    info = format_kokoro_info()
    assert "Kokoro" in info
    assert "350" in info or "MB" in info
    assert "内存" in info


def test_automatic_model_tracks_input_language_without_overriding_fixed_choices() -> None:
    from src.engines.pipeline.model_catalog import (
        SENSEVOICE,
        ZIPFORMER_EN,
        ZIPFORMER_ZH_EN,
        resolve_asr_model,
    )
    from src.engines.pipeline.model_sources import asr_source

    for language, model in [
        ("en", ZIPFORMER_EN),
        ("zh", ZIPFORMER_ZH_EN),
        ("ja", SENSEVOICE),
        ("ko", SENSEVOICE),
    ]:
        assert resolve_asr_model("auto", language) == model
        assert resolve_asr_model("faster-whisper-medium", language) == "faster-whisper-medium"
        source = asr_source(model)
        assert source and source.manifest and source.path.name == model
        assert source.size_mb == round(source.manifest.size / 1_000_000)
    whisper = asr_source("faster-whisper-medium")
    assert whisper and whisper.path.name == "faster-whisper-medium"


def test_check_model_files_is_read_only_and_detects_corruption(tmp_path):
    import hashlib

    from src.engines.pipeline.model_sources import ModelSource, check_model_files
    from src.utils.model_fetch import ModelFile, RepoManifest

    item = ModelFile("model.bin", 4, hashlib.sha256(b"good").hexdigest())
    manifest = RepoManifest("example/model", "fixed", (item,))
    source = ModelSource("test", "", (), tmp_path, manifest=manifest)
    assert check_model_files(source) == "缺少文件"
    model = tmp_path / item.path
    model.write_bytes(b"good")
    assert check_model_files(source) == "文件已校验"
    model.write_bytes(b"oops")
    assert check_model_files(source) == "校验失败"
    assert list(tmp_path.iterdir()) == [model]
