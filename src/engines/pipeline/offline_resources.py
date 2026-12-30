"""Check the selected channel's pinned files before opening any capture device."""

from __future__ import annotations

from importlib.util import find_spec

from src.engines.pipeline import kokoro_tts, sherpa_tts
from src.engines.pipeline.llm_mt import hymt_model
from src.engines.pipeline.model_catalog import (
    asr_language_problem,
    asr_option_by_id,
    channel_asr_model,
)
from src.engines.pipeline.model_sources import asr_source, hymt_source, nllb_source
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils.file_integrity import matches_sha256
from src.utils.offline import OfflineError


def check_settings(config: AppConfigModel) -> None:
    if (
        config.translation_mode != "economy"
        or config.economy_asr_backend != "local"
        or config.economy_mt_backend not in ("nllb", "hymt")
    ):
        raise OfflineError(
            "离线模式请选「经济模式」＋「本地识别」＋「NLLB 或 Hy-MT」，保存后再开启通道。"
        )

    if (
        config.economy_mt_backend == "hymt"
        and hymt_model(config.economy_hymt_model).id != config.economy_hymt_model
    ):
        raise OfflineError("未知的离线 Hy-MT 模型")


def _asr_ready(model_id: str) -> bool:
    source = asr_source(model_id)
    return bool(source and source.manifest and source.manifest.ready(source.path))


def check_voice(config: AppConfigModel, language: str) -> None:
    if config.economy_tts_backend == "melo":
        ready = sherpa_tts.melo_model_ready()
    elif config.economy_tts_backend == "kokoro":
        root = kokoro_tts.kokoro_cache_root()
        ready = all(
            matches_sha256(root / name, digest)
            for name, digest in kokoro_tts._FILE_SHA256.items()
            if language == "zh" or "zh" not in name
        )
    else:
        raise OfflineError("离线朗读只允许 Kokoro 或 MeloTTS，请切换音色引擎或关闭播放译文。")
    if not ready:
        raise OfflineError("本地语音文件缺失或校验失败，请先准备模型或关闭播放译文。")


def check_channel(config: AppConfigModel, direction: Direction, play_voice: bool) -> None:
    check_settings(config)
    if problem := asr_language_problem(config, direction):
        raise OfflineError(problem)
    outbound = direction == Direction.OUTBOUND
    model = channel_asr_model(config, direction)
    if not _asr_ready(model):
        option = asr_option_by_id(model)
        title = option.title if option else model
        raise OfflineError(f"离线识别模型缺失或校验失败：{title}。请先在联网模式下准备所选模型。")
    hymt = config.economy_mt_backend == "hymt"
    mt = hymt_source(config.economy_hymt_model) if hymt else nllb_source(config.economy_nllb_model)
    if not mt or not mt.manifest or not mt.manifest.ready(mt.path):
        name = "Hy-MT" if hymt else "NLLB"
        raise OfflineError(f"离线 {name} 翻译模型缺失或校验失败，请先在联网模式下准备所选模型。")
    if hymt and find_spec("llama_cpp") is None:
        raise OfflineError("离线 Hy-MT 需要安装 llama-cpp-python。")
    if play_voice:
        check_voice(config, config.target_language if outbound else config.source_language)
