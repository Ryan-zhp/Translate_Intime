"""Economy translation engine: utterance → ASR → MT → TTS."""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import zip_longest

from src.core.latency import AudioTrace, CaptionTrace, InferenceMetrics, PreviewEvent
from src.core.latency import InferenceStage as Stage
from src.engines.base import CaptionUpdate, EngineCallbacks, EngineMode
from src.engines.pipeline.asr import AsrBackend, DashScopeAsr, UnconfiguredAsr
from src.engines.pipeline.cloud_asr import DoubaoFlashAsr, QwenFlashAsr
from src.engines.pipeline.cloud_tts import CosyVoiceTts, DoubaoTts, FallbackTts, OpenAICompatTts
from src.engines.pipeline.glossary import DamagedTermsError, Glossary
from src.engines.pipeline.kokoro_tts import KokoroOnnxTts
from src.engines.pipeline.live_captions_asr import LiveCaptionsAsr
from src.engines.pipeline.llm_mt import (
    CachedMt,
    ChatCompletionMt,
    FallbackMt,
    HyMtLocal,
    hymt_model,
)
from src.engines.pipeline.model_catalog import SENSEVOICE, asr_language_problem, channel_asr_model
from src.engines.pipeline.mt import ArgosMt, AutoMt, MtBackend, MyMemoryMt, UnconfiguredMt
from src.engines.pipeline.qwen_asr import QwenLocalAsr, is_qwen_asr_model
from src.engines.pipeline.sentence_split import (
    ensure_terminal_punct,
    split_sentences,
)
from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr
from src.engines.pipeline.sherpa_tts import MeloSherpaTts
from src.engines.pipeline.tts import AutoTts, EdgePcmTts, TtsBackend, UnconfiguredTts
from src.engines.pipeline.tts_catalog import DEFAULT_TTS_VOICES, tts_engine
from src.engines.pipeline.utterance import UtteranceBuffer
from src.engines.pipeline.whisper_asr import FasterWhisperAsr, whisper_model_info
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline
from src.utils.hotword_files import channel_corpus
from src.utils.logger import logger

_ASR_LABELS = {
    "live_captions": "Windows Live Captions",
    "local": "本地识别",
    "qwen_flash": "Qwen3-ASR-Flash 云端识别",
    "doubao_flash": "豆包极速识别",
    "dashscope": "阿里云 Fun-ASR",
}
_MT_LABELS = {
    "nllb": "NLLB 本地翻译",
    "llm": "大模型翻译",
    "hymt": "Hy-MT 本地翻译",
    "auto": "自动翻译",
    "mymemory": "MyMemory 在线翻译",
    "argos": "Argos 本地翻译",
}
_ERR_NO_ASR = "经济模式需要 DashScope API Key（配置项或环境变量 DASHSCOPE_API_KEY）"
_ERR_NO_SDK = "经济模式需要安装 dashscope：pip install 'dashscope>=1.20'"
_ERR_NO_VOLC_ASR = "豆包极速识别需要火山 API Key（或 AppID + Access Token），请在火山设置中填写"
_ERR_NO_SHERPA = (
    "经济模式本地 ASR 不可用：未安装 sherpa-onnx (pip install sherpa-onnx) "
    "或模型下载失败，请查看日志"
)
_ERR_NO_WHISPER = (
    "经济模式本地 ASR 不可用：未安装 faster-whisper (pip install faster-whisper) "
    "或模型下载失败，请查看日志"
)
_ERR_NO_QWEN_ASR = (
    "Qwen3-ASR 不可用：安装版（EXE）未包含 torch，请改用 Whisper 或 SenseVoice"
    if getattr(sys, "frozen", False)
    else "Qwen3-ASR 不可用：需要 torch 与支持 Qwen3-ASR 的 transformers，或模型下载失败，请查看日志"
)
_ERR_NO_LIVECAPTIONS = (
    "Windows Live Captions 不可用：仅支持 Windows 11 22H2+，"
    "需安装 uiautomation (pip install uiautomation) 并开启系统实时字幕功能"
)
_WARN_LC_FALLBACK = "Live Captions 仅支持 Windows；已自动切换为本地 ASR（faster-whisper / sherpa）"
_ERR_LOG_INTERVAL = 5.0
_DIAG_LOG_INTERVAL = 5.0
_MT_LOADING_STATUS = "本地翻译模型加载中"
_ASR_OVERLAP_BYTES = 16000 * 2  # 1 second of PCM16 mono at 16 kHz
_FINAL_ASR_SILENCE = b"\x00\x00" * int(16000 * 0.4)
_FINAL_ASR_MAX_BYTES = 30 * 16000 * 2
_TERMINAL_PUNCT = ("。", "！", "？", ".", "!", "?")
# Offline ASR closes every chunk with a period, even one cut mid-sentence at a
# pause. A chunk ending on one of these words is a sentence still in progress.
_DANGLING_EN = frozenset(
    [
        "a",
        "an",
        "the",
        "to",
        "of",
        "for",
        "with",
        "from",
        "by",
        "at",
        "in",
        "on",
        "into",
        "onto",
        "about",
        "as",
        "than",
        "and",
        "or",
        "but",
        "nor",
        "so",
        "because",
        "if",
        "when",
        "while",
        "although",
        "though",
        "since",
        "until",
        "unless",
        "whether",
        "that",
        "which",
        "who",
        "whom",
        "whose",
        "where",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "this",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "not",
        "very",
        "just",
        "even",
        "more",
        "most",
        "such",
        "no",
        "every",
        "each",
        "some",
        "any",
    ]
)
_DANGLING_ZH = (
    "的", "地", "得", "在", "和", "与", "跟", "把", "被", "给", "对", "从", "向", "让",
    "因为", "但是", "所以", "而且", "如果", "虽然", "就是", "还有", "然后", "可是", "或者",
)  # fmt: skip
# Live preview: re-recognize the utterance still being captured, then translate it.
_PREVIEW_TICK_S = 0.15
_PREVIEW_MIN_BYTES = int(0.8 * 16000) * 2
_PREVIEW_STEP_BYTES = int(0.5 * 16000) * 2
_PREVIEW_MIN_INTERVAL_S = 0.8
_PREVIEW_MAX_INTERVAL_S = 3.0
_FIRST_DRAFT_RETRY_S = 1.5
# Preview runs MT about once a second, so only for backends without per-call cost.
_LOCAL_MT_BACKENDS = frozenset({"auto", "nllb", "argos", "hymt"})

# Local / offline ASR backends never require a DashScope API key.
LOCAL_ASR_BACKENDS = frozenset({"local", "live_captions", "sherpa", "whisper"})
DASHSCOPE_ASR_BACKENDS = frozenset({"dashscope", "qwen_flash"})
CLOUD_ASR_BACKENDS = DASHSCOPE_ASR_BACKENDS | {"doubao_flash"}
# Preferred default when unset; non-Windows always remaps live_captions → local.
DEFAULT_ECONOMY_ASR_BACKEND = "live_captions"


def live_captions_supported() -> bool:
    """Windows Live Captions is Win11-only; never usable on Linux/macOS."""
    return sys.platform.startswith("win")


def default_economy_asr_backend() -> str:
    """Platform-aware default: Live Captions on Windows, local ASR elsewhere."""
    if live_captions_supported():
        return DEFAULT_ECONOMY_ASR_BACKEND
    return "local"


@dataclass(slots=True)
class _PreviewDecode:
    # A buffer is append-only until its CaptionTrace is retired. Identity + length
    # identifies the exact PCM snapshot without retaining a second audio buffer.
    trace: CaptionTrace
    length: int
    overlap: bytes
    session: int
    language: str
    # Published before inference. The worker reads the result only under lane.decode.
    text: str | None = None
    pause_ms: float | None = None


@dataclass
class _Job:
    direction: Direction
    pcm: bytes
    source_lang: str
    target_lang: str
    play_voice: bool
    # Cut at the length cap mid-speech: the next chunk needs this one's tail as context.
    mid_speech: bool = False
    last_pcm: float | None = None
    session: int = 0
    end_turn: bool = False
    caption: CaptionTrace | None = None
    preview: _PreviewDecode | None = None
    queued_at: float | None = None


class _AsrLane:
    """One FIFO and one best-effort preview loop per distinct local recognizer."""

    def __init__(self, directions: tuple[Direction, ...]) -> None:
        self.directions = directions
        self.jobs: queue.Queue[_Job | None] = queue.Queue(maxsize=8)
        self.busy = threading.Event()
        self.decode = threading.Lock()
        self.waiting_for_mt = threading.Event()
        self.worker: threading.Thread | None = None
        self.preview: threading.Thread | None = None

    def has_priority_work(self) -> bool:
        return self.busy.is_set() or not self.jobs.empty()


@dataclass
class _PendingText:
    text: str
    source_lang: str
    target_lang: str
    play_voice: bool
    updated_at: float
    created_at: float
    pcm: bytes
    chunk_count: int
    last_pcm: float | None = None
    session: int = 0
    end_turn: bool = False
    caption: CaptionTrace | None = None
    mid_speech: bool = False
    generation: int = 0
    whole_checked: bool = False
    whole_text: str | None = None


@dataclass(frozen=True, slots=True)
class _FinalTranslation:
    direction: Direction
    pending: _PendingText
    queued_at: int


class _PreviewOutcome(StrEnum):
    """One synchronous attempt, separate from cumulative worker counters."""

    LOCK_BUSY = "lock_busy"
    FINAL_PRIORITY = "final_priority"
    STALE_INPUT = "stale_input"
    WARMING_UP = "warming_up"
    EMPTY = "empty"
    STALE_RESULT = "stale_result"
    PUBLISHED = "published"


@dataclass
class _PreviewState:
    generation: int = -1
    chunk_seq: int = -1
    at: float = 0.0
    audio_len: int = 0
    interval: float = _PREVIEW_MIN_INTERVAL_S
    translated_for: str = ""
    shown: str = ""
    decode: _PreviewDecode | None = None
    tried_pause: bool = False
    slow_prefix: bool = False
    retry: tuple[int, CaptionTrace | None] | None = None


@dataclass
class _TtsJob:
    direction: Direction
    session: int
    text: str
    language: str
    generation: int = 0
    trace: AudioTrace | None = None


def resolve_dashscope_api_key(config: AppConfigModel) -> str:
    key = (getattr(config, "economy_dashscope_api_key", "") or "").strip()
    if key:
        return key
    return (os.environ.get("DASHSCOPE_API_KEY") or "").strip()


def resolve_economy_asr_backend(config: AppConfigModel | object) -> str:
    """Normalize economy ASR backend id.

    Empty/unknown → platform default. On non-Windows, ``live_captions`` always
    falls back to ``local`` (Live Captions cannot capture game PCM on Linux).
    """
    pref = (getattr(config, "economy_asr_backend", None) or "").strip()
    if not pref:
        return default_economy_asr_backend()
    if pref == "live_captions" and not live_captions_supported():
        return "local"
    if pref in LOCAL_ASR_BACKENDS or pref in CLOUD_ASR_BACKENDS:
        return pref
    return default_economy_asr_backend()


def economy_asr_requires_dashscope(config: AppConfigModel | object) -> bool:
    """True only for cloud DashScope backends (Fun-ASR / Qwen3-ASR-Flash)."""
    return resolve_economy_asr_backend(config) in DASHSCOPE_ASR_BACKENDS


def task_device(config: AppConfigModel | object, task: str) -> str:
    """Per-task device (asr / mt / tts); empty falls back to the global preference."""
    specific = (getattr(config, f"economy_{task}_device", "") or "").strip()
    return specific or (getattr(config, "device_preference", "auto") or "auto")


def _volc_asr_credentials(config: AppConfigModel) -> tuple[str, str, str]:
    """(api_key, app_id, access_token) for Doubao ASR from the Volc settings."""
    from src.core.volc_engine import resolve_volc_credentials

    key, token, mode = resolve_volc_credentials(
        getattr(config, "volc_api_key", "") or "",
        getattr(config, "volc_access_token", "") or "",
    )
    if mode == "legacy":
        return "", key, token
    return key, "", ""


def _build_local_asr(hotwords: list[str], device_pref: str, local_model: str) -> AsrBackend:
    if is_qwen_asr_model(local_model):
        return QwenLocalAsr(
            model_id=local_model,
            device_preference=device_pref,
            hotwords=hotwords,
        )
    if whisper_model_info(local_model):
        return FasterWhisperAsr(
            model_id=local_model,
            device_preference=device_pref,
            hotwords=hotwords,
        )
    return SherpaOnnxAsr(
        model_id=local_model,
        device_preference=device_pref,
        hotwords=hotwords,
    )


ChannelAsr = dict[Direction, AsrBackend]


def build_channel_asr(config: AppConfigModel) -> ChannelAsr:
    """One ASR per channel; channels with the same backend/model share an instance."""
    if offline.enabled() and config.economy_asr_backend != "local":
        raise offline.OfflineError("离线模式只允许本地识别")
    asr_pref = resolve_economy_asr_backend(config)
    src, tgt = config.source_language, config.target_language
    words = {
        Direction.OUTBOUND: channel_corpus(config, src, tgt)[0],
        Direction.INBOUND: channel_corpus(config, tgt, src)[0],
    }
    # Some recognizers take only the first 50 hints. Share that budget fairly.
    combined = list(dict.fromkeys(w for pair in zip_longest(*words.values()) for w in pair if w))
    if asr_pref == "live_captions" or asr_pref not in LOCAL_ASR_BACKENDS:
        shared = _build_shared_asr(config, asr_pref, combined)
        return {Direction.OUTBOUND: shared, Direction.INBOUND: shared}
    device = task_device(config, "asr")
    by_model: dict[str, AsrBackend] = {}
    result: ChannelAsr = {}
    models = {direction: channel_asr_model(config, direction) for direction in words}
    share_model = len(set(models.values())) == 1
    for direction, model in models.items():
        if model not in by_model:
            hints = combined if share_model else words[direction]
            by_model[model] = _build_local_asr(hints, device, model)
        result[direction] = by_model[model]
    return result


def _build_shared_asr(config: AppConfigModel, asr_pref: str, hotwords: list[str]) -> AsrBackend:
    if asr_pref == "live_captions":
        # Windows Live Captions (系统级 ASR, 低占用高准确率, 仅 Win11 22H2+)
        asr: AsrBackend = LiveCaptionsAsr(device_preference=task_device(config, "asr"))
    elif asr_pref == "qwen_flash":
        asr = QwenFlashAsr(api_key=resolve_dashscope_api_key(config), hotwords=hotwords)
    elif asr_pref == "doubao_flash":
        api_key, app_id, token = _volc_asr_credentials(config)
        asr = DoubaoFlashAsr(api_key=api_key, app_id=app_id, access_token=token, hotwords=hotwords)
    else:
        api_key = resolve_dashscope_api_key(config)
        model = getattr(config, "economy_asr_model", None) or "fun-asr-realtime"
        if api_key:
            asr = DashScopeAsr(api_key=api_key, model=model, hotwords=hotwords)
        else:
            asr = UnconfiguredAsr()
    return asr


def economy_stack_label(config: AppConfigModel) -> str:
    """Status line naming the active economy ASR + MT + TTS engines."""
    asr = _ASR_LABELS.get(resolve_economy_asr_backend(config), "云端识别")
    mt = _MT_LABELS.get(getattr(config, "economy_mt_backend", "nllb") or "nllb", "翻译")
    tts = tts_engine(getattr(config, "economy_tts_backend", "kokoro")).title
    return f"经济模式：{asr} + {mt} + {tts}"


def _tts_voices(config: AppConfigModel, engine_id: str) -> tuple[str, str]:
    default_zh, default_en = DEFAULT_TTS_VOICES[engine_id]
    zh_field, en_field = f"economy_{engine_id}_voice_zh", f"economy_{engine_id}_voice_en"
    zh = (getattr(config, zh_field, "") or "").strip() or default_zh
    en = (getattr(config, en_field, "") or "").strip() or default_en
    return zh, en


def _build_kokoro(config: AppConfigModel, prefer: str) -> TtsBackend:
    voice_zh, voice_en = _tts_voices(config, "kokoro")
    return AutoTts(
        prefer=prefer,
        kokoro=KokoroOnnxTts(
            voice_en=voice_en,
            voice_zh=voice_zh,
            speed=float(getattr(config, "economy_kokoro_speed", 0.92) or 0.92),
            device_preference=task_device(config, "tts"),
        ),
        edge=_build_edge(config),
        voice_en=voice_en,
        voice_zh=voice_zh,
        local_zh=MeloSherpaTts(speed=float(getattr(config, "economy_kokoro_speed", 0.92) or 0.92)),
    )


def _build_edge(config: AppConfigModel) -> EdgePcmTts:
    voice_zh, voice_en = _tts_voices(config, "edge")
    speed = float(getattr(config, "economy_kokoro_speed", 0.92) or 0.92)
    return EdgePcmTts(voice_zh=voice_zh, voice_en=voice_en, speed=speed)


def build_tts(config: AppConfigModel) -> TtsBackend:
    """Economy TTS for ``economy_tts_backend``; cloud engines fall back to Edge TTS."""
    engine_id = getattr(config, "economy_tts_backend", "kokoro") or "kokoro"
    speed = float(getattr(config, "economy_kokoro_speed", 0.92) or 0.92)
    if offline.enabled():
        if engine_id == "melo":
            return MeloSherpaTts(speed=speed)
        if engine_id == "kokoro":
            zh, en = _tts_voices(config, "kokoro")
            return KokoroOnnxTts(
                voice_zh=zh,
                voice_en=en,
                speed=speed,
                device_preference=task_device(config, "tts"),
                auto_download=False,
            )
        raise offline.OfflineError("离线模式不允许在线语音合成")
    if engine_id == "edge":
        return _build_edge(config)
    if engine_id == "auto":
        return _build_kokoro(config, "auto")
    if engine_id == "melo":
        return FallbackTts(MeloSherpaTts(speed=speed), _build_edge(config), name="MeloTTS")
    if engine_id == "doubao":
        api_key, app_id, token = _volc_asr_credentials(config)
        voice_zh, voice_en = _tts_voices(config, "doubao")
        primary: TtsBackend = DoubaoTts(
            api_key=api_key,
            app_id=app_id,
            access_token=token,
            voice_zh=voice_zh,
            voice_en=voice_en,
            speed=speed,
        )
        return FallbackTts(primary, _build_edge(config), name="豆包语音合成")
    if engine_id == "cosyvoice":
        voice_zh, voice_en = _tts_voices(config, "cosyvoice")
        primary = CosyVoiceTts(
            api_key=resolve_dashscope_api_key(config),
            model=getattr(config, "economy_cosyvoice_model", "") or "cosyvoice-v2",
            voice_zh=voice_zh,
            voice_en=voice_en,
            speed=speed,
        )
        return FallbackTts(primary, _build_edge(config), name="CosyVoice")
    if engine_id == "openai":
        voice_zh, voice_en = _tts_voices(config, "openai")
        primary = OpenAICompatTts(
            url=getattr(config, "economy_openai_tts_url", "") or "",
            model=getattr(config, "economy_openai_tts_model", "") or "",
            api_key=getattr(config, "economy_openai_tts_api_key", "") or "",
            voice_zh=voice_zh,
            voice_en=voice_en,
            speed=speed,
        )
        return FallbackTts(primary, _build_edge(config), name="OpenAI 兼容语音合成")
    return _build_kokoro(config, "kokoro")


def build_economy_backends(
    config: AppConfigModel,
) -> tuple[ChannelAsr, MtBackend, TtsBackend]:
    """Factory helpers used by EconomyPipelineEngine and tests."""
    raw_pref = (getattr(config, "economy_asr_backend", None) or "").strip()
    if raw_pref == "live_captions" and resolve_economy_asr_backend(config) == "local":
        logger.warning(_WARN_LC_FALLBACK)
    asrs = build_channel_asr(config)
    mt = build_economy_mt(config)
    # A subtitle-only channel must not construct an online player or need voice files.
    tts = (
        UnconfiguredTts()
        if offline.enabled() and config.economy_tts_backend not in ("kokoro", "melo")
        else build_tts(config)
    )

    return asrs, mt, tts


def build_economy_mt(config: AppConfigModel, *, typed_chat: bool = False) -> MtBackend:
    """Translation backend chosen in the economy settings (also used for quick phrases)."""
    mt_device = task_device(config, "mt")
    nllb_model = (
        getattr(config, "economy_nllb_model", None)
        or "JustFrederik/nllb-200-distilled-600M-ct2-int8"
    )
    mt_pref = getattr(config, "economy_mt_backend", "nllb") or "nllb"
    if offline.enabled():
        if mt_pref == "hymt":
            model = hymt_model(config.economy_hymt_model)
            if model.id != config.economy_hymt_model:
                raise offline.OfflineError("未知的离线 Hy-MT 模型")
            return HyMtLocal(
                typed_chat=typed_chat and config.typed_preferences.style == "natural",
                repo_id=model.repo_id,
                filename=model.filename,
                device_preference=mt_device,
                auto_download=False,
            )
        if mt_pref != "nllb":
            raise offline.OfflineError("离线模式只允许 NLLB 或 Hy-MT 本地翻译")
        from src.engines.pipeline.nllb_mt import NllbCt2Mt

        return NllbCt2Mt(model_id=nllb_model, device_preference=mt_device, auto_download=False)
    if mt_pref == "argos":
        mt: MtBackend = ArgosMt()
    elif mt_pref == "mymemory":
        mt = MyMemoryMt()
    elif mt_pref == "nllb":
        mt = AutoMt(
            prefer="nllb",
            nllb_model=nllb_model,
            device_preference=mt_device,
        )
    elif mt_pref == "llm":
        llm = ChatCompletionMt(
            typed_chat=typed_chat,
            standard=typed_chat and config.typed_preferences.style == "standard",
            base_url=getattr(config, "economy_llm_base_url", "") or "",
            model=getattr(config, "economy_llm_model", "") or "",
            api_key=getattr(config, "economy_llm_api_key", "") or "",
            glossary=dict(getattr(config, "glossary", None) or {}),
            context_turns=int(getattr(config, "economy_llm_context_turns", 3) or 0),
        )
        if not llm.configured:
            logger.warning("LLM 翻译未配置接口地址或模型，改用 NLLB 本地翻译")
        mt = FallbackMt(
            llm,
            AutoMt(prefer="nllb", nllb_model=nllb_model, device_preference=mt_device),
            name="LLM 翻译",
        )
    elif mt_pref == "hymt":
        # Local first: a failed Hy-MT load falls back to NLLB, not straight to the cloud.
        model = hymt_model(getattr(config, "economy_hymt_model", None))
        mt = FallbackMt(
            HyMtLocal(
                typed_chat=typed_chat and config.typed_preferences.style == "natural",
                repo_id=model.repo_id,
                filename=model.filename,
                download_mb=model.size_mb,
                device_preference=mt_device,
            ),
            AutoMt(prefer="nllb", nllb_model=nllb_model, device_preference=mt_device),
            name=model.label,
        )
    else:
        # auto → NLLB first, then Argos / MyMemory
        mt = AutoMt(
            prefer="auto",
            nllb_model=nllb_model,
            device_preference=mt_device,
        )
    cache_size = int(getattr(config, "economy_mt_cache_size", 512) or 0)
    if cache_size > 0:
        mt = CachedMt(mt, max_entries=cache_size)
    return mt


_PENDING_TEXT_MAX_CHARS = 600
_HEAD_TRIM_MIN_CHARS = 4


def _ends_mid_sentence(text: str) -> bool:
    """Whether ``text`` stops on a word that cannot end a sentence ("ability to.")."""
    stripped = text.rstrip().rstrip("。！？.!?，,、…").rstrip()
    if not stripped:
        return False
    if not stripped[-1].isascii():
        return stripped.endswith(_DANGLING_ZH)
    last = stripped.split()[-1].strip("\"'()").casefold()
    return last in _DANGLING_EN


def _continue_text(previous: str, current: str) -> tuple[str, str]:
    """Drop the false period of a chunk cut mid-sentence before the next chunk joins it."""
    if not previous or not current or not _ends_mid_sentence(previous):
        return previous, current
    previous = previous.rstrip().rstrip("。！？.!?")
    first = current.split(maxsplit=1)[0]
    is_pronoun_i = first == "I" or first.startswith(("I'", "I’"))
    if previous[-1:].isascii() and first[:1].isupper() and not is_pronoun_i:
        current = current[0].lower() + current[1:]
    return previous, current


_TTS_CLAUSE_MIN_CHARS = 8
_TTS_SPLIT_MIN_CHARS = 18


def _tts_clauses(text: str) -> list[str]:
    """Split a long sentence at commas so the first clause can play while the rest renders."""
    if len(text) < _TTS_SPLIT_MIN_CHARS:
        return [text]
    clauses: list[str] = []
    current = ""
    for ch in text:
        current += ch
        if ch in "，,；;：:" and len(current.strip()) >= _TTS_CLAUSE_MIN_CHARS:
            clauses.append(current.strip())
            current = ""
    if current.strip():
        if clauses and len(current.strip()) < _TTS_CLAUSE_MIN_CHARS:
            clauses[-1] += current.strip()
        else:
            clauses.append(current.strip())
    return clauses


def _dedup_key(text: str) -> str:
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def _trim_repeated_head(previous: str, current: str) -> str:
    """Remove a leading part of ``current`` that repeats the end of ``previous``."""
    prev_key = _dedup_key(previous)
    # Map each alnum char of ``current`` to its index so the cut keeps punctuation intact.
    positions = [i for i, ch in enumerate(current) if ch.isalnum()]
    cur_key = "".join(current[i].casefold() for i in positions)
    if not cur_key:
        return current
    # CJK characters carry more information each than Latin letters.
    min_chars = _HEAD_TRIM_MIN_CHARS - 1 if not cur_key[0].isascii() else _HEAD_TRIM_MIN_CHARS
    best = 0
    for count in range(min(len(prev_key), len(cur_key) - 1), min_chars - 1, -1):
        if prev_key.endswith(cur_key[:count]):
            best = count
            break
    if not best:
        return current
    cut = positions[best - 1] + 1
    # Let the hypothesis merger handle partial words ("push" → "pushing").
    if cut < len(current) and current[cut - 1 : cut + 1].isascii() and current[cut].isalnum():
        return current
    rest = current[cut:].lstrip(" ,，、.。!！?？;；:：")
    return rest or current


class EconomyPipelineEngine:
    """Isolated economy path; capture/VAD/UI stay in the pipeline."""

    def __init__(
        self,
        *,
        config: AppConfigModel,
        callbacks: EngineCallbacks,
        asr: AsrBackend | ChannelAsr | None = None,
        mt: MtBackend | None = None,
        tts: TtsBackend | None = None,
    ) -> None:
        self._config = config
        self._callbacks = callbacks
        self._sentence_id = 0
        raw_pref = (getattr(config, "economy_asr_backend", None) or "").strip()
        self._lc_fallback = False
        if asr is None and mt is None and tts is None:
            resolved = resolve_economy_asr_backend(config)
            self._lc_fallback = raw_pref == "live_captions" and resolved == "local"
            asr, mt, tts = build_economy_backends(config)
        if isinstance(asr, dict):
            self._asrs: ChannelAsr = dict(asr)
        else:
            shared = asr or UnconfiguredAsr()
            self._asrs = {Direction.OUTBOUND: shared, Direction.INBOUND: shared}
        self._started_asrs: list[AsrBackend] = []
        self.inference = InferenceMetrics()
        self._mt: MtBackend = mt or UnconfiguredMt()
        # Offline MT bypasses the online fallback chain and its normal cache.
        # Honour the same user limit, including zero, for preview → final reuse.
        if offline.enabled() and config.economy_mt_cache_size > 0:
            from src.engines.pipeline.nllb_mt import NllbCt2Mt

            if isinstance(self._mt, (NllbCt2Mt, HyMtLocal)):
                self._mt = CachedMt(self._mt, max_entries=config.economy_mt_cache_size)
        self._glossary = Glossary(config.glossary)
        self._game_glossaries: dict[tuple[str, str], Glossary] = {}
        if config.game_vocabulary:
            for direction in (Direction.OUTBOUND, Direction.INBOUND):
                pair = self._langs_for(direction)
                self._game_glossaries[pair] = Glossary(channel_corpus(config, *pair)[1])
        self._tts: TtsBackend = tts or UnconfiguredTts()
        self._active: set[Direction] = set()
        self._play_voice: dict[Direction, bool] = {}
        silence = int(getattr(config, "economy_utterance_silence_ms", 300) or 300)
        min_ms = int(getattr(config, "economy_utterance_min_ms", 400) or 400)
        max_ms = int(getattr(config, "economy_utterance_max_ms", 8000) or 8000)
        # 连续音频软切分: ≥soft_split_ms 且近 soft_split_quiet_ms 窗口安静时切分.
        soft_split_ms = int(getattr(config, "economy_utterance_soft_split_ms", 6000) or 6000)
        soft_split_quiet_ms = int(
            getattr(config, "economy_utterance_soft_split_quiet_ms", 280) or 280
        )
        tail_rms_threshold = float(getattr(config, "economy_utterance_tail_rms", 0.003) or 0.003)
        self._sentence_min_chars = int(getattr(config, "economy_sentence_min_chars", 4) or 4)
        self._sentence_pause_ms = int(getattr(config, "economy_sentence_pause_ms", 900) or 900)
        self._sentence_max_wait_ms = int(
            getattr(config, "economy_sentence_max_wait_ms", 2800) or 2800
        )
        self._buffers: dict[Direction, UtteranceBuffer] = {
            Direction.OUTBOUND: UtteranceBuffer(
                # A VAD close after a soft split can strand a sub-minimum tail.
                # Hold-to-talk has its own explicit boundary; do not cut it early.
                allow_short_gap=config.vad_enabled and config.mic_mode == "continuous",
                end_silence_ms=silence,
                min_ms=min_ms,
                max_ms=max_ms,
                soft_split_ms=soft_split_ms,
                soft_split_quiet_ms=soft_split_quiet_ms,
                tail_rms_threshold=tail_rms_threshold,
            ),
            Direction.INBOUND: UtteranceBuffer(
                allow_short_gap=config.vad_game_enabled,
                end_silence_ms=silence,
                min_ms=min_ms,
                max_ms=max_ms,
                soft_split_ms=soft_split_ms,
                soft_split_quiet_ms=soft_split_quiet_ms,
                tail_rms_threshold=tail_rms_threshold,
            ),
        }
        asr_pref = resolve_economy_asr_backend(config)
        split = asr_pref in LOCAL_ASR_BACKENDS - {"live_captions"} and len(self._unique_asrs()) > 1
        groups = [(d,) for d in Direction] if split else [tuple(Direction)]
        self._lanes = [_AsrLane(group) for group in groups]
        self._lane = {d: lane for lane in self._lanes for d in lane.directions}
        # Cache, fallback selection, sentence IDs and the speech queue have a single owner at a time.
        self._mt_lock = threading.Lock()
        # A single FIFO owns local final translations, not the ASR or capture threads.
        # Only text and timing metadata cross this boundary; never retain the PCM.
        self._async_mt = config.economy_asr_backend == "local" and config.economy_mt_backend in (
            "nllb",
            "hymt",
        )
        self._mt_worker: threading.Thread | None = None
        self._mt_jobs: queue.Queue[_FinalTranslation] = queue.Queue(maxsize=4)
        self._mt_counts = dict.fromkeys(Direction, 0)
        self._mt_counts_lock = threading.Lock()
        self._local_sessions = dict.fromkeys(Direction, 0)
        # A reset can happen before stop_direction or between replay windows. Never
        # assign leftover buffered PCM to the new session at poll/flush time.
        self._capture_session: dict[Direction, int] = {}
        self._capture_lock = {d: threading.Lock() for d in Direction}
        self._lifecycle_lock = threading.RLock()
        self._tts_queue: queue.Queue[_TtsJob | None] = queue.Queue(maxsize=16)
        self._tts_generation: dict[Direction, int] = {
            Direction.OUTBOUND: 0,
            Direction.INBOUND: 0,
        }
        self._deferred_asr_jobs: dict[Direction, deque[_Job]] = {}
        self._pending_text: dict[Direction, _PendingText] = {}
        # Last time speech PCM reached the engine; a sentence ends at a real pause.
        self._last_pcm_at: dict[Direction, float] = {}
        self._asr_audio_tail: dict[Direction, bytes] = {
            Direction.OUTBOUND: b"",
            Direction.INBOUND: b"",
        }
        mt_pref = (getattr(config, "economy_mt_backend", "auto") or "auto").strip()
        # Cloud ASR bills per request and Live Captions already streams, so they skip preview.
        self._preview_enabled = bool(getattr(config, "economy_live_preview", True)) and (
            asr_pref in LOCAL_ASR_BACKENDS and asr_pref != "live_captions"
        )
        # A 7B model needs seconds per sentence; previews would hold up the final pass.
        self._preview_mt = mt_pref in _LOCAL_MT_BACKENDS and not (
            mt_pref == "hymt" and not hymt_model(config.economy_hymt_model).preview
        )
        # Replay can vary the first-translation budget without changing the app
        # or extending the lifetime of follow-up drafts in the same utterance.
        self._untranslated_retry_s = _FIRST_DRAFT_RETRY_S
        # Bumped on every commit; a preview started before it must not overwrite the result.
        self._preview_lock = threading.Lock()
        self._preview_gen: dict[Direction, int] = dict.fromkeys(Direction, 0)
        self._chunk_seq: dict[Direction, int] = dict.fromkeys(Direction, 0)
        self._preview_state: dict[Direction, _PreviewState] = {}
        # Enqueue retires _PreviewState before final ASR runs. Retain only the
        # identity of the displayed prefix, never another copy of its audio.
        self._shown_preview: dict[Direction, tuple[int, CaptionTrace]] = {}
        self._tts_worker: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._tts_stop_event = threading.Event()
        self._last_err_at = 0.0
        self._last_warn_at: dict[str, float] = {}
        self._last_diag_at = 0.0
        self._backends_started = False
        self._tts_started = False

    @property
    def engine_id(self) -> EngineMode:
        return "economy"

    @property
    def active_directions(self) -> frozenset[Direction]:
        return frozenset(self._active)

    @property
    def loading_models(self) -> tuple[str, ...]:
        """Names of local backends still downloading or loading in the background."""
        loading: list[str] = []
        if any(getattr(asr, "warming_up", False) for asr in self._unique_asrs()):
            loading.append("本地 ASR")
        if getattr(self._mt, "warming_up", False):
            loading.append(
                "Hy-MT 翻译" if self._config.economy_mt_backend == "hymt" else "NLLB 翻译"
            )
        if self._tts_started and getattr(self._tts, "warming_up", False):
            loading.append(self._tts_title())
        return tuple(loading)

    def _tts_title(self) -> str:
        return tts_engine(getattr(self._config, "economy_tts_backend", "kokoro")).title

    def _langs_for(self, direction: Direction) -> tuple[str, str]:
        src = self._config.source_language
        tgt = self._config.target_language
        if direction == Direction.OUTBOUND:
            return src, tgt
        return tgt, src

    def _ensure_worker(self, direction: Direction) -> None:
        if self._async_mt and self._mt_worker is None:
            self._mt_worker = threading.Thread(
                target=self._mt_loop, name="economy-final-mt", daemon=True
            )
            self._mt_worker.start()
        lane = self._lane[direction]
        if lane.worker is not None and lane.worker.is_alive():
            return
        name = direction.value if len(self._lanes) > 1 else "shared"
        lane.worker = threading.Thread(
            target=self._worker_loop, args=(lane,), name=f"economy-pipeline-{name}", daemon=True
        )
        lane.worker.start()
        if self._preview_enabled and (lane.preview is None or not lane.preview.is_alive()):
            lane.preview = threading.Thread(
                target=self._preview_loop, args=(lane,), name=f"economy-preview-{name}", daemon=True
            )
            lane.preview.start()

    def _ensure_tts_worker(self) -> None:
        if self._tts_worker is not None and self._tts_worker.is_alive():
            return
        self._tts_worker = threading.Thread(
            target=self._tts_worker_loop,
            name="economy-tts-worker",
            daemon=True,
        )
        self._tts_worker.start()

    def _asr_for(self, direction: Direction) -> AsrBackend:
        return self._asrs[direction]

    def _unique_asrs(self) -> list[AsrBackend]:
        unique: list[AsrBackend] = []
        for asr in self._asrs.values():
            if all(asr is not seen for seen in unique):
                unique.append(asr)
        return unique

    @staticmethod
    def _start_backend(backend: AsrBackend | MtBackend | TtsBackend) -> None:
        # Failed starts are not registered for close(), but may already own resources.
        try:
            backend.start()
        except Exception:
            with suppress(Exception):
                backend.stop()
            raise

    def _ensure_asr_started(self, asr: AsrBackend) -> None:
        if any(asr is started for started in self._started_asrs):
            return
        self._start_backend(asr)
        self._started_asrs.append(asr)

    def _ensure_backends(self) -> None:
        if self._backends_started:
            return
        self._start_backend(self._mt)
        self._backends_started = True

    def preload_local(self, directions: tuple[Direction, ...]) -> None:
        """Start exactly the same lazy backends used by start_direction, without capture."""
        with self._lifecycle_lock:
            if self._stop_event.is_set():
                raise ValueError("引擎已关闭，无法预加载模型")
            if (
                self._active
                or not directions
                or self._config.economy_asr_backend != "local"
                or self._config.economy_mt_backend not in ("nllb", "hymt")
            ):
                raise ValueError("只能预加载空闲的本地识别和翻译模型")
            for direction in directions:
                self._ensure_asr_started(self._asr_for(direction))
            self._ensure_backends()

    @property
    def preloaded(self) -> bool:
        return bool(
            self._started_asrs
            and all(a.configured for a in self._started_asrs)
            and self._backends_started
            and getattr(self._mt, "primary_ready", self._mt.configured)
        )

    def _ensure_tts_started(self) -> None:
        # Loading a voice model costs RAM and time, so wait for a channel that speaks.
        if self._tts_started:
            return
        self._start_backend(self._tts)
        self._tts_started = True

    def start_direction(self, direction: Direction, *, play_voice: bool = False) -> bool:
        with self._lifecycle_lock:
            if self._stop_event.is_set():
                return False
            return self._start_direction(direction, play_voice=play_voice)

    def _start_direction(self, direction: Direction, *, play_voice: bool) -> bool:
        if offline.enabled():
            from src.engines.pipeline.offline_resources import check_channel

            check_channel(self._config, direction, play_voice)
        asr_pref = resolve_economy_asr_backend(self._config)
        if asr_pref == "local" and (problem := asr_language_problem(self._config, direction)):
            self._callbacks.on_error(problem)
            self._callbacks.on_engine_status(direction, "economy", "error")
            return False
        asr = self._asr_for(direction)
        # 本地 ASR / Live Captions 允许在加载中启动 (warming_up); 云端 ASR 必须已 configured
        if asr_pref in LOCAL_ASR_BACKENDS:
            if not asr.configured and not getattr(asr, "warming_up", False):
                self._ensure_asr_started(asr)
            if not asr.configured and not getattr(asr, "warming_up", False):
                if isinstance(asr, LiveCaptionsAsr):
                    msg = _ERR_NO_LIVECAPTIONS
                elif isinstance(asr, FasterWhisperAsr):
                    msg = _ERR_NO_WHISPER
                elif isinstance(asr, QwenLocalAsr):
                    msg = _ERR_NO_QWEN_ASR
                else:
                    msg = _ERR_NO_SHERPA
                self._callbacks.on_status(msg)
                self._callbacks.on_error(msg)
                self._callbacks.on_engine_status(direction, "economy", "error")
                logger.warning(msg)
                return False
        else:
            if not asr.configured:
                key = resolve_dashscope_api_key(self._config)
                if asr_pref == "doubao_flash":
                    msg = _ERR_NO_VOLC_ASR
                elif asr_pref == "qwen_flash":
                    msg = _ERR_NO_ASR
                else:
                    msg = _ERR_NO_SDK if key else _ERR_NO_ASR
                self._callbacks.on_status(msg)
                self._callbacks.on_error(msg)
                self._callbacks.on_engine_status(direction, "economy", "error")
                logger.warning(msg)
                return False

        self._play_voice[direction] = play_voice
        self._ensure_asr_started(asr)
        self._ensure_backends()
        if play_voice:
            self._ensure_tts_started()
        with self._capture_lock[direction]:
            if direction not in self._active and direction in self._capture_session:
                # The pipeline normally already invalidated the session on stop.
                if self._capture_session[direction] == self._session(direction):
                    self._reset_session(direction)
                self.cancel_pending_audio(direction)
            self._capture_session[direction] = self._session(direction)
            self._ensure_worker(direction)
            self._active.add(direction)
        self._callbacks.on_engine_status(direction, "economy", "ready")
        if self._lc_fallback:
            logger.warning(_WARN_LC_FALLBACK)
            self._callbacks.on_status(_WARN_LC_FALLBACK)
            self._lc_fallback = False  # toast once per engine lifetime
        self._callbacks.on_status(economy_stack_label(self._config))
        speed = float(getattr(self._config, "economy_kokoro_speed", 0.92) or 0.92)
        tts_title = self._tts_title()
        if play_voice:
            logger.info(f"TTS={tts_title} speed={speed:.2f}, sentence TTS")
        if (
            asr_pref in LOCAL_ASR_BACKENDS
            and not asr.configured
            and getattr(asr, "warming_up", False)
        ):
            warn = "ASR 加载中，识别将在就绪后输出"
            logger.warning(warn)
            self._callbacks.on_status(warn)
        if not getattr(self._mt, "configured", False):
            if getattr(self._mt, "warming_up", False):
                warn = "NLLB 本地翻译模型加载中，识别仍可用；译文将在模型就绪后输出"
                logger.warning(warn)
                self._callbacks.on_status(warn)
            else:
                logger.warning("经济模式 MT 尚未就绪，将在可用时回退或等待加载")
        if (
            not getattr(self._tts, "configured", False)
            and play_voice
            and getattr(self._tts, "warming_up", False)
        ):
            logger.info(f"{tts_title} 加载中，语音将在就绪后播放")
            self._callbacks.on_status(f"正在准备 {tts_title}…")
        model = (
            channel_asr_model(self._config, direction)
            if asr_pref in LOCAL_ASR_BACKENDS and asr_pref != "live_captions"
            else asr_pref
        )
        logger.info(f"Economy channel started: {direction.value} asr={asr_pref} model={model}")
        return True

    def stop_direction(self, direction: Direction) -> None:
        # Keep already-recognized text for the worker to translate after the
        # channel stops. Dropping it here loses the last sentence whenever the
        # user stops during the short sentence-stability window.
        with self._capture_lock[direction]:
            chunk = self._buffers[direction].flush()
            session = self._capture_session.get(direction, 0)
            if chunk and not self._stale_text(direction, session):
                self._log_flush(direction, chunk)
                self._enqueue(direction, chunk, session=session)
            with self._preview_lock:
                self._preview_gen[direction] += 1
                self._preview_state.pop(direction, None)
                self._active.discard(direction)
            self._asr_audio_tail[direction] = b""
            self._play_voice.pop(direction, None)
        # Loaded models stay resident until close().

    def send_pcm(self, direction: Direction, pcm: bytes) -> None:
        with self._capture_lock[direction]:
            if direction not in self._active or not pcm or self._stop_event.is_set():
                return
            session = self._session(direction)
            buf = self._buffers[direction]
            if self._capture_session.get(direction, session) != session:
                buf.clear()
                self._asr_audio_tail[direction] = b""
                with self._preview_lock:
                    self._preview_gen[direction] += 1
                    self._preview_state.pop(direction, None)
            self._capture_session[direction] = session
            self._last_pcm_at[direction] = time.monotonic()
            buf.push(pcm)
            self._poll_buffer(direction, buf)

    def finish_utterance(self, direction: Direction) -> None:
        """A key release is an explicit boundary, even for a short callout."""
        with self._capture_lock[direction]:
            if direction in self._active:
                self._poll_buffer(direction, self._buffers[direction], end_turn=True)

    def abort_microphone(self) -> None:
        direction = Direction.OUTBOUND
        with self._capture_lock[direction], self._preview_lock:
            self._preview_gen[direction] += 1
            self._preview_state.pop(direction, None)
            self._buffers[direction].clear()
            self._asr_audio_tail[direction] = b""
            self._reset_session(direction)
            self.cancel_pending_audio(direction)

    def _poll_buffer(
        self, direction: Direction, buf: UtteranceBuffer, *, end_turn: bool = False
    ) -> None:
        # Capture lock covers both removal and FIFO insertion so concurrent polling
        # and push-to-talk release cannot reverse two consecutive chunks.
        session = self._capture_session.get(direction, self._session(direction))
        result = buf.take_segment(force=end_turn)
        if result and not self._stale_text(direction, session):
            chunk, last_pcm, mid_speech, caption = result
            if caption is not None and last_pcm is not None:
                caption.last_pcm = last_pcm
            if not end_turn:
                self._log_flush(direction, chunk)
            self._enqueue(
                direction,
                chunk,
                mid_speech=mid_speech,
                last_pcm=last_pcm,
                session=session,
                caption=caption,
                end_turn=end_turn,
            )

    def notify_pcm_pending(self, direction: Direction) -> None:
        """Prevent TTS feedback buffering from looking like an end-of-speech gap."""
        if direction not in self._active:
            return
        self._last_pcm_at[direction] = time.monotonic()
        self._buffers[direction].mark_capture_active()

    def _enqueue(
        self,
        direction: Direction,
        pcm: bytes,
        *,
        mid_speech: bool = False,
        last_pcm: float | None = None,
        session: int = 0,
        end_turn: bool = False,
        caption: CaptionTrace | None = None,
    ) -> None:
        source_lang, target_lang = self._langs_for(direction)
        job = _Job(
            direction=direction,
            pcm=pcm,
            source_lang=source_lang,
            target_lang=target_lang,
            play_voice=bool(self._play_voice.get(direction, False)),
            mid_speech=mid_speech,
            end_turn=end_turn,
            caption=caption,
            last_pcm=last_pcm,
            session=session,
        )
        with self._preview_lock:
            state = self._preview_state.pop(direction, None)
            if state is not None and state.retry is not None:
                self.inference.preview_event(direction, PreviewEvent.RETRY_REPLACED)
            if (
                state is not None
                and state.generation == self._preview_gen[direction]
                and state.chunk_seq == self._chunk_seq[direction]
            ):
                job.preview = state.decode
            self._chunk_seq[direction] += 1
        jobs = self._lane[direction].jobs
        job.queued_at = time.monotonic()
        if caption is not None and caption.asr_queued is None:
            caption.asr_queued = job.queued_at
        try:
            jobs.put_nowait(job)
        except queue.Full:
            with suppress(queue.Empty):
                jobs.get_nowait()
                jobs.task_done()
            with suppress(queue.Full):
                jobs.put_nowait(job)
            self._rate_limited_warning("经济模式队列已满，丢弃一句")

    def _log_flush(self, direction: Direction, pcm: bytes) -> None:
        pcm_ms = len(pcm) / 2.0 / 16000.0 * 1000.0
        self._rate_limited_diag(
            f"经济模式 utterance 已切分 {direction.value} bytes={len(pcm)} ms={pcm_ms:.0f}"
        )

    def _poll_active_buffers(self, directions: tuple[Direction, ...] = tuple(Direction)) -> None:
        """Flush utterances whose silence gap elapsed even if VAD stopped PCM."""
        for direction in directions:
            with self._capture_lock[direction]:
                if direction in self._active:
                    self._poll_buffer(direction, self._buffers[direction])

    def _defer_asr_job(self, job: _Job, *, retry: bool = False) -> None:
        """Worker-owned FIFO: preserve release boundaries, timing and overlap flags."""
        waiting = self._deferred_asr_jobs.setdefault(job.direction, deque())
        if waiting and waiting[0].session != job.session:
            waiting.clear()
        if retry:
            waiting.appendleft(job)
        else:
            waiting.append(job)
        limit = self._lane[job.direction].jobs.maxsize
        total = sum(len(item.pcm) for item in waiting)
        if len(waiting) > limit or total > _FINAL_ASR_MAX_BYTES:
            while len(waiting) > limit or total > _FINAL_ASR_MAX_BYTES:
                total -= len(waiting.popleft().pcm)
            if not waiting:
                del self._deferred_asr_jobs[job.direction]
            self._asr_audio_tail[job.direction] = b""
            self._rate_limited_warning(f"{job.direction.value} 识别积压，已跳过最早的音频段")

    def _retry_deferred_asr_jobs(
        self, directions: tuple[Direction, ...] = tuple(Direction)
    ) -> bool:
        """Run at most one chunk per direction before checking fresh work."""
        progressed = False
        for direction in directions:
            waiting = self._deferred_asr_jobs.get(direction)
            if not waiting:
                continue
            if self._stop_event.is_set():
                break
            if self._stale_text(direction, waiting[0].session):
                del self._deferred_asr_jobs[direction]
                continue
            asr = self._asr_for(direction)
            if getattr(asr, "warming_up", False):
                continue
            if not asr.configured:
                unavailable = self._asr_unavailable_message(asr)
                if unavailable:
                    self._rate_limited_error(unavailable)
                    del self._deferred_asr_jobs[direction]
                continue
            busy = self._lane[direction].busy
            busy.set()
            try:
                job = waiting.popleft()
                if not waiting:
                    del self._deferred_asr_jobs[direction]
                self._process_job(job, retry=True)
                progressed = True
            finally:
                busy.clear()
        return progressed

    def _has_queued_audio(self, direction: Direction) -> bool:
        if direction in self._deferred_asr_jobs:
            return True
        # Atomic snapshot of the bounded shared FIFO; never hold it during inference.
        jobs = self._lane[direction].jobs
        with jobs.mutex:
            return any(job is not None and job.direction == direction for job in jobs.queue)

    def _worker_loop(self, lane: _AsrLane) -> None:
        while not self._stop_event.is_set():
            retried = False
            # A housekeeping failure (e.g. transcript file locked) must not kill this lane.
            try:
                retried = self._retry_deferred_asr_jobs(lane.directions)
                self._poll_active_buffers(lane.directions)
                self._flush_stable_text(directions=lane.directions)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._rate_limited_error(f"经济模式处理失败: {exc}")
                    logger.exception("Economy housekeeping failed")
                    self._stop_event.wait(0.2)
            try:
                job = lane.jobs.get(timeout=0 if retried else 0.05)
            except queue.Empty:
                continue
            if job is None:
                lane.jobs.task_done()
                break
            lane.busy.set()
            try:
                if job.caption is not None and job.caption.asr_dequeued is None:
                    job.caption.asr_dequeued = time.monotonic()
                if job.queued_at is not None:
                    self.inference.record_queue(
                        job.direction, job.last_pcm, job.queued_at, time.monotonic()
                    )
                self._process_job(job)
            except Exception as exc:
                if self._stop_event.is_set():
                    continue
                self._rate_limited_error(f"经济模式处理失败: {exc}")
                logger.exception("Economy job failed")
            finally:
                lane.busy.clear()
                lane.jobs.task_done()

    def _enqueue_tts(
        self,
        direction: Direction,
        text: str,
        language: str,
        trace: AudioTrace | None = None,
        *,
        session: int | None = None,
    ) -> None:
        # A reset can race the loop submitting a long translation. Never stamp
        # a continuation with the new session merely because it arrived late.
        if session is None:
            session = trace.session if trace is not None else self._session(direction)
        if self._stale_text(direction, session):
            return
        self._ensure_tts_worker()
        job = _TtsJob(
            direction=direction,
            session=session,
            text=text,
            language=language,
            generation=self._tts_generation[direction],
            trace=trace,
        )
        try:
            self._tts_queue.put_nowait(job)
        except queue.Full:
            with suppress(queue.Empty):
                self._tts_queue.get_nowait()
                self._tts_queue.task_done()
            with suppress(queue.Full):
                self._tts_queue.put_nowait(job)
            self._rate_limited_warning("经济模式语音队列已满，丢弃一条过期播报")

    def cancel_pending_audio(self, direction: Direction) -> None:
        """Skip queued and in-flight synthesis for ``direction`` (barge-in)."""
        self._tts_generation[direction] += 1

    def _tts_job_stale(self, job: _TtsJob) -> bool:
        return job.generation != self._tts_generation[job.direction] or self._stale_text(
            job.direction, job.session
        )

    def _tts_worker_loop(self) -> None:
        while not self._tts_stop_event.is_set():
            try:
                job = self._tts_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                self._tts_queue.task_done()
                break
            try:
                while getattr(self._tts, "warming_up", False) and not self._tts_stop_event.wait(
                    0.1
                ):
                    pass
                if self._tts_stop_event.is_set() or self._tts_job_stale(job):
                    continue
                t_tts = time.perf_counter()
                pcm = self._tts.synthesize(job.text, language=job.language)
                if self._tts_stop_event.is_set() or self._tts_job_stale(job):
                    continue
                if pcm:
                    logger.info(
                        f"[TTS] 耗时={(time.perf_counter() - t_tts) * 1000:.0f}ms "
                        f"音频={len(pcm) / 32000:.1f}s"
                    )
                    if job.trace is not None and self._callbacks.on_traced_audio is not None:
                        self._callbacks.on_traced_audio(
                            job.direction, pcm, replace(job.trace, synthesized=time.monotonic())
                        )
                    elif self._callbacks.on_session_audio is not None:
                        self._callbacks.on_session_audio(job.direction, pcm, job.session)
                    else:
                        self._callbacks.on_audio(job.direction, pcm)
                elif getattr(self._tts, "warming_up", False):
                    self._callbacks.on_status(
                        "正在加载语音模型…" if offline.enabled() else "正在下载 Kokoro…"
                    )
                else:
                    why = getattr(self._tts, "last_failure", "") or "详见日志"
                    self._rate_limited_warning(f"经济模式 TTS 失败（无音频）：{why}")
            except Exception as exc:
                self._rate_limited_error(f"经济模式 TTS 失败: {exc}")
                logger.exception("Economy TTS job failed")
            finally:
                self._tts_queue.task_done()

    def _preview_loop(self, lane: _AsrLane) -> None:
        self._run_previews(lane, _PREVIEW_TICK_S)

    def _run_previews(self, lane: _AsrLane, tick: float) -> None:
        while not self._stop_event.wait(tick):
            directions = [d for d in lane.directions if d in self._active]
            if len(directions) == 2:
                # Serve the least recently decoded segment first. An idle tick
                # must not change priority; simultaneous first drafts favour game audio.
                with self._preview_lock:
                    directions.sort(key=self._preview_priority)
            for direction in directions:
                try:
                    self._preview_once(direction)
                except Exception:
                    logger.debug("Economy live preview failed", exc_info=True)

    def _preview_priority(self, direction: Direction) -> tuple[float, bool]:
        state = self._preview_state.get(direction)
        last = state.at if state and state.generation == self._preview_gen[direction] else 0.0
        return last, direction == Direction.OUTBOUND

    def _draft_blocked(self, direction: Direction) -> bool:
        # A split-callback consumer needs the current source until its MT returns.
        return self._callbacks.on_caption is None and bool(self.pending_translations(direction))

    def _preview_once(self, direction: Direction) -> None:
        """Show a provisional recognition + translation of the speech being captured.

        It never commits anything: the regular chunk/commit path still produces the
        final subtitle and TTS, and any newer chunk or commit discards this result.
        """
        # Committed work has priority; skip a round rather than compete for the CPU.
        lane = self._lane[direction]
        if (
            lane.has_priority_work()
            or direction in self._deferred_asr_jobs
            or self._draft_blocked(direction)
        ):
            return
        asr = self._asr_for(direction)
        if not getattr(asr, "configured", False) or not getattr(asr, "preview_supported", True):
            return
        with self._preview_lock:
            generation = self._preview_gen[direction]
            chunk_seq = self._chunk_seq[direction]
            state = self._preview_state.get(direction)
            if state is None or state.generation != generation or state.chunk_seq != chunk_seq:
                state = _PreviewState(generation=generation, chunk_seq=chunk_seq)
                self._preview_state[direction] = state
        now = time.monotonic()
        # Only the first skipped draft gets another chance. Never hold a queue
        # of superseded prefixes or decode identical audio just to retry MT.
        if state.retry is not None:
            session, caption = state.retry
            budget = _FIRST_DRAFT_RETRY_S
            if caption is not None and caption.translation is None:
                budget = self._untranslated_retry_s
            if self._stale_text(direction, session):
                state.retry = None
            elif now - state.at > budget:
                self.inference.preview_event(direction, PreviewEvent.RETRY_EXPIRED)
                state.retry = None
            elif not any(other.waiting_for_mt.is_set() for other in self._lanes):
                self._translate_preview(
                    direction, state, session, caption, time.perf_counter(), retry=True
                )
                return
        self._decode_preview(direction, state, asr, now)

    def _decode_preview(
        self, direction: Direction, state: _PreviewState, asr: AsrBackend, now: float
    ) -> None:
        lane = self._lane[direction]
        generation, chunk_seq = state.generation, state.chunk_seq
        # On an independent CPU Qwen lane use the VAD gap to start the likely
        # final pass. Never cut the buffer early or emit this as another draft.
        buf = self._buffers[direction]
        pause = (
            direction == Direction.INBOUND
            and len(lane.directions) == 1
            and self._config.economy_asr_backend == "local"
            and self._config.vad_game_enabled
            and getattr(asr, "predecode_on_pause", False) is True
            and not state.tried_pause
            and state.audio_len > 0
            and 0.100
            <= now - buf.last_push_at
            < self._config.economy_utterance_silence_ms / 1000
            <= 0.5
        )
        if not pause and (
            state.slow_prefix
            or (state.at and now - state.at < state.interval)
            or not self.inference.allow_preview(direction, repeat=bool(state.shown))
        ):
            return
        with self._capture_lock[direction]:
            if pause and now - buf.last_push_at < 0.100:
                return
            session = self._capture_session.get(direction, self._session(direction))
            audio, caption = buf.preview()
        # Each preview decodes the entire prefix. Require proportionally more new
        # audio on long turns, without delaying the first partial or final job.
        step = max(_PREVIEW_STEP_BYTES, min(state.audio_len // 2, 2 * 32000))
        if len(audio) < _PREVIEW_MIN_BYTES or len(audio) - state.audio_len < (1 if pause else step):
            return
        source_lang, _ = self._langs_for(direction)
        started = time.perf_counter()
        overlap = self._asr_audio_tail[direction]
        # Keep the first draft independent. Extra prefix re-decodes can wait while
        # the other lane is finalizing; they never become queued work.
        if state.audio_len and any(other.has_priority_work() for other in self._lanes):
            return
        if not lane.decode.acquire(blocking=False):
            return
        try:
            if (
                lane.has_priority_work()
                or self._stale_text(direction, session)
                or generation != self._preview_gen[direction]
                or chunk_seq != self._chunk_seq[direction]
            ):
                return
            decode = None
            if (
                caption is not None
                and self._config.economy_asr_backend == "local"
                and getattr(asr, "reusable_preview", False) is True
            ):
                with self._preview_lock:
                    if (
                        self._preview_state.get(direction) is not state
                        or generation != self._preview_gen[direction]
                    ):
                        return
                    decode = _PreviewDecode(caption, len(audio), overlap, session, source_lang)
                    state.decode = decode
            stage = Stage.REPEAT_PREVIEW if state.audio_len else Stage.FIRST_PREVIEW
            if pause:
                if decode is None:
                    return
                state.tried_pause = True
                stage = Stage.PAUSE_ASR
            asr_started = time.monotonic()
            with self.inference.measure(direction, stage):
                text = asr.recognize(overlap + audio, language=source_lang)
            asr_finished = time.monotonic()
            took = time.perf_counter() - started
            text = (text or "").strip()
            if caption is not None and text:
                if caption.asr_started is None:
                    caption.asr_started = asr_started
                if caption.asr_finished is None:
                    caption.asr_finished = asr_finished
            if decode is not None and text:
                decode.text = text
                if pause:
                    decode.pause_ms = took * 1000
        finally:
            lane.decode.release()
        if pause:
            return
        # Don't spend several seconds re-decoding a growing prefix while the
        # rolling final RTF still lacks samples. A pause pass remains eligible.
        state.slow_prefix = (
            getattr(asr, "predecode_on_pause", False) is True and took * 32000 >= len(audio) / 2
        )
        state.audio_len = len(audio)
        state.interval = min(_PREVIEW_MAX_INTERVAL_S, max(_PREVIEW_MIN_INTERVAL_S, 2.0 * took))
        self._present_preview(direction, state, session, caption, text, overlap, started)

    def _present_preview(
        self,
        direction: Direction,
        state: _PreviewState,
        session: int,
        caption: CaptionTrace | None,
        text: str,
        overlap: bytes,
        started: float,
    ) -> None:
        generation, chunk_seq = state.generation, state.chunk_seq
        # A new decode retires the old retry even on silence or prefix retraction.
        if state.retry is not None:
            self.inference.preview_event(direction, PreviewEvent.RETRY_REPLACED)
            state.retry = None
        state.at = time.monotonic()
        if not text or self._stale_text(direction, session):
            return
        pending = self._pending_text.get(direction)
        if pending and self._stale_text(direction, pending.session):
            pending = None
        combined = self._join_chunk(direction, pending, text, overlap=bool(overlap))
        # A decoder can briefly retract trailing words while resolving the next one.
        # Only suppress exact prefix regressions, never replacements or final corrections.
        if state.shown != combined and state.shown.startswith(combined):
            return
        if pending is not None:
            caption = pending.caption
        first = not state.shown
        if state.shown != combined:
            if not self._emit_preview(
                direction, generation, chunk_seq, session, combined, caption=caption
            ):
                return
            if first:
                self.inference.preview_event(direction, PreviewEvent.FIRST_SOURCE)
            state.shown = combined
            state.translated_for = ""
        if not self._preview_mt or combined == state.translated_for:
            return
        if first and self._async_mt:
            state.retry = (session, caption)
        self._translate_preview(direction, state, session, caption, started)

    def _translate_preview(
        self,
        direction: Direction,
        state: _PreviewState,
        session: int,
        caption: CaptionTrace | None,
        started: float,
        *,
        retry: bool = False,
    ) -> _PreviewOutcome | None:
        generation, chunk_seq = state.generation, state.chunk_seq
        combined = state.shown
        lane = self._lane[direction]
        source_lang, target_lang = self._langs_for(direction)
        # Drafts expire as audio grows. Never queue one behind a final or another
        # draft; keep the source preview and let the normal final path translate it.
        with self.inference.measure(direction, Stage.PREVIEW_MT_WAIT):
            acquired = self._mt_lock.acquire(blocking=False)
        if not acquired:
            self.inference.preview_event(direction, PreviewEvent.LOCK_BUSY)
            return _PreviewOutcome.LOCK_BUSY
        try:
            if lane.has_priority_work() or any(
                other.waiting_for_mt.is_set() for other in self._lanes
            ):
                self.inference.preview_event(direction, PreviewEvent.FINAL_PRIORITY)
                return _PreviewOutcome.FINAL_PRIORITY
            if (
                self._stale_text(direction, session)
                or generation != self._preview_gen[direction]
                or chunk_seq != self._chunk_seq[direction]
            ):
                return _PreviewOutcome.STALE_INPUT
            if getattr(self._mt, "warming_up", False):
                return _PreviewOutcome.WARMING_UP
            state.retry = None
            mt_started = time.monotonic()
            with self.inference.measure(direction, Stage.PREVIEW_MT):
                translated = self._translate_sentence(
                    combined, source_lang=source_lang, target_lang=target_lang
                )
        finally:
            self._mt_lock.release()
        # Budget the full preview pass, including MT, not just recognition.
        cost = time.perf_counter() - started
        state.interval = min(_PREVIEW_MAX_INTERVAL_S, max(_PREVIEW_MIN_INTERVAL_S, 2.0 * cost))
        state.at = time.monotonic()
        if (
            translated
            and not self._stale_text(direction, session)
            and self._emit_preview(
                direction,
                generation,
                chunk_seq,
                session,
                combined,
                translated=translated,
                caption=caption,
                mt_started=mt_started,
            )
        ):
            state.translated_for = combined
            if retry:
                self.inference.preview_event(direction, PreviewEvent.RETRY_SHOWN)
            return _PreviewOutcome.PUBLISHED
        if translated:
            self.inference.preview_event(direction, PreviewEvent.STALE_RESULT)
            return _PreviewOutcome.STALE_RESULT
        return _PreviewOutcome.EMPTY

    def _publish_caption(
        self,
        direction: Direction,
        session: int,
        generation: int,
        source: str,
        translated: str | None = None,
        *,
        final: bool = False,
        source_at: float | None = None,
    ) -> None:
        callback = self._callbacks.on_caption
        if self._mt_worker is not None and callback is not None:
            callback(
                direction,
                CaptionUpdate(session, generation, source, translated or "", final, source_at),
            )
        elif translated is None:
            self._callbacks.on_source_text(direction, source, final)
        else:
            self._callbacks.on_translated_text(direction, translated, final)

    def _emit_preview(
        self,
        direction: Direction,
        generation: int,
        chunk_seq: int,
        session: int,
        source: str,
        *,
        translated: str | None = None,
        caption: CaptionTrace | None = None,
        mt_started: float | None = None,
    ) -> bool:
        with self._preview_lock:
            if (
                self._stop_event.is_set()
                or direction not in self._active
                or generation != self._preview_gen[direction]
                or chunk_seq != self._chunk_seq[direction]
                or self._draft_blocked(direction)
            ):
                return False
            if self._stale_text(direction, session):
                return False
            if caption is not None:
                if caption.source is None:
                    caption.source = time.monotonic()
                if translated is not None and caption.translation is None:
                    caption.translation = time.monotonic()
                    caption.first_mt_started = mt_started
                self._shown_preview[direction] = (generation, caption)
            else:
                self._shown_preview.pop(direction, None)
            self._publish_caption(direction, session, generation, source, translated)
        return True

    def _withdraw_empty_preview(self, job: _Job) -> None:
        # A partial can be a false positive. Only its own completed decode may
        # retract it; a pending sentence may still own real words and a draft.
        direction = job.direction
        if job.caption is None or direction in self._pending_text:
            return
        with self._preview_lock:
            shown = self._shown_preview.get(direction)
            if (
                shown is None
                or shown[1] is not job.caption
                or shown[0] != self._preview_gen[direction]
                or direction not in self._active
                or self._stale_text(direction, job.session)
            ):
                return
            del self._shown_preview[direction]
            self._publish_caption(direction, job.session, shown[0], "", final=True)

    @staticmethod
    def _join_recognized_text(previous: str, current: str) -> str:
        previous = previous.strip()
        current = current.strip()
        if not previous:
            return current
        if not current:
            return previous

        # Offline ASR commonly returns a growing hypothesis. Prefer the newer
        # version so newly-added punctuation is not lost ("Hello" -> "Hello.").
        previous_folded = previous.casefold()
        current_folded = current.casefold()
        if current_folded.startswith(previous_folded):
            return current
        if previous_folded.startswith(current_folded):
            return previous

        previous_words = previous.split()
        current_words = current.split()
        max_overlap = min(len(previous_words), len(current_words), 12)
        overlap = 0
        for count in range(max_overlap, 0, -1):
            left = [word.casefold().strip(".,!?;:\"'") for word in previous_words[-count:]]
            right = [word.casefold().strip(".,!?;:\"'") for word in current_words[:count]]
            if left == right:
                overlap = count
                break
        if overlap:
            # Replace the overlapping tail with the latest hypothesis. This
            # preserves punctuation/casing corrections supplied by the ASR.
            return " ".join(previous_words[:-overlap] + current_words).strip()

        if not overlap and previous_words and current_words:
            previous_last = previous_words[-1].casefold().strip(".,!?;:\"'")
            current_first = current_words[0].casefold().strip(".,!?;:\"'")
            if len(previous_last) >= 3 and current_first.startswith(previous_last):
                return " ".join(previous_words[:-1] + current_words).strip()
            elif len(current_first) >= 3 and previous_last.startswith(current_first):
                # The new first word is only a shorter partial repeat. Keep the
                # complete previous word and append any genuinely new words.
                novel_words = current_words[1:]
                if not novel_words:
                    return previous
                return " ".join(previous_words + novel_words).strip()

        # Chinese/Japanese ASR output usually has no spaces, so token overlap
        # cannot work. Merge the longest shared character tail/head instead.
        # Requiring at least two characters avoids accidental one-letter merges.
        max_chars = min(len(previous), len(current), 80)
        for count in range(max_chars, 1, -1):
            if previous[-count:].casefold() == current[:count].casefold():
                return f"{previous[:-count]}{current}".strip()

        novel = current
        joiner = " " if previous[-1].isascii() and novel[0].isascii() else ""
        return f"{previous}{joiner}{novel}".strip()

    def _join_chunk(
        self, direction: Direction, pending: _PendingText | None, text: str, *, overlap: bool
    ) -> str:
        if pending is None:
            return text.strip()
        previous, current = _continue_text(pending.text, text)
        # Only reused audio or cumulative captions can repeat the previous hypothesis.
        # Treating independent English chunks as prefixes can turn "do not" +
        # "notice" into "do notice". Keep the existing CJK character merger.
        if (
            pending.source_lang == "en"
            and not overlap
            and not isinstance(self._asr_for(direction), LiveCaptionsAsr)
        ):
            return f"{previous.rstrip()} {current.lstrip()}".strip()
        return self._join_recognized_text(previous, current)

    def _buffer_recognized_text(self, job: _Job, text: str, *, overlap: bool = False) -> None:
        pending = self._pending_text.get(job.direction)
        if pending is not None and pending.session != job.session:
            pending = None
        if pending is None:
            # Reserve the caption generation when a new utterance first enters
            # the stable-text buffer, not when its predecessor finally finishes
            # MT. Continuous speech can have N+1 queued while N is still being
            # translated; without this boundary, N's final callback can clear
            # N+1's draft in the UI because both callbacks share a generation.
            with self._preview_lock:
                self._preview_gen[job.direction] += 1
        combined = self._join_chunk(job.direction, pending, text, overlap=overlap)
        if len(combined) > _PENDING_TEXT_MAX_CHARS:
            # Only reachable while MT is still loading: keep the newest speech bounded.
            combined = combined[-_PENDING_TEXT_MAX_CHARS:]
        caption = pending.caption if pending is not None else job.caption
        self._pending_text[job.direction] = _PendingText(
            caption=caption,
            text=combined,
            source_lang=job.source_lang,
            target_lang=job.target_lang,
            play_voice=job.play_voice,
            updated_at=time.monotonic(),
            created_at=pending.created_at if pending is not None else time.monotonic(),
            pcm=((pending.pcm if pending is not None else b"") + job.pcm)[-_FINAL_ASR_MAX_BYTES:],
            chunk_count=(pending.chunk_count + 1 if pending is not None else 1),
            last_pcm=job.last_pcm if pending is None or pending.session == job.session else None,
            session=job.session,
            end_turn=job.end_turn,
            mid_speech=job.mid_speech,
        )
        # Show recognition immediately, but do not translate an unstable phrase.
        if not self._draft_blocked(job.direction):
            if caption is not None and caption.source is None:
                caption.source = time.monotonic()
            self._publish_caption(
                job.direction, job.session, self._preview_gen[job.direction], combined
            )

    def _flush_stable_text(
        self, *, force: bool = False, directions: tuple[Direction, ...] = tuple(Direction)
    ) -> None:
        now = time.monotonic()
        base_pause_s = self._sentence_pause_ms / 1000.0
        for direction in directions:
            pending = self._pending_text.get(direction)
            if pending is None:
                continue
            if self._stale_text(direction, pending.session):
                self._pending_text.pop(direction, None)
                self._asr_audio_tail[direction] = b""
                continue
            if getattr(self._mt, "warming_up", False):
                continue
            complete = (
                force
                or pending.end_turn
                or self._sentence_complete(direction, pending, now, base_pause_s)
            )
            prefix = None if complete else self._finished_prefix(pending.text)
            if not complete and prefix is None:
                complete = self._confirmed_game_boundary(direction, pending)
                if self._stale_text(direction, pending.session):
                    self._pending_text.pop(direction, None)
                    self._asr_audio_tail[direction] = b""
                    continue
            if complete:
                self._pending_text.pop(direction, None)
                # The overlap tail only belongs to the pending utterance. Keeping
                # it after commit makes the next sentence start with old speech.
                self._asr_audio_tail[direction] = b""
                self._commit(direction, pending)
                continue
            if prefix is None:
                continue
            done, rest = prefix
            # Sentences already followed by more speech are final; only the last may grow.
            self._pending_text[direction] = replace(
                pending,
                text=rest,
                pcm=b"",
                chunk_count=1,
                created_at=now,
                caption=None,
                whole_text=None,
            )
            self._commit(
                direction,
                replace(pending, text=done, pcm=b"", chunk_count=1, last_pcm=None, caption=None),
            )

    def _commit(self, direction: Direction, pending: _PendingText) -> None:
        busy = self._lane[direction].busy
        already_busy = busy.is_set()
        busy.set()
        try:
            with self._preview_lock:
                pending.generation = self._preview_gen[direction]
                self._preview_gen[direction] += 1
            if pending.caption is not None:
                pending.caption.committed = time.monotonic()
            self.inference.record_stability(direction, pending.updated_at)
            self._translate_stable_text(direction, pending)
        finally:
            if not already_busy:
                busy.clear()

    def _finished_prefix(self, text: str) -> tuple[str, str] | None:
        """Split ``text`` into its finished sentences and the trailing unfinished one."""
        sentences = split_sentences(text, min_chars=self._sentence_min_chars)
        if (
            len(sentences) < 2
            or not sentences[-2].rstrip().endswith(_TERMINAL_PUNCT)
            or _ends_mid_sentence(sentences[-2])
        ):
            return None
        joiner = " " if all(s.isascii() for s in sentences) else ""
        return joiner.join(s.strip() for s in sentences[:-1]), sentences[-1].strip()

    def _sentence_complete(
        self, direction: Direction, pending: _PendingText, now: float, pause_s: float
    ) -> bool:
        """Whether the accumulated recognition is a finished sentence worth translating.

        Streaming ASR (zipformer) emits no punctuation, so the end of a sentence is
        a real pause in the speech: no PCM for ``pause_s`` and nothing captured
        that still waits for recognition. The time since the last ASR update is
        not a pause; it also grows while the next phrase is being spoken.
        """
        dangling = _ends_mid_sentence(pending.text)
        if pending.text.rstrip().endswith(_TERMINAL_PUNCT) and not dangling:
            settle = min(pause_s, 0.35)
            if now - pending.updated_at >= settle:
                return True
            # VAD and the utterance cutter already waited for silence. Credit it
            # only for a real pause, never a forced cut or held-back capture.
            return (
                self._config.economy_asr_backend == "local"
                and not pending.mid_speech
                and pending.last_pcm is not None
                and now - pending.last_pcm >= settle
                and self._last_pcm_at.get(direction, now) <= pending.last_pcm
                and not self._buffers[direction].has_audio
                and not self._has_queued_audio(direction)
            )
        elapsed = now - pending.created_at
        max_wait_s = self._sentence_max_wait_ms / 1000.0
        if elapsed >= max_wait_s * 1.5:
            # Speech that never pauses (or continuous audio without VAD).
            return True
        buffer = self._buffers.get(direction)
        if (buffer is not None and buffer.has_audio) or self._has_queued_audio(direction):
            # Captured speech is not recognized yet; it may finish this sentence.
            return False
        last_pcm = self._last_pcm_at.get(direction)
        if last_pcm is None:
            return now - pending.updated_at >= pause_s
        # PCM stops only after the VAD hangover (~600 ms), so half the pause on top
        # of it is already a ~1 s silence: longer than breaths inside a sentence.
        quiet = now - last_pcm
        if elapsed >= max_wait_s:
            # Long sentence: settle for the next short breath between phrases.
            return quiet >= (pause_s if dangling else 0.25)
        # A dramatic pause after "her ability to" is not the end of the sentence.
        return quiet >= (pause_s * 1.5 if dangling else pause_s / 2)

    def _requeue_untranslated(
        self, direction: Direction, pending: _PendingText, sentences: list[str]
    ) -> None:
        joiner = " " if all(s.isascii() for s in sentences) else ""
        text = joiner.join(s.strip() for s in sentences)
        newer = self._pending_text.get(direction)
        if newer is not None:
            text = self._join_recognized_text(text, newer.text)
        now = time.monotonic()
        self._pending_text[direction] = replace(
            pending, text=text, pcm=b"", chunk_count=1, updated_at=now, created_at=now, caption=None
        )

    def _session(self, direction: Direction) -> int:
        metrics = self._callbacks.write_metrics
        return (
            metrics.session(direction) if metrics is not None else self._local_sessions[direction]
        )

    def _reset_session(self, direction: Direction) -> None:
        metrics = self._callbacks.write_metrics
        if metrics is not None:
            metrics.reset(direction)
        else:
            self._local_sessions[direction] += 1

    def _stale_text(self, direction: Direction, session: int) -> bool:
        return self._stop_event.is_set() or session != self._session(direction)

    def _confirmed_game_boundary(self, direction: Direction, pending: _PendingText) -> bool:
        """Move the normal whole pass forward instead of waiting through another turn."""
        if (
            direction != Direction.INBOUND
            or pending.source_lang != "en"
            or not self._async_mt
            or pending.whole_checked
            or pending.chunk_count < 2
            or pending.mid_speech
            or "\n" in pending.text
            # Count captured audio, not just time since the first ASR callback.
            or len(pending.pcm) / 32 < self._sentence_max_wait_ms * 1.5
            or not _ends_mid_sentence(pending.text)
            or not self._buffers[direction].has_audio
            or self._lane[direction].has_priority_work()
            or self.inference.preview_overloaded(direction)
            or getattr(self._asr_for(direction), "model_id", None) != SENSEVOICE
        ):
            return False
        # This runs on the ASR worker. An additional preview must not compete
        # with the whole pass or attach the next phrase to the old caption.
        busy = self._lane[direction].busy
        busy.set()
        try:
            text = self._whole_recognition(direction, pending)
        finally:
            busy.clear()
        if self._stale_text(direction, pending.session):
            return False
        confirmed = bool(text and text.endswith(_TERMINAL_PUNCT) and not _ends_mid_sentence(text))
        self.inference.boundary_check(direction, confirmed=confirmed)
        return confirmed

    def _whole_recognition(self, direction: Direction, pending: _PendingText) -> str | None:
        # Cache even a rejected result for this exact pending buffer. Appending
        # speech constructs a new _PendingText; polling cannot spin on the same PCM.
        if pending.chunk_count <= 1 or "\n" in pending.text:
            return None
        if pending.whole_checked:
            return pending.whole_text
        with self.inference.acquire(direction, Stage.DECODE_WAIT, self._lane[direction].decode):
            if self._stale_text(direction, pending.session):
                return None
            pending.whole_checked = True
            with self.inference.measure(direction, Stage.WHOLE_ASR):
                result = self._asr_for(direction).recognize(
                    pending.pcm + _FINAL_ASR_SILENCE, language=pending.source_lang
                )
        if result and not self._stale_text(direction, pending.session):
            # Keep the existing guard against erasing earlier words on a shorter pass.
            provisional_len = sum(ch.isalnum() for ch in pending.text)
            if sum(ch.isalnum() for ch in result) >= max(1, int(provisional_len * 0.85)):
                pending.whole_text = result.strip()
        return pending.whole_text

    def _translate_stable_text(self, direction: Direction, pending: _PendingText) -> None:
        final_text = self._whole_recognition(direction, pending)
        if self._stale_text(direction, pending.session):
            return
        if final_text and final_text != pending.text:
            pending.text = final_text
            if not self._draft_blocked(direction):
                self._publish_caption(direction, pending.session, pending.generation, final_text)

        if pending.caption is not None:
            pending.caption.submitted = time.monotonic()
            if self._mt_worker is None:
                pending.caption.dequeued = pending.caption.submitted
        if self._mt_worker is not None:
            self._submit_translation(direction, pending)
            return
        # Never hold the shared translation backend during a second ASR pass.
        waiting = self._lane[direction].waiting_for_mt
        waiting.set()
        try:
            with self.inference.acquire(direction, Stage.FINAL_MT_WAIT, self._mt_lock):
                if not self._stale_text(direction, pending.session):
                    self._translate_sentences(direction, pending)
        finally:
            waiting.clear()

    def pending_translations(self, direction: Direction) -> int:
        """Include the active translation and producers waiting for a free slot."""
        with self._mt_counts_lock:
            return self._mt_counts[direction]

    def _track_translation(self, direction: Direction, delta: int) -> None:
        lane = self._lane[direction]
        with self._mt_counts_lock:
            self._mt_counts[direction] += delta
            if any(self._mt_counts[d] for d in lane.directions):
                lane.waiting_for_mt.set()
            else:
                lane.waiting_for_mt.clear()

    def _submit_translation(self, direction: Direction, pending: _PendingText) -> None:
        job = _FinalTranslation(
            direction, replace(pending, pcm=b"", whole_text=None), time.perf_counter_ns()
        )
        self._track_translation(direction, 1)
        # Apply bounded backpressure to the recognition worker, never the GUI.
        while not self._stale_text(direction, pending.session):
            try:
                self._mt_jobs.put(job, timeout=0.05)
                return
            except queue.Full:
                continue
        self._track_translation(direction, -1)

    def _mt_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._mt_jobs.get(timeout=0.05)
            except queue.Empty:
                continue
            try:
                self._run_translation(job)
            except Exception as exc:
                if not self._stop_event.is_set():
                    self._rate_limited_error(f"经济模式翻译失败: {exc}")
                    logger.exception("Final translation failed")
            finally:
                self._track_translation(job.direction, -1)
                self._mt_jobs.task_done()

    def _run_translation(self, job: _FinalTranslation) -> None:
        direction, pending = job.direction, job.pending
        if pending.caption is not None:
            pending.caption.dequeued = time.monotonic()
        self.inference.record_mt_queue(direction, job.queued_at)
        while not self._stale_text(direction, pending.session):
            if getattr(self._mt, "warming_up", False):
                self._stop_event.wait(0.05)
                continue
            with self.inference.acquire(direction, Stage.FINAL_MT_WAIT, self._mt_lock):
                if self._stale_text(direction, pending.session):
                    return
                remaining = self._translate_sentences(direction, pending)
            if not remaining:
                return
            # A fallback started loading. Retry only untranslated sentences in
            # this FIFO slot; the ASR worker alone owns _pending_text.
            pending = replace(pending, text="\n".join(remaining), caption=None, last_pcm=None)
            self._stop_event.wait(0.05)

    def _translate_sentences(self, direction: Direction, pending: _PendingText) -> list[str] | None:
        # Each committed utterance is independent. Repeated calls, even exact
        # repeats, must reach MT and TTS. Only merge overlapping ASR chunks.
        sentences = split_sentences(pending.text, min_chars=self._sentence_min_chars)
        if not sentences:
            self._publish_caption(direction, pending.session, pending.generation, "", final=True)
            return None

        any_ok = False
        for index, sentence in enumerate(sentences):
            if self._stale_text(direction, pending.session):
                return None
            if pending.caption is not None and pending.caption.source is None:
                pending.caption.source = time.monotonic()
            source_at = (
                pending.caption.source
                if len(sentences) == 1 and pending.caption
                else time.monotonic()
            )
            self._publish_caption(direction, pending.session, pending.generation, sentence)
            if pending.caption is not None and pending.caption.translation is None:
                pending.caption.first_mt_started = time.monotonic()
            t_mt = time.perf_counter()
            with self.inference.measure(direction, Stage.FINAL_MT):
                translated = self._translate_sentence(
                    sentence,
                    source_lang=pending.source_lang,
                    target_lang=pending.target_lang,
                )
            mt_ms = (time.perf_counter() - t_mt) * 1000
            logger.info(f"[MT] 耗时={mt_ms:.0f}ms 字数={len(sentence)}")
            if self._stale_text(direction, pending.session):
                return None
            if not translated:
                if getattr(self._mt, "warming_up", False):
                    # MT began loading (e.g. switched to its fallback): keep the rest queued.
                    self._callbacks.on_status(_MT_LOADING_STATUS)
                    if self._mt_worker is not None:
                        return sentences[index:]
                    self._requeue_untranslated(direction, pending, sentences[index:])
                    return None
                self._rate_limited_diag(
                    f"MT 无结果 字数={len(sentence)} {pending.source_lang}→{pending.target_lang}"
                )
                self._publish_caption(
                    direction, pending.session, pending.generation, "", final=True
                )
                continue

            if self._config.economy_mt_backend in ("nllb", "hymt"):
                self.inference.translation(direction, mt_ms)
            any_ok = True
            trace = None
            # A split multi-sentence chunk has no unique sentence boundary. Do not
            # manufacture per-sentence times from one shared timestamp.
            if pending.last_pcm is not None and len(sentences) == 1 and pending.play_voice:
                self._sentence_id += 1
                trace = AudioTrace(
                    direction,
                    pending.session,
                    self._sentence_id,
                    pending.last_pcm,
                    time.monotonic(),
                    0.0,
                )
            metrics = self._callbacks.write_metrics
            if metrics is not None and len(sentences) == 1 and pending.caption is not None:
                metrics.record_caption(
                    direction, pending.session, pending.caption, time.monotonic()
                )
            self._publish_caption(
                direction,
                pending.session,
                pending.generation,
                sentence,
                translated,
                final=True,
                source_at=source_at,
            )
            if pending.play_voice and not self._stale_text(direction, pending.session):
                for clause in _tts_clauses(ensure_terminal_punct(translated)):
                    self._enqueue_tts(
                        direction, clause, pending.target_lang, trace, session=pending.session
                    )
                    trace = None

        if not any_ok:
            self._rate_limited_warning("经济模式翻译失败（MT 无结果）")
        return None

    def _translate_sentence(
        self, sentence: str, *, source_lang: str, target_lang: str
    ) -> str | None:
        try:
            glossary = self._game_glossaries.get((source_lang, target_lang), self._glossary)
            return glossary.translate(
                self._mt, sentence, source_lang=source_lang, target_lang=target_lang
            )
        except DamagedTermsError:
            self._rate_limited_warning("译文中的术语标记缺失或重复，已跳过本句，请核对词表。")
            return None

    @staticmethod
    def _asr_unavailable_message(asr: AsrBackend) -> str | None:
        """If ASR finished loading unsuccessfully, return a user-facing error."""
        if getattr(asr, "configured", False):
            return None
        if getattr(asr, "warming_up", False):
            return None
        if isinstance(asr, LiveCaptionsAsr):
            return _ERR_NO_LIVECAPTIONS
        if isinstance(asr, FasterWhisperAsr):
            return _ERR_NO_WHISPER
        if isinstance(asr, SherpaOnnxAsr):
            return _ERR_NO_SHERPA
        if isinstance(asr, QwenLocalAsr):
            return _ERR_NO_QWEN_ASR
        if getattr(asr, "_failed", False):
            return "经济模式 ASR 不可用（见日志）"
        return None

    def _recover_game_tail(self, job: _Job, asr: AsrBackend, text: str) -> str:
        # Called under lane.decode, once per final job, never from the preview loop.
        if (
            job.direction != Direction.INBOUND
            or job.source_lang != "en"
            or not self._async_mt
            or job.mid_speech
            or job.direction in self._pending_text
            or not isinstance(asr, SherpaOnnxAsr)
            or asr.model_id != SENSEVOICE
            or not _ends_mid_sentence(text)
            or self._stale_text(job.direction, job.session)
            or self.inference.preview_overloaded(job.direction)
            or not self._lane[job.direction].jobs.empty()
        ):
            return text
        prefix = text.casefold().rstrip("。！？.!?，, ").split()
        if len(prefix) < 4:
            return text
        with self.inference.measure(job.direction, Stage.TAIL_RECHECK):
            candidate = asr.recheck_quiet_tail(job.pcm)
        if (
            candidate
            and candidate.endswith(_TERMINAL_PUNCT)
            and not _ends_mid_sentence(candidate)
            and candidate.casefold().split()[: len(prefix)] == prefix
            and len(candidate.split()) > len(prefix)
            and not self._stale_text(job.direction, job.session)
        ):
            self.inference.restored_tail(job.direction)
            return candidate
        return text

    def _process_job(self, job: _Job, *, retry: bool = False) -> None:
        if self._stale_text(job.direction, job.session):
            return
        if not retry and job.direction in self._deferred_asr_jobs:
            # The backend can become ready while queue.get() is waiting.
            self._defer_asr_job(job)
            return
        asr = self._asr_for(job.direction)
        if not getattr(asr, "configured", False) and getattr(asr, "warming_up", False):
            self._defer_asr_job(job, retry=retry)
            self._rate_limited_diag("ASR 加载中，已保留音频等待识别")
            return
        pcm_ms = len(job.pcm) / 2.0 / 16000.0 * 1000.0
        t0 = time.perf_counter()
        self._rate_limited_diag(
            f"经济模式 job 开始 {job.direction.value} "
            f"pcm_ms={pcm_ms:.0f} src={job.source_lang}→{job.target_lang}"
        )

        overlap = self._asr_audio_tail[job.direction]
        asr_pcm = overlap + job.pcm
        # After a real pause the next chunk starts a new phrase; re-hearing this one
        # would glue an isolated "Why?" onto whatever is said a second later.
        self._asr_audio_tail[job.direction] = (
            asr_pcm[-_ASR_OVERLAP_BYTES:] if job.mid_speech else b""
        )
        with self.inference.acquire(
            job.direction, Stage.DECODE_WAIT, self._lane[job.direction].decode
        ):
            if self._stale_text(job.direction, job.session):
                self._asr_audio_tail[job.direction] = b""
                return
            preview = job.preview
            if (
                preview is not None
                and preview.text
                and preview.trace is job.caption
                and preview.length == len(job.pcm)
                and preview.overlap == overlap
                and preview.session == job.session
                and preview.language == job.source_lang
            ):
                self.inference.reused_preview(job.direction)
                text: str | None = preview.text
                # A speculative final is real work; don't bias load policy with
                # a zero-duration sample or leave it stuck on old observations.
                t_asr = preview.pause_ms or 0.0
                record_asr = preview.pause_ms is not None
            else:
                record_asr = True
                t_asr_s = time.perf_counter()
                asr_started = time.monotonic()
                with self.inference.measure(job.direction, Stage.FINAL_ASR):
                    text = asr.recognize(asr_pcm, language=job.source_lang)
                asr_finished = time.monotonic()
                t_asr = (time.perf_counter() - t_asr_s) * 1000.0
                if job.caption is not None and text:
                    if job.caption.asr_started is None:
                        job.caption.asr_started = asr_started
                    if job.caption.asr_finished is None:
                        job.caption.asr_finished = asr_finished
            if text and not overlap:
                text = self._recover_game_tail(job, asr, text)
        if self._stale_text(job.direction, job.session):
            self._asr_audio_tail[job.direction] = b""
            return
        text = (text or "").strip()
        if not text:
            unavailable = self._asr_unavailable_message(asr)
            if unavailable:
                self._rate_limited_error(unavailable)
            elif getattr(asr, "warming_up", False):
                self._asr_audio_tail[job.direction] = overlap
                self._defer_asr_job(job, retry=retry)
                self._rate_limited_diag("ASR 加载中，已保留音频等待识别")
            else:
                self._withdraw_empty_preview(job)
                self._rate_limited_diag(f"ASR 无结果 {job.direction.value} pcm_ms={pcm_ms:.0f}")
            return

        if record_asr and self._config.economy_asr_backend == "local":
            self.inference.recognition(job.direction, t_asr, pcm_ms)
        # Only chunks decoded with the preceding PCM tail can re-hear its words.
        pending = self._pending_text.get(job.direction)
        if pending is not None and pending.session == job.session:
            if overlap:
                text = _trim_repeated_head(pending.text, text)
            elif not isinstance(asr, LiveCaptionsAsr):
                # A new, non-overlapping PCM job can repeat a short instruction
                # before the previous one has reached the sentence timeout.
                key = text.rstrip("。！？.!?").casefold()
                previous = pending.text.rsplit("\n", 1)[-1].rstrip("。！？.!?").casefold()
                if pending.end_turn or (key and key == previous):
                    if not getattr(self._mt, "warming_up", False):
                        self._commit(job.direction, self._pending_text.pop(job.direction))
                    # Warming MT, including a fallback started by the commit above:
                    # retain a hard boundary in the bounded pending text buffer.
                    waiting = self._pending_text.pop(job.direction, None)
                    if waiting is not None:
                        text = (
                            ensure_terminal_punct(waiting.text) + "\n" + ensure_terminal_punct(text)
                        )
                        job = replace(job, last_pcm=None, caption=None)
        if self._stale_text(job.direction, job.session):
            return
        self._buffer_recognized_text(job, text, overlap=bool(overlap))
        if job.end_turn and not getattr(self._mt, "warming_up", False):
            self._commit(job.direction, self._pending_text.pop(job.direction))
        total = (time.perf_counter() - t0) * 1000.0
        # Speech content stays out of the app log unless debugging is enabled.
        logger.info(
            f"[ASR] 音频时长={pcm_ms:.0f}ms ASR={t_asr:.0f}ms 处理={total:.0f}ms | 字数={len(text)}"
        )
        logger.debug(f"[ASR] 短语: {text[:40]}")

    def _rate_limited_error(self, msg: str) -> None:
        now = time.time()
        if now - self._last_err_at < _ERR_LOG_INTERVAL:
            return
        self._last_err_at = now
        self._callbacks.on_error(msg)
        self._callbacks.on_status(msg)

    def _rate_limited_warning(self, msg: str) -> None:
        """Per-sentence degradation: log line only, never an error dialog."""
        now = time.time()
        if now - self._last_warn_at.get(msg, 0.0) < _ERR_LOG_INTERVAL:
            return
        self._last_warn_at[msg] = now
        logger.warning(msg)
        self._callbacks.on_status(msg)

    def _rate_limited_diag(self, msg: str) -> None:
        now = time.time()
        if now - self._last_diag_at < _DIAG_LOG_INTERVAL:
            return
        self._last_diag_at = now
        logger.info(msg)

    def _stop_worker(self) -> None:
        for lane in self._lanes:
            with suppress(queue.Full):
                lane.jobs.put_nowait(None)
        # One shutdown budget, independent of how many recognizers were started.
        deadline = time.monotonic() + 2.0
        for lane in self._lanes:
            for thread in (lane.worker, lane.preview):
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=max(0, deadline - time.monotonic()))
            with suppress(queue.Empty):
                while True:
                    lane.jobs.get_nowait()
                    lane.jobs.task_done()
        if self._mt_worker is not None and self._mt_worker is not threading.current_thread():
            self._mt_worker.join(timeout=max(0, deadline - time.monotonic()))
        self._preview_state.clear()
        self._shown_preview.clear()

    def _stop_tts_worker(self) -> None:
        self._tts_stop_event.set()
        with suppress(Exception):
            self._tts_queue.put_nowait(None)
        worker = self._tts_worker
        if worker is not None and worker is not threading.current_thread() and worker.is_alive():
            worker.join(timeout=2.0)
        if worker is None or not worker.is_alive():
            self._tts_worker = None
        while True:
            try:
                self._tts_queue.get_nowait()
            except queue.Empty:
                break
            else:
                with suppress(Exception):
                    self._tts_queue.task_done()

    def _stop_backends(self) -> None:
        for asr in self._started_asrs:
            with suppress(Exception):
                asr.stop()
        self._started_asrs.clear()
        if self._tts_started:
            with suppress(Exception):
                self._tts.stop()
            self._tts_started = False
        if not self._backends_started:
            return
        with suppress(Exception):
            self._mt.stop()
        self._backends_started = False

    def close(self) -> None:
        with self._lifecycle_lock:
            if self._stop_event.is_set():
                return
            self._stop_event.set()
            self._tts_stop_event.set()
        for direction in list(self._active):
            self.stop_direction(direction)
        for buf in self._buffers.values():
            buf.clear()
        self._stop_worker()
        self._stop_tts_worker()
        threads = [t for lane in self._lanes for t in (lane.worker, lane.preview)]
        threads.extend((self._mt_worker, self._tts_worker))
        running = [t for t in threads if t is not None and t.is_alive()]
        if running:
            # Native inference is not interruptible. Never unload a backend still in use.
            threading.Thread(
                target=self._release_after, args=(running,), name="economy-release", daemon=True
            ).start()
        else:
            self._release_after([])

    def _release_after(self, running: list[threading.Thread]) -> None:
        for thread in running:
            thread.join()
        # Producers and the consumer are now stopped, even on a timed-out close.
        with suppress(queue.Empty):
            while True:
                job = self._mt_jobs.get_nowait()
                self._track_translation(job.direction, -1)
                self._mt_jobs.task_done()
        self._deferred_asr_jobs.clear()
        self._pending_text.clear()
        self._stop_backends()
