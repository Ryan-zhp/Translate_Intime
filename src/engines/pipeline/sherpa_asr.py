"""本地流式 ASR via sherpa-onnx (ONNX Runtime, 低延迟).

sherpa-onnx 是下一代 Kaldi 团队 (k2-fsa) 的 ONNX 流式语音识别运行时,
复用项目已有的 onnxruntime, 无需 PyTorch / TensorFlow.
模型缓存在项目内 resource/asr/<slug>/, 与 NLLB / Kokoro / Silero VAD 风格一致.

多模型路由:
  英文输入 → 纯英文流式 Zipformer (识别准确, 不会被中文 token 干扰)
  中文输入 → 中英双语流式 Zipformer (兼容中英混说)
  根据 recognize(language=...) 参数自动路由, 无需用户手动切换.
"""

from __future__ import annotations

import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.engines.pipeline.model_catalog import SENSEVOICE, XASR, ZIPFORMER_EN, ZIPFORMER_ZH_EN
from src.engines.pipeline.model_manifests import SHERPA_ASR, XASR_RELEASE
from src.utils.logger import logger
from src.utils.model_fetch import ReleaseManifest, RepoManifest
from src.utils.resource_paths import model_resource_root

_LOG_INTERVAL_SEC = 30.0
# Silence fed after each streaming utterance (sherpa-onnx examples use 0.66 s).
_STREAMING_TAIL_PADDING = np.zeros(int(0.66 * 16000), dtype=np.float32)
# X-ASR can drop the final syllable with the Zipformer flush. Feed zeros in
# memory rather than waiting for another microphone chunk or changing VAD.
_XASR_TAIL_PADDING = np.zeros(16000, dtype=np.float32)


def _manifest(model_id: str) -> RepoManifest | ReleaseManifest:
    return XASR_RELEASE if model_id == XASR else SHERPA_ASR[model_id]


# ---- 流式模型注册表 -------------------------------------------------------
# 模型按固定文件清单下载，包含:
#   encoder / decoder / joiner / tokens 四个文件
# 优先使用 int8 量化版, 体积减半且识别精度基本无损.
# 流式模型的分块长度不是端到端字幕延迟。

_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    XASR: {
        "title": "X-ASR 中英流式 · 带标点",
        "lang": "bilingual",
        "files": {
            "encoder": "encoder.int8.onnx",
            "decoder": "decoder.onnx",
            "joiner": "joiner.int8.onnx",
            "tokens": "tokens.txt",
            "bpe": "bpe.model",
        },
    },
    # 中英双语流式 Zipformer (覆盖中英混说场景)
    "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20": {
        "title": "Zipformer 中英双语 流式",
        "lang": "bilingual",
        "download_mb": 200,
        "ram_mb": 500,
        "quality": "良好，中英混说识别稳",
        "note": "中文方向推荐：覆盖中英混说",
        "recommended_for_zh": True,
        "repo": "csukuangfj/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20",
        "files": {
            "encoder": "encoder-epoch-99-avg-1.int8.onnx",
            "decoder": "decoder-epoch-99-avg-1.int8.onnx",
            "joiner": "joiner-epoch-99-avg-1.int8.onnx",
            "tokens": "tokens.txt",
        },
    },
    # 纯英文流式 Zipformer (英文识别准确, 不会被中文 token 干扰)
    "sherpa-onnx-streaming-zipformer-en-2023-06-26": {
        "title": "Zipformer 英文 流式",
        "lang": "en",
        "download_mb": 80,
        "ram_mb": 300,
        "quality": "英文识别准确，不会误判为中文",
        "note": "英文方向推荐：纯英文模型，准确度高",
        "recommended_for_en": True,
        "repo": "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        "files": {
            "encoder": "encoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
            "decoder": "decoder-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
            "joiner": "joiner-epoch-99-avg-1-chunk-16-left-64.int8.onnx",
            "tokens": "tokens.txt",
        },
    },
}

# ---- Offline 模型注册表 --------------------------------------------------
# SenseVoice (达摩院 FunASR): 多语言 (中英日韩粤), 噪声鲁棒, 自带标点和大小写.
# 使用 OfflineRecognizer, 需整段送入, 延迟略高于流式但对游戏实况识别更准.

_OFFLINE_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17": {
        "title": "SenseVoice 多语言 离线",
        "lang": "auto",
        "download_mb": 240,
        "ram_mb": 600,
        "quality": "优秀，噪声鲁棒，自带标点大小写",
        "note": "推荐游戏实况：多语言，对 BGM/音效抗干扰",
        "recommended": True,
        "repo": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "files": {
            "model": "model.int8.onnx",
            "tokens": "tokens.txt",
        },
        "kind": "sense_voice",
    },
}

# 语言 → 模型 id 的自动映射 (model_id="auto" 时使用, 仅流式)
_LANG_MODEL_MAP: dict[str, str] = {
    "en": ZIPFORMER_EN,
    "zh": ZIPFORMER_ZH_EN,
}
# 需要预加载的语言 (流式模型)
_PRELOAD_LANGS = ("zh", "en")


def _zipformer_hotwords(words: list[str], tokens: Path) -> list[str]:
    """These Zipformers have uppercase Latin BPE and individual Chinese tokens.

    Never bias a partial phrase or pass unsupported characters to the native
    encoder. Leave the original spelling in the translation glossary.
    """
    alphabet = {
        piece
        for line in tokens.read_text(encoding="utf-8").splitlines()
        if line.strip() and len(piece := line.split()[0]) == 1 and piece != "▁"
    }
    phrases: dict[str, None] = {}
    for word in words:
        text = " ".join(word.upper().split())
        if text and all(c == " " or c in alphabet for c in text):
            phrases[text] = None
    return list(phrases)


def _zipformer_vocab(tokens: Path, dest: Path) -> None:
    # These releases lack merge scores. Approximate them by token rank: the BPE
    # encoder should prefer common low-ID pieces over rare ones.
    with dest.open("w", encoding="utf-8", newline="\n") as stream:
        for line in tokens.read_text(encoding="utf-8").splitlines():
            if line.strip():
                piece, token_id = line.split()
                stream.write(f"{piece} {-int(token_id)}\n")


def _export_bpe_vocab(model: Path, dest: Path) -> None:
    # The native vocabulary parser requires text and can exit on binary protobuf input.
    import sentencepiece as spm

    pieces = spm.SentencePieceProcessor(model_file=str(model))
    with dest.open("w", encoding="utf-8", newline="\n") as stream:
        for i in range(pieces.get_piece_size()):
            piece = pieces.id_to_piece(i)
            if not piece or any(c.isspace() for c in piece):
                raise ValueError("无效的热词词表")
            stream.write(f"{piece} {pieces.get_score(i)}\n")


def model_slug(model_id: str) -> str:
    """Filesystem-safe directory name."""
    raw = (model_id or "").strip().rstrip("/")
    slug = raw.split("/")[-1] if "/" in raw else raw
    return re.sub(r"[^\w.\-]+", "_", slug) or "sherpa_asr"


def sherpa_cache_dir(model_id: str) -> Path:
    return model_resource_root() / "asr" / model_slug(model_id)


def list_local_asr_model_ids() -> list[str]:
    return list(_MODEL_REGISTRY.keys()) + list(_OFFLINE_MODEL_REGISTRY.keys())


def local_asr_model_info(model_id: str) -> dict[str, Any] | None:
    mid = (model_id or "").strip()
    return _MODEL_REGISTRY.get(mid) or _OFFLINE_MODEL_REGISTRY.get(mid)


def _is_offline_model(model_id: str) -> bool:
    """True if model_id is in the offline registry (SenseVoice etc.)."""
    return (model_id or "").strip() in _OFFLINE_MODEL_REGISTRY


# 英文流式 Zipformer (LibriSpeech 训练) 输出全大写, 需后处理恢复大小写.
# 规则: 整体转小写 → 句首字母大写 → 还原 "i" → "I" (含缩写 i'm, i've, i'll...).
_I_PATTERN = re.compile(r"\bi(?=['\s]|$)", re.IGNORECASE)


def _recase_english(text: str) -> str:
    """把 LibriSpeech 模型的全大写输出转回正常大小写."""
    out = text.lower()
    # 句首大写 (按 . ! ? 切分)
    out = re.sub(
        r"(^|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        out,
    )
    # 还原 "i" → "I" (单独的 i, 包括 i'm, i've, i'll, i'd)
    out = _I_PATTERN.sub("I", out)
    return out


# SenseVoice 输出会带事件/情感标签: <|BGM|> <|Laughter|> <|HAPPY|> <|Noise|> 等.
# 这些标签对翻译无用, 且会干扰 MT, 需过滤.
_SENSE_TAG_PATTERN = re.compile(r"<\|[^|]+\|>")

# SenseVoice (offline) 对尾部静音/低能量段易产生语气词幻听.
# 表现: 句末标点后出现孤立语气词 (如 "你好。啊", "谢谢。嗯"), 甚至交替连续
#       ("你好。啊。嗯"). 这些语气词前有终止标点, 大概率是模型幻觉, 予以裁剪.
# 正则: 以标点 group(1) 开头, 后接任意数量的 "语气词+可选标点" 序列, 到结尾.
# 替换为 group(1) (保留第一个标点). 不影响正常语气词 (无标点在前, 如 "你好啊").
_TRAILING_FILLER_PATTERN = re.compile(
    r"([。！？.!?])(?:\s*[啊呀呢吧嘛嗯哼哦噢唉哎呜哇了的一是的在]\s*[。！？.!?]?)*\s*$"
)


def _clean_sensevoice_output(text: str) -> str:
    """过滤 SenseVoice 输出的事件标签和尾部幻听语气词."""
    if not text:
        return text
    # 1. 去掉 <|...|> 事件/情感标签
    out = _SENSE_TAG_PATTERN.sub("", text)
    # 2. 裁剪句末标点后的交替语气词序列 (幻听)
    #    一轮即可匹配整段交替序列; 循环兜底以防边缘情况
    prev = None
    while prev != out:
        prev = out
        out = _TRAILING_FILLER_PATTERN.sub(r"\1", out)
    return out.strip()


# 尾部静音裁剪: 从源头减少 SenseVoice 对低能量尾段的语气词幻听.
# 扫描 PCM 尾部, 按 32ms 窗口计算 RMS, 找到最后一个高于阈值的窗口,
# 保留到该窗口后 +80ms 余量, 其后截断. 安全限制: 最多裁剪 40%, 保留 ≥300ms.
_TRIM_WINDOW_MS = 32
_TRIM_MARGIN_MS = 80
_TRIM_RMS_THRESHOLD = 0.01  # 约 -40dB, 低于此视为静音/底噪
_TRIM_MIN_KEEP_MS = 300
_TRIM_MAX_RATIO = 0.4


def _quiet_speech_gain(samples: np.ndarray) -> float:
    """Bounded gain on an already buffered ASR chunk, not capture, VAD or playback."""
    # No lookahead beyond this preview/final. Avoid boosting normal audio, isolated
    # impulses, near-silence and steady background levels. Never normalize each frame.
    frames = samples.size // 512
    if frames < 8:
        return 1.0
    peak = float(np.max(np.abs(samples)))
    if not 0 < peak < 0.125:
        return 1.0
    blocks = samples[: frames * 512].reshape(frames, 512)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    floor, speech = np.percentile(rms, [10, 90])
    if speech < max(12 / 32768, 3 * floor) or np.count_nonzero(rms >= speech / 2) < 3:
        return 1.0
    return min(32.0, 0.125 / peak)


def _trim_trailing_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """裁剪 PCM float32 尾部低能量段, 减少模型对静音的幻听."""
    if samples.size == 0:
        return samples
    win = max(64, int(_TRIM_WINDOW_MS * sample_rate / 1000.0))
    margin = int(_TRIM_MARGIN_MS * sample_rate / 1000.0)
    min_keep = int(_TRIM_MIN_KEEP_MS * sample_rate / 1000.0)
    max_trim = int(samples.size * _TRIM_MAX_RATIO)
    if samples.size <= min_keep + win:
        return samples
    # 扫描下限: 不低于 min_keep, 且不超过 max_trim 比例
    scan_floor = max(min_keep, samples.size - max_trim)
    # 从尾向头扫描, 找最后一个 RMS 高于阈值的窗口.
    # 初始 last_loud_end = scan_floor: 若整个扫描范围都是静音, 则裁剪到下限+余量.
    last_loud_end = scan_floor
    pos = samples.size
    while pos - win >= scan_floor:
        pos -= win
        chunk = samples[pos : pos + win]
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if rms >= _TRIM_RMS_THRESHOLD:
            last_loud_end = pos + win
            break
    keep_end = min(samples.size, last_loud_end + margin)
    if keep_end < min_keep:
        keep_end = min_keep
    if keep_end >= samples.size:
        return samples
    return samples[:keep_end]


# 无效输出过滤: SenseVoice 对纯 BGM/噪声段会输出孤立标点或单字符.
# 这类输出无翻译价值, 且会刷屏, 予以过滤.
# 规则:
#   - 纯标点 → 过滤
#   - 实质字符 < 2 → 过滤 (如 "F." "啊.")
#   - 单个英文单词 (无空格) 且 ≤4 字符 → 过滤 (如 "The." "No." "Yeah.")
#     游戏噪点常是这种孤立短词; 真实语音至少是一个短语
#     例外: _SHORT_UTTERANCES 里的疑问词/应答/口令单独成句也有意义 (如 "Why?")
#   - 中文 ≥2 字 → 保留 (中文信息密度高, "你好" "谢谢" 都是有效输出)
_PUNCT_ONLY_PATTERN = re.compile(r"^[\s。！？.!?，,、；;：:~～…—\-]+$")
_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_SHORT_UTTERANCES = frozenset(
    {
        "why", "what", "who", "how", "when", "yes", "okay", "ok", "hi", "hey",
        "help", "wait", "stop", "go", "run", "push", "back", "nice", "gg",
    }
)  # fmt: skip


_NON_SPEECH_TAG = re.compile(r"<\|(?:BGM|Music|Noise|Laughter|Applause|Cough|Sneeze)\|>", re.I)
_SHORT_CALLOUT = re.compile(
    r"(?:no|left|up|down|mid|rush|hold|fire|ammo|bomb|ct|ak|awp|[0-9]{1,3}|"
    r"one|two|four|five|six|ten|[左右上下停撤别不一二三四五六七八九十])[.!?。！？]?",
    re.IGNORECASE | re.ASCII,
)


_SPECTRUM_WINDOW = np.hanning(640).astype(np.float32)


def _broadband_only(samples: np.ndarray) -> bool:
    """Reject sustained, uniformly noise-like spectra, not merely quiet speech."""
    # Bound the work to short replies. A single structured 40 ms frame is
    # enough to keep a possible vowel, even amid much louder background noise.
    frames = samples.size // 640
    if not 4 <= frames <= 60:
        return False
    blocks = samples[: frames * 640].reshape(frames, 640)
    energy = np.mean(blocks * blocks, axis=1)
    active = blocks[energy > energy.max() * 0.01]
    if len(active) < 4:
        return False
    power = np.abs(np.fft.rfft(active * _SPECTRUM_WINDOW, axis=1)) ** 2
    # Spectral flatness = geometric / arithmetic mean power. Exclude silent
    # padding above; guard exact zero bins without imposing an audio level.
    power = np.maximum(power, np.finfo(np.float32).tiny)
    flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(power, axis=1)
    return bool(flatness.min() > 0.12 and flatness.mean() > 0.25)


def _audible_callout(text: str, samples: np.ndarray) -> bool:
    # Keep the noise filter for isolated tokens unless four consecutive 20 ms
    # windows contain signal. A single click or digital silence is insufficient.
    if not _SHORT_CALLOUT.fullmatch(text):
        return False
    frames = samples.size // 320
    if frames < 4:
        return False
    blocks = samples[: frames * 320].reshape(frames, 320)
    active = np.mean(blocks * blocks, axis=1) >= 0.003**2
    return bool(np.any(active[:-3] & active[1:-2] & active[2:-1] & active[3:]))


def _is_meaningless_output(text: str) -> bool:
    """判断 ASR 输出是否无意义 (纯标点 / 单字符 / 孤立短词).

    过滤游戏 BGM 段的噪点输出: "." "F." "No." "The." "Yeah." 等.
    保留有效短输出: "你好" "Hello world" "谢谢" 等.
    """
    if not text:
        return True
    stripped = text.strip()
    if not stripped:
        return True
    # 纯标点
    if _PUNCT_ONLY_PATTERN.match(stripped):
        return True
    # 去掉所有标点和空白后的实质字符
    letters = re.sub(r"[\s\W_]+", "", stripped, flags=re.UNICODE)
    if len(letters) < 2:
        return True
    # 含中日韩字符 → 保留 (中文信息密度高, 2 字即有效)
    if _CJK_PATTERN.search(stripped):
        return False
    # 纯英文/拉丁字符: 单个单词 (无空格) 且 ≤4 字符 → 噪点
    # 真实语音至少是短语 (含空格) 或较长单词
    if letters.lower() in _SHORT_UTTERANCES:
        return False
    return bool(" " not in stripped and len(letters) <= 4)


class SherpaOnnxAsr:
    """本地 ASR (sherpa-onnx) — 流式 + 离线模型.

    - 流式 (OnlineRecognizer): 多模型按语言路由, 英文→英文模型, 中文→双语模型
    - 离线 (OfflineRecognizer): SenseVoice 单模型支持多语言, 噪声鲁棒, 自带标点
    - 懒下载: 首次调用时从镜像下载 ONNX 模型到 resource/asr/<slug>/
    - 热词: 流式 Transducer 支持 (hotwords_file + modified_beam_search)
    - 复用 onnxruntime, 无 PyTorch / TensorFlow 依赖
    """

    # Each recognize() creates a fresh stream with identical final padding.
    reusable_preview = True

    def __init__(
        self,
        *,
        model_id: str = "auto",
        auto_download: bool = True,
        device_preference: str = "auto",
        hotwords: list[str] | None = None,
        hotwords_score: float = 2.0,
    ) -> None:
        self._model_id = (model_id or "auto").strip().lower()
        self._auto_download = auto_download
        self._device_preference = (device_preference or "auto").strip().lower()
        self._started = False
        self._last_err_at = 0.0
        self._lock = threading.Lock()

        # 热词: 每行一个词, 写入临时文件供 OnlineRecognizer 加载.
        # 必须配合 modified_beam_search 解码, greedy_search 不支持热词.
        # 注意: 仅流式 Transducer 模型支持热词, SenseVoice 等离线模型不支持.
        self._hotwords = [w.strip() for w in (hotwords or []) if w and w.strip()]
        self._hotwords_score = float(hotwords_score)

        # 按语言维护 recognizer 状态
        # lang_key → recognizer (OnlineRecognizer / OfflineRecognizer 实例)
        self._recognizers: dict[str, Any] = {}
        self._lang_loading: set[str] = set()
        self._lang_ready: set[str] = set()
        self._lang_failed: set[str] = set()

    # ---- 模型选择 ----

    @property
    def _is_offline(self) -> bool:
        """当前 model_id 是否为离线模型 (SenseVoice 等)."""
        return _is_offline_model(self._model_id)

    def _model_id_for_lang_key(self, lang_key: str) -> str:
        """根据 lang_key 返回模型 id.

        - 离线模型 / 固定 model_id: 所有语言都用同一个模型
        - auto: 按语言路由 (en→英文模型, zh→双语模型)
        """
        if self._model_id and self._model_id != "auto":
            return self._model_id
        return _LANG_MODEL_MAP.get(lang_key, _LANG_MODEL_MAP["zh"])

    def _lang_key_for_language(self, language: str) -> str:
        """外部 language 参数 → 内部 lang_key.

        - 离线模型 / 固定 model_id: 所有语言都映射到 "fixed"
        - auto: en → "en", zh/其他 → "zh"
        """
        if self._is_offline or (self._model_id and self._model_id != "auto"):
            return "fixed"
        lang = (language or "")[:2].lower()
        if lang == "en":
            return "en"
        return "zh"

    def _lang_keys_to_load(self) -> list[str]:
        """需要预加载的 lang_key 列表."""
        if self._is_offline or (self._model_id and self._model_id != "auto"):
            return ["fixed"]
        return list(_PRELOAD_LANGS)

    # ---- 公开接口 ----

    @property
    def configured(self) -> bool:
        """至少一个语言模型就绪即视为可用."""
        return bool(self._lang_ready)

    @property
    def warming_up(self) -> bool:
        """有模型正在加载且还没有任何模型就绪."""
        return bool(self._lang_loading) and not self._lang_ready

    @property
    def model_id(self) -> str:
        return self._model_id

    def start(self) -> None:
        self._started = True
        self.start_loading()

    def stop(self) -> None:
        self._started = False

    def start_loading(self) -> None:
        """异步加载所有需要的语言模型."""
        with self._lock:
            pending = [
                k
                for k in self._lang_keys_to_load()
                if k not in self._lang_ready
                and k not in self._lang_failed
                and k not in self._lang_loading
            ]
            if not pending:
                return
            for k in pending:
                self._lang_loading.add(k)

        for lang_key in pending:
            model_id = self._model_id_for_lang_key(lang_key)
            logger.info(f"正在加载本地 ASR ({lang_key}={model_id})…")
            thread = threading.Thread(
                target=self._load_lang_background,
                args=(lang_key,),
                name=f"sherpa-asr-loader-{lang_key}",
                daemon=True,
            )
            thread.start()

    def recognize(self, pcm: bytes, *, language: str) -> str | None:
        """根据 language 路由到对应模型的 recognizer 进行识别."""
        if not pcm or not self._started:
            return None
        lang_key = self._lang_key_for_language(language)
        if lang_key not in self._lang_ready:
            # 触发懒加载 (如果还没开始)
            if lang_key not in self._lang_failed and lang_key not in self._lang_loading:
                self.start_loading()
            return None
        recognizer = self._recognizers.get(lang_key)
        if recognizer is None:
            return None
        try:
            return self._recognize_with(recognizer, pcm, lang_key)
        except Exception as exc:
            now = time.time()
            if now - self._last_err_at >= _LOG_INTERVAL_SEC:
                self._last_err_at = now
                logger.warning(f"sherpa-onnx ASR recognize failed ({lang_key}): {exc}")
            return None

    # ---- 内部方法 ----

    def recheck_quiet_tail(self, pcm: bytes) -> str | None:
        """Re-decode only a substantial, non-silent tail removed from English SenseVoice."""
        if not self._started or self.model_id != SENSEVOICE:
            return None
        recognizer = self._recognizers.get("fixed")
        if recognizer is None:
            return None
        try:
            return self._recognize_with(recognizer, pcm, "fixed", restore_tail=True)
        except Exception:
            logger.debug("SenseVoice tail recheck unavailable", exc_info=True)
            return None

    def _recognize_with(
        self, recognizer: Any, pcm: bytes, lang_key: str, *, restore_tail: bool = False
    ) -> str | None:
        # PCM16 s16le → float32 [-1, 1]
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return None
        # Upstream VAD may already remove quiet gaps, so a steady signal can be
        # valid speech. Decode every chunk and filter meaningless text below.
        original = samples
        model_id = self._model_id_for_lang_key(lang_key)
        if model_id in (SENSEVOICE, ZIPFORMER_EN, ZIPFORMER_ZH_EN):
            gain = _quiet_speech_gain(samples)
            if gain > 1:
                samples = samples * gain
        if self._is_offline:
            trimmed = _trim_trailing_silence(samples, 16000)
            if restore_tail:
                discarded = samples[trimmed.size :]
                # At least half a second removed and multiple active frames.
                # A silent pad or an isolated click cannot justify another decode.
                if discarded.size < 8000:
                    return None
                frames = discarded[: discarded.size // 512 * 512].reshape(-1, 512)
                rms = np.sqrt(np.mean(frames * frames, axis=1))
                if np.count_nonzero(rms >= 12 / 32768) < 3:
                    return None
            else:
                samples = trimmed
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, samples)

        if self._is_offline:
            # Offline (SenseVoice): 一次性解码, result 在 stream.result.text
            recognizer.decode_stream(stream)
            result = getattr(stream, "result", None)
            if isinstance(result, dict):
                raw_text, event = result.get("text"), result.get("event")
            else:
                raw_text = getattr(result, "text", result if isinstance(result, str) else None)
                event = getattr(result, "event", None)
            if not isinstance(raw_text, str) or not raw_text.strip():
                return None
            text = _clean_sensevoice_output(raw_text)
            signal = original[: samples.size]
            ambiguous = _is_meaningless_output(text)
            if ambiguous:
                # Only veto an exception to the junk filter. BGM may accompany
                # actual speech, including otherwise valid one-word replies.
                if not _audible_callout(text, signal) or _NON_SPEECH_TAG.search(raw_text):
                    return None
                if isinstance(event, str):
                    tag = event if "<|" in event else f"<|{event}|>"
                    if _NON_SPEECH_TAG.search(tag):
                        return None
            short_reply = ambiguous or text.rstrip(".!?。！？").casefold() in _SHORT_UTTERANCES
            if short_reply and (not signal.any() or _broadband_only(signal)):
                return None
            return text or None

        # 流式 (OnlineRecognizer): 增量解码
        # Each recognize() call owns a complete temporary stream. The encoder only
        # emits a frame once it has seen its right context, so the last words
        # stay undecoded ("beautiful" → "beauti", or dropped) unless silence is
        # fed after the speech before marking the input finished.
        tail = _XASR_TAIL_PADDING if model_id == XASR else _STREAMING_TAIL_PADDING
        stream.accept_waveform(16000, tail)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        result = recognizer.get_result(stream)
        text = ""
        if isinstance(result, str):
            text = result
        else:
            text = getattr(result, "text", None) or (
                result.get("text", "") if isinstance(result, dict) else str(result)
            )
        text = (text or "").strip()
        # 英文流式 Zipformer (LibriSpeech 训练) 输出全大写, 做大小写后处理
        if text and model_id == ZIPFORMER_EN:
            text = _recase_english(text)
        return text or None

    def _load_lang_background(self, lang_key: str) -> None:
        ok = False
        try:
            ok = self._load_lang(lang_key)
        except Exception as exc:
            logger.warning(f"sherpa-onnx ASR ({lang_key}) 加载失败: {exc}")
            ok = False
        with self._lock:
            if ok:
                self._lang_ready.add(lang_key)
            else:
                self._lang_failed.add(lang_key)
            self._lang_loading.discard(lang_key)
        model_id = self._model_id_for_lang_key(lang_key)
        if ok:
            logger.info(f"sherpa-onnx ASR 已就绪 ({lang_key}={model_id})")
        else:
            logger.warning(f"sherpa-onnx ASR ({lang_key}) 不可用，该语言将无法识别")

    def _load_lang(self, lang_key: str) -> bool:
        try:
            import sherpa_onnx  # noqa: F401
        except ImportError:
            logger.warning("未安装 sherpa-onnx，请执行: pip install sherpa-onnx")
            return False

        model_id = self._model_id_for_lang_key(lang_key)
        info = local_asr_model_info(model_id)
        if info is None:
            logger.warning(f"未知 sherpa-onnx ASR 模型 id: {model_id}")
            return False

        cache_dir = sherpa_cache_dir(model_id)
        if not self._ensure_files(model_id, info, cache_dir):
            return False

        # Files already passed the pinned SHA-256 check; re-downloading cannot help.
        ok, exc = self._init_recognizer(lang_key, info, cache_dir, self._resolve_provider())
        if not ok:
            logger.warning(f"sherpa-onnx Recognizer 初始化失败 ({lang_key}): {exc}")
        return ok

    def _init_recognizer(
        self,
        lang_key: str,
        info: dict[str, Any],
        cache_dir: Path,
        provider: str,
    ) -> tuple[bool, Exception | None]:
        """尝试创建 recognizer。返回 (ok, error)。"""
        try:
            import sherpa_onnx
        except ImportError as exc:
            return False, exc

        # ---- Offline 模型 (SenseVoice) ----
        if info.get("kind") == "sense_voice":
            try:
                files = info["files"]
                recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(cache_dir / files["model"]),
                    tokens=str(cache_dir / files["tokens"]),
                    num_threads=1,
                    use_itn=True,  # 逆文本正则化 (数字/日期)
                    language="auto",  # 自动语言识别
                    provider=provider,
                )
                logger.info(
                    f"sherpa-onnx ASR (offline) provider={provider} kind=sense_voice ({lang_key})"
                )
            except Exception as exc:
                return False, exc
            with self._lock:
                self._recognizers[lang_key] = recognizer
            return True, None

        # ---- 流式模型 (OnlineRecognizer Transducer) ----
        try:
            files = info["files"]
            words = self._hotwords
            if words and "bpe" not in files:
                words = _zipformer_hotwords(words, cache_dir / files["tokens"])
            decoding_method = "modified_beam_search" if words else "greedy_search"
            kwargs: dict[str, Any] = {
                "tokens": str(cache_dir / files["tokens"]),
                "encoder": str(cache_dir / files["encoder"]),
                "decoder": str(cache_dir / files["decoder"]),
                "joiner": str(cache_dir / files["joiner"]),
                "num_threads": 1,
                "sample_rate": 16000,
                "feature_dim": 80,
                "decoding_method": decoding_method,
                "enable_endpoint_detection": False,
                "provider": provider,
            }
            if words:
                # Sherpa reads both files during construction. Do not retain user terms on disk.
                with tempfile.TemporaryDirectory(prefix="soundferry-asr-") as temp:
                    vocab = Path(temp) / "bpe.vocab"
                    if "bpe" in files:
                        # X-ASR uses word-initial pieces (▁上, ▁海), not raw CJK tokens.
                        words = [re.sub(r"([\u3400-\u9fff])", r" \1 ", word) for word in words]
                        words = [" ".join(word.split()) for word in words]
                        _export_bpe_vocab(cache_dir / files["bpe"], vocab)
                        kwargs["modeling_unit"] = "bpe"
                    else:
                        _zipformer_vocab(cache_dir / files["tokens"], vocab)
                        kwargs["modeling_unit"] = "cjkchar+bpe"
                    kwargs["bpe_vocab"] = str(vocab)
                    hotwords = Path(temp) / "hotwords.txt"
                    hotwords.write_text("\n".join(words) + "\n", encoding="utf-8")
                    kwargs["hotwords_file"] = str(hotwords)
                    kwargs["hotwords_score"] = self._hotwords_score
                    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
            else:
                recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)
            logger.info(
                f"sherpa-onnx ASR provider={provider} decoding={decoding_method} "
                f"hotwords={len(words)}/{len(self._hotwords)} ({lang_key})"
            )
        except Exception as exc:
            return False, exc

        with self._lock:
            self._recognizers[lang_key] = recognizer
        return True, None

    def _resolve_provider(self) -> str:
        """根据 preference 返回 sherpa-onnx provider ('cpu' 或 'cuda')."""
        pref = self._device_preference
        if pref == "cpu":
            return "cpu"
        # auto 或 cuda
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if any("CUDA" in p for p in providers):
                return "cuda"
        except Exception:
            pass
        if pref == "cuda":
            logger.warning("用户选择了 CUDA 但 onnxruntime 无 CUDA provider，回退 CPU")
        return "cpu"

    def _ensure_files(self, model_id: str, info: dict[str, Any], cache_dir: Path) -> bool:
        manifest = _manifest(model_id)
        if manifest.ready(cache_dir):
            return True
        if not self._auto_download:
            logger.warning(f"本地 ASR 模型缺失且禁用下载: {cache_dir}")
            return False
        try:
            # Files failing the size/SHA check are replaced one by one; .part files resume.
            manifest.fetch(
                cache_dir,
                label=str(info.get("title") or model_id),
                key=f"asr:{model_id}",
            )
        except Exception as exc:
            logger.warning(f"本地 ASR 模型下载失败（{model_id}）: {exc}")
            return False
        return True
