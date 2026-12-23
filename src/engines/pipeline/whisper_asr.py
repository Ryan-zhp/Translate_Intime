"""本地 ASR via faster-whisper (CTranslate2 加速 Whisper).

faster-whisper 是基于 CTranslate2 的 Whisper 实现, 比原版快 4 倍以上.
- 准确率: Whisper medium 接近 Windows 辅助字幕水平
- 噪声鲁棒: 对 BGM/音效抗干扰, 不会产生 SenseVoice 那样的噪点输出
- 多语言: 中英文准确识别, 不会误识别为韩文等
- int8 量化: CPU 上 5 秒音频约 1-2 秒处理

模型缓存在项目内 resource/asr/whisper/, 按 model_manifests 中固定的文件清单多源下载.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.engines.pipeline.cpu_budget import cpu_budget
from src.engines.pipeline.model_manifests import WHISPER
from src.utils.logger import logger
from src.utils.resource_paths import model_resource_root

_LOG_INTERVAL_SEC = 30.0

# 模型注册表: model_id → whisper 模型大小 + 元信息
# faster-whisper 模型大小: tiny / base / small / medium / large-v3
_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "faster-whisper-large-v3-turbo": {
        "title": "Whisper large-v3 turbo 多语言",
        "whisper_size": "large-v3-turbo",
    },
    "faster-whisper-medium": {
        "title": "Whisper medium 多语言",
        "whisper_size": "medium",
        "download_mb": 1530,
        "ram_mb": 1500,
        "quality": "优秀，接近辅助字幕，噪声鲁棒",
        "note": "★推荐：中英文准确率最高，CPU可跑",
        "recommended": True,
    },
    "faster-whisper-large-v3": {
        "title": "Whisper large-v3 多语言",
        "whisper_size": "large-v3",
        "download_mb": 3090,
        "ram_mb": 3000,
        "quality": "最高准确率",
        "note": "需要 GPU 才能低延迟；CPU 较慢",
        "recommended": False,
    },
}


def whisper_cache_dir(model_id: str) -> Path:
    info = _MODEL_REGISTRY.get(model_id)
    size = info["whisper_size"] if info else "medium"
    return model_resource_root() / "asr" / "whisper" / size


def list_whisper_model_ids() -> list[str]:
    return list(_MODEL_REGISTRY.keys())


def whisper_model_info(model_id: str) -> dict[str, Any] | None:
    return _MODEL_REGISTRY.get((model_id or "").strip())


def _resolve_device(device_preference: str) -> str:
    """auto → CUDA only when CTranslate2 (faster-whisper's runtime) itself sees a GPU."""
    pref = (device_preference or "auto").strip().lower()
    if pref == "cuda":
        return "cuda"
    if pref == "cpu":
        return "cpu"
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count() or 0) > 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _resolve_compute_type(device: str) -> str:
    """CPU → int8, CUDA → int8_float16."""
    if device == "cuda":
        return "int8_float16"
    return "int8"


class FasterWhisperAsr:
    """本地 ASR (faster-whisper) — CTranslate2 加速 Whisper.

    - 异步加载: 首次调用 start() 后台加载模型, warming_up 期间不阻塞
    - 内置 VAD: transcribe 时启用 vad_filter, 自动过滤静音段
    - 噪声鲁棒: Whisper 对 BGM/音效抗干扰, 不产生噪点输出
    - int8 量化: CPU 上 medium 模型 5 秒音频约 1-2 秒处理
    """

    def __init__(
        self,
        *,
        model_id: str = "faster-whisper-medium",
        device_preference: str = "auto",
        hotwords: list[str] | None = None,
    ) -> None:
        self._model_id = (model_id or "faster-whisper-medium").strip().lower()
        info = _MODEL_REGISTRY.get(self._model_id)
        self._whisper_size = info["whisper_size"] if info else "medium"
        self._device_preference = (device_preference or "auto").strip().lower()
        self._started = False
        self._last_err_at = 0.0
        self._lock = threading.Lock()

        # 热词: faster-whisper 通过 initial_prompt 传入, 引导模型识别特定词汇.
        # 不像 sherpa-onnx 那样有 score 权重, 但对专名识别仍有明显提升.
        self._hotwords = [w.strip() for w in (hotwords or []) if w and w.strip()]

        self._model: Any = None
        self._preview_supported = True
        self._loading = False
        self._ready = False
        self._failed = False

    # ---- 公开接口 ----

    @property
    def configured(self) -> bool:
        return self._ready

    @property
    def warming_up(self) -> bool:
        return self._loading and not self._ready

    @property
    def preview_supported(self) -> bool:
        return self._preview_supported

    @property
    def model_id(self) -> str:
        return self._model_id

    def start(self) -> None:
        self._started = True
        self.start_loading()

    def stop(self) -> None:
        self._started = False

    def start_loading(self) -> None:
        """异步加载模型."""
        with self._lock:
            if self._ready or self._failed or self._loading:
                return
            self._loading = True

        logger.info(f"正在加载 faster-whisper ({self._model_id})…")
        thread = threading.Thread(
            target=self._load_background,
            name="whisper-asr-loader",
            daemon=True,
        )
        thread.start()

    def recognize(self, pcm: bytes, *, language: str) -> str | None:
        if not pcm or not self._started:
            return None
        if not self._ready:
            if not self._failed and not self._loading:
                self.start_loading()
            return None
        if self._model is None:
            return None
        try:
            return self._recognize_internal(pcm, language)
        except Exception as exc:
            now = time.time()
            if now - self._last_err_at >= _LOG_INTERVAL_SEC:
                self._last_err_at = now
                logger.warning(f"faster-whisper ASR recognize failed: {exc}")
            return None

    # ---- 内部方法 ----

    def _recognize_internal(self, pcm: bytes, language: str) -> str | None:
        # PCM16 s16le → float32 [-1, 1]
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return None

        # faster-whisper language 参数: "zh" / "en" / None(自动检测)
        lang = (language or "")[:2].lower()
        lang_param = lang if lang in ("zh", "en", "ja", "ko", "fr", "de", "es", "ru") else None

        # 热词通过 initial_prompt 传入, 引导模型识别特定词汇.
        # Whisper 会将 prompt 作为前文上下文, 提升其中词汇的识别概率.
        # 拼成自然语句比纯词列表效果更好 (模拟前文对话上下文).
        initial_prompt: str | None = None
        if self._hotwords:
            # 限制 prompt 长度, 避免过长影响识别 (Whisper prompt 上限 244 token)
            words = self._hotwords[:50]
            initial_prompt = "、".join(words) + "。"

        transcribe_kwargs: dict[str, Any] = {
            "language": lang_param,
            "beam_size": 5,
            "vad_filter": True,
            "vad_parameters": {
                "min_silence_duration_ms": 300,
                "speech_pad_ms": 200,
            },
            # 无语音段返回空, 避免噪点
            "condition_on_previous_text": False,
        }
        if initial_prompt:
            transcribe_kwargs["initial_prompt"] = initial_prompt

        segments, _info = self._model.transcribe(samples, **transcribe_kwargs)
        # segments 是生成器, 需要遍历收集
        texts: list[str] = []
        for seg in segments:
            t = (seg.text or "").strip()
            if t:
                texts.append(t)
        if not texts:
            return None
        return " ".join(texts).strip() or None

    def _load_background(self) -> None:
        ok = False
        try:
            ok = self._load_model()
        except Exception as exc:
            logger.warning(f"faster-whisper ASR 加载失败: {exc}")
            ok = False
        with self._lock:
            if ok:
                self._ready = True
            else:
                self._failed = True
            self._loading = False
        if ok:
            logger.info(f"faster-whisper ASR 已就绪 ({self._model_id})")
        else:
            logger.warning(f"faster-whisper ASR ({self._model_id}) 不可用，识别将无法工作")

    def _load_model(self) -> bool:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            logger.warning("faster-whisper 未安装，请执行: pip install faster-whisper")
            return False

        device = _resolve_device(self._device_preference)
        # Re-decoding partial audio on CPU can occupy the model for several
        # seconds and block a completed utterance. Use the resolved device.
        self._preview_supported = not (device == "cpu" and self._whisper_size == "large-v3-turbo")
        compute_type = _resolve_compute_type(device)
        threads = {"cpu_threads": cpu_budget().asr} if device == "cpu" else {}
        cache_dir = whisper_cache_dir(self._model_id)

        cache_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            f"faster-whisper 加载: size={self._whisper_size} device={device} "
            f"compute={compute_type} cache={cache_dir}"
        )
        local_dir = cache_dir / f"faster-whisper-{self._whisper_size}"
        manifest = WHISPER[self._whisper_size]
        ready = manifest.ready(local_dir)
        if not ready and self._whisper_size != "large-v3-turbo":
            try:
                # Caches made by older versions used faster-whisper's own HF cache layout
                self._model = WhisperModel(
                    self._whisper_size,
                    device=device,
                    compute_type=compute_type,
                    download_root=str(cache_dir),
                    local_files_only=True,
                    **threads,
                )
            except Exception:
                self._model = None
        if self._model is None:
            if not ready:
                info = _MODEL_REGISTRY.get(self._model_id, {})
                manifest.fetch(
                    local_dir,
                    label=str(info.get("title") or self._model_id),
                    key=f"asr:{self._model_id}",
                )
            self._model = WhisperModel(
                str(local_dir),
                device=device,
                compute_type=compute_type,
                local_files_only=True,
                **threads,
            )

        logger.info(
            f"faster-whisper ASR (offline) device={device} compute={compute_type} "
            f"size={self._whisper_size}"
        )
        return True
