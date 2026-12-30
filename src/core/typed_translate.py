"""Typed text → translate → synthesize (edge-tts mp3). Playback is left to the UI."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

from src.core.chat_text import direct_chat_translation, expand_chat, resolve_languages
from src.core.zh_chat import clarify_reaction
from src.engines.pipeline.glossary import DamagedTermsError, Glossary
from src.engines.pipeline.mt import MtBackend
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.hotword_files import channel_corpus
from src.utils.logger import logger

_EDGE_VOICES = {
    "zh": "zh-CN-XiaoxiaoNeural",
    "en": "en-US-JennyNeural",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
    "ru": "ru-RU-SvetlanaNeural",
}


class TypedSession:
    """A single panel worker owns the lazy backend. Never run inference on Qt."""

    def __init__(self, config: AppConfigModel) -> None:
        self.config = config.model_copy(deep=True)
        self._mt: MtBackend | None = None

    def close(self) -> None:
        mt, self._mt = self._mt, None
        if mt is not None:
            mt.stop()

    async def translate(self, text: str, source: str, target: str) -> str:
        text = text.strip()
        if not text or source == target:
            return text
        preferences = self.config.typed_preferences
        if saved := preferences.lookup(source, target, text):
            return saved
        natural = preferences.style == "natural"
        _, terms = channel_corpus(self.config, source, target)
        glossary = Glossary(terms)
        if direct := glossary.whole_translation(text):
            return direct
        # A complete idiom beats incidental game substrings (e.g. 线=Lane in 掉线).
        # Personal entries, even inside a longer idiom, always take precedence.
        if natural and (direct := direct_chat_translation(text, source, target)):
            protected = Glossary(self.config.glossary) if source == "zh" else glossary
            if not protected.contains_term(text):
                return direct
        if natural and source == "zh" and target == "en" and not glossary.contains_term(text):
            text = clarify_reaction(text)
        if self._mt is None:
            from src.engines.pipeline.engine import build_economy_mt

            mt = build_economy_mt(self.config, typed_chat=True)
            try:
                mt.start()
            except Exception:
                mt.stop()
                raise
            self._mt = mt
        while True:
            try:
                result = glossary.translate(
                    self._mt,
                    text,
                    source_lang=source,
                    target_lang=target,
                    prepare_chat=expand_chat if natural and source == "en" else None,
                )
            except DamagedTermsError as exc:
                raise RuntimeError("译文未保留指定术语，请检查词表。") from exc
            if result:
                return result
            if not getattr(self._mt, "warming_up", False):
                raise RuntimeError("翻译引擎未返回结果，请检查模型或服务配置。")
            await asyncio.sleep(0.15)


async def translate_text(
    text: str, source: str, target: str, *, session: TypedSession | None = None
) -> str:
    """Use a saved settings snapshot, or the legacy online service for standalone calls."""
    if not text.strip():
        return ""
    owned = session is None
    if session is None:
        session = TypedSession(AppConfigModel(economy_mt_backend="mymemory"))
    try:
        if "auto" in (source, target):
            source, target = resolve_languages(
                text,
                source,
                target,
                home=session.config.source_language,
                game=session.config.target_language,
            )
        async with asyncio.timeout(120):
            return await session.translate(text, source, target)
    finally:
        if owned:
            session.close()


async def synthesize_edge_tts(text: str, language: str) -> bytes:
    """Synthesize speech with edge-tts and keep the MP3 entirely in memory."""
    offline.require_online("在线朗读")
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError("未安装 edge-tts，请执行: pip install edge-tts") from exc

    voice = _EDGE_VOICES.get(language, _EDGE_VOICES["en"])
    communicate = edge_tts.Communicate(text, voice)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio.extend(chunk.get("data", b""))
    if not audio:
        raise RuntimeError("Edge TTS 未返回音频数据")
    return bytes(audio)


async def translate_and_synthesize(
    text: str,
    *,
    source: str,
    target: str,
    session: TypedSession | None = None,
    speak: bool = True,
) -> tuple[str, bytes | None]:
    """Speech is optional: an unavailable voice must not discard the translation."""
    if not text.strip():
        return "", None
    config = session.config if session else AppConfigModel()
    source, target = resolve_languages(
        text, source, target, home=config.source_language, game=config.target_language
    )
    translated = await translate_text(text, source, target, session=session)
    if not translated or not speak or offline.enabled():
        return translated, None
    try:
        async with asyncio.timeout(20):
            return translated, await synthesize_edge_tts(translated, target)
    except Exception as exc:
        logger.warning(f"在线朗读不可用: {type(exc).__name__}")
        return translated, None


def run_async[T](coro: Coroutine[Any, Any, T]) -> T:
    """Run coroutine from sync Qt code."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # Already inside a loop — run in a fresh loop via asyncio.run is unsafe;
    # callers should offload to a worker thread that calls asyncio.run.
    coro.close()
    raise RuntimeError("run_async cannot be called from a thread with a running event loop")
