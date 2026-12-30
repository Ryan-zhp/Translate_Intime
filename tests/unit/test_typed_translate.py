"""Tests for typed translation's in-memory TTS path."""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.core.chat_text import detect_language, expand_chat, resolve_languages
from src.core.typed_translate import (
    TypedSession,
    run_async,
    synthesize_edge_tts,
    translate_and_synthesize,
    translate_text,
)
from src.models.config import AppConfigModel


@pytest.mark.asyncio
async def test_edge_tts_returns_in_memory_audio(monkeypatch) -> None:
    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            assert text == "hello"
            assert voice

        async def stream(self):
            yield {"type": "WordBoundary", "data": b"ignored"}
            yield {"type": "audio", "data": b"first"}
            yield {"type": "audio", "data": b"second"}

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=FakeCommunicate))

    audio = await synthesize_edge_tts("hello", "en")

    assert audio == b"firstsecond"


@pytest.mark.asyncio
async def test_edge_tts_rejects_empty_audio(monkeypatch) -> None:
    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            del text, voice

        async def stream(self):
            yield {"type": "metadata", "data": b""}

    monkeypatch.setitem(sys.modules, "edge_tts", SimpleNamespace(Communicate=FakeCommunicate))

    with pytest.raises(RuntimeError, match="未返回音频"):
        await synthesize_edge_tts("hello", "en")


def test_run_async_rejects_running_event_loop_without_leaking_coroutine() -> None:
    async def sample() -> int:
        return 1

    async def caller() -> None:
        with pytest.raises(RuntimeError, match="running event loop"):
            run_async(sample())

    asyncio.run(caller())


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("@player thk", "en"),
        ("谢谢 GG", "zh"),
        ("助けて", "ja"),
        ("감사합니다", "ko"),
        ("спасибо", "ru"),
        ("@user https://example.org/u 123 😅", None),
    ],
)
def test_detect_chat_language(text, code) -> None:
    assert detect_language(text) == code


def test_auto_direction_uses_saved_language_pair_and_respects_manual_selection() -> None:
    pair = {"home": "zh", "game": "ja"}
    assert resolve_languages("推中", "auto", "auto", **pair) == ("zh", "ja")
    assert resolve_languages("thk", "auto", "auto", **pair) == ("en", "zh")
    assert resolve_languages("thk", "auto", "ko", **pair) == ("en", "ko")
    assert resolve_languages("123", "ja", "auto", **pair) == ("ja", "zh")
    with pytest.raises(ValueError, match="手动"):
        resolve_languages("123", "auto", "auto", **pair)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("thk", "谢谢"),
        ("U", "你"),
        ("ThK, u!", "谢谢你！"),
        ("thk，u", "谢谢你"),
        ("thx u", "谢谢你"),
        ("r u ok?", "你还好吗？"),
        ("can u cover me pls?", "能掩护一下我吗？"),
        ("请掩护我！", "Please cover me!"),
        ("gg  wp", "这局打得漂亮"),
        ("omw", "马上到"),
        ("BRB", "马上回来"),
        ("  ", ""),
    ],
)
async def test_short_chat_never_starts_a_model_or_remote_service(monkeypatch, text, expected):
    factory = Mock(side_effect=AssertionError("unexpected MT"))
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    session = TypedSession(AppConfigModel(economy_mt_backend="mymemory"))
    assert await translate_text(text, "auto", "auto", session=session) == expected
    factory.assert_not_called()


def test_expansion_protects_handles_links_and_identifiers() -> None:
    literal = "Ubuntu thking @u #thk u.exe https://example.org/u a-u u_one `thk u`"
    assert expand_chat(literal + " can u help pls?") == literal + " can you help please?"
    assert expand_chat("thk u for ur help") == "thank you for ur help"
    assert expand_chat("ur team is here, ur ready?") == "your team is here, you are ready?"
    assert expand_chat("where r u now?") == "where are you now?"


async def test_saved_backend_warms_up_and_reuses_game_vocabulary(monkeypatch) -> None:
    mt = Mock(warming_up=True)
    mt.translate.side_effect = [None, "去找 ZXQ0", "ありがとう"]
    factory = Mock(return_value=mt)
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    cfg = AppConfigModel(game_vocabulary="DOTA2", economy_mt_backend="hymt")
    session = TypedSession(cfg)
    cfg.economy_mt_backend = "nllb"
    assert await session.translate("Radiant", "en", "zh") == "天辉"
    factory.assert_not_called()
    assert await session.translate("can u find Roshan?", "en", "zh") == "去找 肉山"
    mt.translate.assert_called_with("can you find ZXQ0?", source_lang="en", target_lang="zh")
    assert await translate_text("thk", "auto", "ja", session=session) == "ありがとう"
    mt.translate.assert_called_with("thanks", source_lang="en", target_lang="ja")
    assert factory.call_args.args[0].economy_mt_backend == "hymt"
    factory.assert_called_once()
    mt.start.assert_called_once()
    session.close()
    session.close()
    mt.stop.assert_called_once()


async def test_custom_terms_win_over_chat_and_damaged_markers_are_rejected(monkeypatch):
    mt = Mock(warming_up=False)
    mt.translate.side_effect = ["谢谢ZXQ0", "标记丢失", "ZXQ0 ZXQ0", "原样ZXQ0，ZXQ1"]
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", lambda cfg, **kwargs: mt)
    session = TypedSession(AppConfigModel(glossary={"u": "您", "gg": "好局"}))
    assert await session.translate("gg!", "en", "zh") == "好局!"
    assert await session.translate("thk u", "en", "zh") == "谢谢您"
    mt.translate.assert_called_once_with("thanks ZXQ0", source_lang="en", target_lang="zh")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="术语"):
            await session.translate("thk u", "en", "zh")
    assert await session.translate("ZXQ0 u", "en", "zh") == "原样ZXQ0，您"
    session.close()


async def test_optional_speech_preserves_translation_on_failure_and_offline(monkeypatch):
    voice = AsyncMock(side_effect=RuntimeError("speech service unavailable"))
    monkeypatch.setattr("src.core.typed_translate.synthesize_edge_tts", voice)
    options = {"source": "auto", "target": "auto", "session": TypedSession(AppConfigModel())}
    assert await translate_and_synthesize("thk", speak=False, **options) == ("谢谢", None)
    voice.assert_not_awaited()
    assert await translate_and_synthesize("thk", **options) == ("谢谢", None)
    voice.assert_awaited_once_with("谢谢", "zh")
    monkeypatch.setattr("src.utils.offline.enabled", lambda: True)
    assert await translate_and_synthesize("thk", **options) == ("谢谢", None)
    voice.assert_awaited_once()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("我真的服了", "I'm so done"),
        ("我也是服了啊！", "I'm so done!"),
        ("服了……", "I'm so done……"),
        ("我真的是服了，这都能输？", "I'm so done. How did we lose that?"),
        ("又掉线了，我真的服了。", "Disconnected again. I'm so done."),
        ("怎么又是我，服了", "Why me again? I'm so done"),
        ("这波操作太强了，我真的服了！", "What a play. Respect!"),
        ("我服了，你也太强了", "Respect. You're insanely good"),
        ("我的锅", "My bad"),
        ("这波我的", "That one's on me"),
        ("我真无语了", "I have no words"),
        ("别送了！", "Stop feeding!"),
        ("这波我没打好，下次我来开团", "I messed up that fight. I'll engage next time"),
    ],
)
async def test_chinese_chat_uses_whole_message_and_tone(monkeypatch, text, expected):
    factory = Mock(side_effect=AssertionError("no MT for known chat"))
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    session = TypedSession(AppConfigModel(game_vocabulary="DOTA2"))
    assert await translate_text(text, "auto", "auto", session=session) == expected
    factory.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "我真的服了你的技术",
        "我服了药才睡觉",
        "我不服了",
        "他终于说服了我",
        "我克服了困难",
        "我的锅放在厨房",
        "他说“我真的服了”",
        "我服了，后面还有一整句",
        "你真厉害，我服了，不过下一局再说",
        "我服了\n又掉线了",
    ],
)
async def test_chinese_chat_passes_uncertain_or_literal_text_to_mt(monkeypatch, text):
    mt = Mock(warming_up=False)
    mt.translate.return_value = "model result"
    factory = Mock(return_value=mt)
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    session = TypedSession(AppConfigModel())
    assert await session.translate(text, "zh", "en") == "model result"
    mt.translate.assert_called_once_with(text, source_lang="zh", target_lang="en")
    factory.assert_called_once_with(session.config, typed_chat=True)
    session.close()


async def test_clarify_only_isolated_complaints_in_chinese_to_english(monkeypatch):
    mt = Mock(warming_up=False)
    mt.translate.return_value = "model result"
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", Mock(return_value=mt))
    session = TypedSession(AppConfigModel())
    for text, clarified in [
        ("我真的服了，这匹配机制真有问题！", "我受够了，这匹配机制真有问题！"),
        ("我的游戏老是闪退，我服了", "我的游戏老是闪退，我受够了"),
    ]:
        await session.translate(text, "zh", "en")
        mt.translate.assert_called_with(clarified, source_lang="zh", target_lang="en")
        await session.translate(text, "zh", "ja")
        mt.translate.assert_called_with(text, source_lang="zh", target_lang="ja")
    await session.translate("我真的服了", "zh", "ko")
    mt.translate.assert_called_with("我真的服了", source_lang="zh", target_lang="ko")
    session.close()


async def test_personal_tone_override_beats_chat_rules(monkeypatch):
    mt = Mock(warming_up=False)
    mt.translate.return_value = "__G0__ again"
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", Mock(return_value=mt))
    session = TypedSession(AppConfigModel(glossary={"我真的服了": "I'm impressed"}))
    assert await session.translate("我真的服了", "zh", "en") == "I'm impressed"
    assert await session.translate("我真的服了，又掉线了", "zh", "en") == "I'm impressed again"
    mt.translate.assert_called_once_with("__G0__，又掉线了", source_lang="zh", target_lang="en")
    session.close()


@pytest.mark.parametrize("style", ["natural", "standard"])
async def test_saved_translation_beats_rules_terms_and_mt_only_for_whole_pair(monkeypatch, style):
    mt = Mock(warming_up=False)
    mt.translate.return_value = "model result"
    factory = Mock(return_value=mt)
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", factory)
    cfg = AppConfigModel(
        glossary={"我真的服了": "I'm impressed"},
        typed_preferences={
            "style": style,
            "saved": [
                {
                    "source": "zh",
                    "target": "en",
                    "original": "我真的服了",
                    "translation": "I can't even.",
                },
                {"source": "en", "target": "zh", "original": "thk u", "translation": "谢啦"},
            ],
        },
    )
    session = TypedSession(cfg)
    assert await session.translate(" 我真的服了！！", "zh", "en") == "I can't even."
    assert await session.translate("thk   u.", "en", "zh") == "谢啦"
    factory.assert_not_called()
    prefs = cfg.typed_preferences
    assert prefs.lookup("en", "zh", "thk u?") is None
    assert prefs.lookup("en", "zh", "Thk u") is None
    assert prefs.lookup("zh", "en", "thk u") is None
    assert prefs.lookup("zh", "en", "我真的服了你的技术") is None
    assert await session.translate("thk u", "en", "ja") == "model result"
    session.close()


async def test_standard_style_passes_original_to_backend_but_keeps_terms(monkeypatch):
    mt = Mock(warming_up=False)
    mt.translate.return_value = "model result"
    monkeypatch.setattr("src.engines.pipeline.engine.build_economy_mt", Mock(return_value=mt))
    session = TypedSession(
        AppConfigModel(glossary={"custom": "自定义"}, typed_preferences={"style": "standard"})
    )
    assert await session.translate("custom", "en", "zh") == "自定义"
    mt.translate.assert_not_called()
    for text, source, target in [
        ("我真的服了", "zh", "en"),
        ("can u help?", "en", "zh"),
        ("thk u", "en", "zh"),
    ]:
        assert await session.translate(text, source, target) == "model result"
        mt.translate.assert_called_with(text, source_lang=source, target_lang=target)
    session.close()
