"""Economy engine end-to-end with injected mock backends (no network)."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

from src.engines.base import EngineCallbacks
from src.engines.pipeline.asr import UnconfiguredAsr
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.engines.pipeline.model_catalog import SENSEVOICE
from src.engines.pipeline.mt import UnconfiguredMt
from src.engines.pipeline.tts import UnconfiguredTts
from src.models.config import AppConfigModel
from src.models.enums import Direction


def _callbacks():
    return EngineCallbacks(
        on_source_text=MagicMock(),
        on_translated_text=MagicMock(),
        on_audio=MagicMock(),
        on_error=MagicMock(),
        on_status=MagicMock(),
        on_usage=MagicMock(),
        on_engine_status=MagicMock(),
        should_defer_rotate=lambda *_a: False,
    )


class _MockAsr:
    configured = True
    warming_up = False

    def __init__(self, text: str = "hello") -> None:
        self._text = text
        self.started = False
        self.calls: list[tuple[bytes, str]] = []

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def recognize(self, pcm: bytes, *, language: str) -> str | None:
        self.calls.append((pcm, language))
        return self._text


class _MockMt:
    configured = True
    warming_up = False

    def __init__(self, out: str = "你好") -> None:
        self._out = out
        self.started = False
        self.calls: list[str] = []

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def translate(self, text: str, *, source_lang: str, target_lang: str) -> str | None:
        del source_lang, target_lang
        self.calls.append(text)
        # Echo mapping so multi-sentence tests can observe per-sentence calls.
        if isinstance(self._out, dict):
            return self._out.get(text, self._out.get("*", text))
        if self._out == "__echo__":
            return f"T({text})"
        return self._out


class _MockTts:
    configured = True

    def __init__(self, pcm: bytes | None = None) -> None:
        self._pcm = pcm if pcm is not None else (b"\x00\x00" * 160)
        self.started = False
        self.calls: list[str] = []

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.started = False

    def synthesize(self, text: str, *, language: str) -> bytes | None:
        del language
        self.calls.append(text)
        return self._pcm


def _pcm_ms(ms: int) -> bytes:
    return b"\x00\x01" * int(16000 * ms / 1000)


class _MockNllbMt(_MockMt):
    """Stand-in for NllbCt2Mt in e2e (no download)."""

    warming_up = False


class _MockKokoroTts(_MockTts):
    """Stand-in for KokoroOnnxTts in e2e (no download)."""

    warming_up = False


class _BlockingTts(_MockTts):
    warming_up = False

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def synthesize(self, text: str, *, language: str) -> bytes | None:
        self.entered.set()
        self.release.wait(timeout=2.0)
        return super().synthesize(text, language=language)


def _wait_until(predicate, timeout: float = 2.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return
        time.sleep(0.05)


def test_economy_e2e_one_utterance(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("hello world")
    mt = _MockNllbMt("你好世界")
    audio = b"\x01\x00" * 320
    tts = _MockKokoroTts(audio)
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_mt_backend="nllb",
        economy_tts_backend="kokoro",
        economy_utterance_silence_ms=80,
        economy_utterance_min_ms=50,
        economy_utterance_max_ms=5000,
        glossary={"世界": "WORLD"},
    )
    engine = EconomyPipelineEngine(config=config, callbacks=cb, asr=asr, mt=mt, tts=tts)
    assert engine.start_direction(Direction.OUTBOUND, play_voice=True) is True
    engine.send_pcm(Direction.OUTBOUND, _pcm_ms(100))
    time.sleep(0.12)
    _wait_until(lambda: cb.on_audio.called)
    engine.close()

    cb.on_source_text.assert_called()
    src_args = cb.on_source_text.call_args_list[0][0]
    assert src_args[0] == Direction.OUTBOUND
    assert src_args[1] == "hello world"
    assert src_args[2] is False

    cb.on_translated_text.assert_called()
    tr_args = cb.on_translated_text.call_args[0]
    assert tr_args[1] == "你好WORLD"
    assert tr_args[2] is True
    cb.on_audio.assert_called()
    assert cb.on_audio.call_args[0][1] == audio


def test_economy_worker_recognizes_two_consecutive_utterances(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("First sentence.")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_utterance_silence_ms=50,
            economy_utterance_min_ms=50,
        ),
        callbacks=cb,
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    assert engine.start_direction(Direction.OUTBOUND) is True

    engine.send_pcm(Direction.OUTBOUND, _pcm_ms(100))
    _wait_until(lambda: cb.on_translated_text.call_count >= 1)
    asr._text = "Second sentence."
    engine.send_pcm(Direction.OUTBOUND, _pcm_ms(100))
    _wait_until(lambda: cb.on_translated_text.call_count >= 2)
    engine.close()

    translated = [call.args[1] for call in cb.on_translated_text.call_args_list]
    assert translated == ["T(First sentence.)", "T(Second sentence.)"]


def test_economy_multi_sentence_splits_mt_and_tts(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("Hello world. How are you?")
    mt = _MockNllbMt("__echo__")
    tts = _MockKokoroTts(b"\x01\x00" * 160)
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_utterance_silence_ms=80,
        economy_utterance_min_ms=50,
        economy_utterance_max_ms=5000,
    )
    engine = EconomyPipelineEngine(config=config, callbacks=cb, asr=asr, mt=mt, tts=tts)
    assert engine.start_direction(Direction.OUTBOUND, play_voice=True) is True
    engine.send_pcm(Direction.OUTBOUND, _pcm_ms(100))
    time.sleep(0.12)
    _wait_until(lambda: cb.on_audio.call_count >= 2)
    engine.close()

    assert len(mt.calls) == 2
    assert mt.calls[0] == "Hello world."
    assert mt.calls[1] == "How are you?"
    assert len(tts.calls) == 2
    source_calls = [call.args for call in cb.on_source_text.call_args_list]
    translated_calls = [call.args for call in cb.on_translated_text.call_args_list]
    assert source_calls == [
        (Direction.OUTBOUND, "Hello world. How are you?", False),
        (Direction.OUTBOUND, "Hello world.", False),
        (Direction.OUTBOUND, "How are you?", False),
    ]
    assert translated_calls == [
        (Direction.OUTBOUND, "T(Hello world.)", True),
        (Direction.OUTBOUND, "T(How are you?)", True),
    ]
    assert cb.on_audio.call_count == 2


def test_slow_tts_does_not_block_following_asr(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("First sentence.")
    tts = _BlockingTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=tts,
    )
    from src.engines.pipeline.engine import _Job, _PendingText

    engine._translate_stable_text(
        Direction.OUTBOUND,
        _PendingText(
            text="First sentence.",
            source_lang="en",
            target_lang="zh",
            play_voice=True,
            updated_at=time.monotonic(),
            created_at=time.monotonic(),
            pcm=_pcm_ms(100),
            chunk_count=1,
        ),
    )
    assert tts.entered.wait(timeout=1.0)

    asr._text = "Second sentence."
    engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False))

    cb.on_source_text.assert_called_with(Direction.OUTBOUND, "Second sentence.", False)
    tts.release.set()
    engine.close()


def test_sentences_are_requeued_when_mt_starts_loading_mid_batch(tmp_path):
    from src.engines.pipeline.engine import _PendingText

    class _SwitchingMt:
        configured = True
        warming_up = False

        def start(self) -> None: ...

        def stop(self) -> None: ...

        def translate(self, text: str, *, source_lang: str, target_lang: str) -> str | None:
            self.warming_up = True
            return None

    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(""),
        mt=_SwitchingMt(),
        tts=_MockTts(),
    )
    now = time.monotonic()
    engine._translate_stable_text(
        Direction.OUTBOUND,
        _PendingText(
            text="Hello world. How are you?",
            source_lang="en",
            target_lang="zh",
            play_voice=False,
            updated_at=now,
            created_at=now,
            pcm=b"",
            chunk_count=1,
        ),
    )

    assert engine._pending_text[Direction.OUTBOUND].text == "Hello world. How are you?"
    engine.close()


def test_stopped_tts_worker_does_not_emit_late_audio(tmp_path):
    cb = _callbacks()
    tts = _BlockingTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=tts,
    )
    engine._enqueue_tts(Direction.OUTBOUND, "late", "en")
    assert tts.entered.wait(timeout=1.0)

    engine._tts_stop_event.set()
    tts.release.set()
    assert engine._tts_worker is not None
    engine._tts_worker.join(timeout=1.0)

    cb.on_audio.assert_not_called()
    engine.close()


def test_start_direction_false_without_asr(tmp_path):
    cb = _callbacks()
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_asr_backend="dashscope",
    )
    engine = EconomyPipelineEngine(
        config=config,
        callbacks=cb,
        asr=UnconfiguredAsr(),
        mt=UnconfiguredMt(),
        tts=UnconfiguredTts(),
    )
    assert engine.start_direction(Direction.OUTBOUND) is False
    cb.on_error.assert_called()


def test_failed_sentence_is_cleared_without_changing_completed_pair(tmp_path):
    cb = _callbacks()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=_MockAsr("First. Last."),
        mt=_MockMt({"First.": "One.", "Last.": None}),
        tts=_MockTts(),
    )

    from src.engines.pipeline.engine import _Job

    engine._process_job(
        _Job(
            direction=Direction.OUTBOUND,
            pcm=_pcm_ms(100),
            source_lang="en",
            target_lang="zh",
            play_voice=False,
        )
    )
    engine._flush_stable_text(force=True)

    translated_calls = [call.args for call in cb.on_translated_text.call_args_list]
    assert translated_calls == [(Direction.OUTBOUND, "One.", True)]
    source_calls = [call.args for call in cb.on_source_text.call_args_list]
    assert source_calls == [
        (Direction.OUTBOUND, "First. Last.", False),
        (Direction.OUTBOUND, "First.", False),
        (Direction.OUTBOUND, "Last.", False),
        (Direction.OUTBOUND, "", True),
    ]


def test_asr_phrases_are_aggregated_before_translation(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("What I")
    mt = _MockMt("__echo__")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=asr,
        mt=mt,
        tts=_MockTts(),
    )

    from src.engines.pipeline.engine import _Job

    job = _Job(
        direction=Direction.INBOUND,
        pcm=_pcm_ms(100),
        source_lang="en",
        target_lang="zh",
        play_voice=False,
    )
    for phrase in ("What I", "want to tell you", "is a complete story"):
        asr._text = phrase
        engine._process_job(job)

    assert not mt.calls
    partials = [call.args[1] for call in cb.on_source_text.call_args_list]
    assert partials[-1] == "What I want to tell you is a complete story"

    engine._flush_stable_text(force=True)

    assert mt.calls == ["What I want to tell you is a complete story"]
    assert cb.on_translated_text.call_args.args == (
        Direction.INBOUND,
        "T(What I want to tell you is a complete story)",
        True,
    )


def test_overlapping_asr_phrases_are_deduplicated(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )

    text = engine._join_recognized_text(
        "WHAT I WANT TO TELL YOU IS A COMPLETE STORY",
        "A COMPLETE STORY ABOUT LOCAL SPEECH RECOGNITION",
    )

    assert text == ("WHAT I WANT TO TELL YOU IS A COMPLETE STORY ABOUT LOCAL SPEECH RECOGNITION")

    text = engine._join_recognized_text(text, "RECOGNITION SHOULD PRES")
    text = engine._join_recognized_text(text, "PRESERVE FULL SENTENCES")
    assert text.endswith("RECOGNITION SHOULD PRESERVE FULL SENTENCES")


def test_asr_overlap_keeps_new_sentence_punctuation(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )

    text = engine._join_recognized_text("Hello world", "world. How are")
    text = engine._join_recognized_text(text, "How are you?")

    assert text == "Hello world. How are you?"


def test_cjk_asr_phrases_merge_by_character_overlap(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )

    text = engine._join_recognized_text("这是一个", "一个完整句子")
    text = engine._join_recognized_text(text, "完整句子应该一起翻译。")

    assert text == "这是一个完整句子应该一起翻译。"


def test_growing_asr_hypothesis_keeps_latest_punctuation(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )

    assert engine._join_recognized_text("Hello world", "Hello world.") == "Hello world."
    assert engine._join_recognized_text("你好世界", "你好世界。") == "你好世界。"


def test_economy_queue_drops_oldest_when_full(tmp_path):
    cb = _callbacks()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )
    for i in range(engine._lane[Direction.OUTBOUND].jobs.maxsize):
        engine._enqueue(Direction.OUTBOUND, bytes([i]))

    engine._enqueue(Direction.OUTBOUND, b"newest")

    queued = list(engine._lane[Direction.OUTBOUND].jobs.queue)
    assert len(queued) == engine._lane[Direction.OUTBOUND].jobs.maxsize
    assert queued[0].pcm == b"\x01"
    assert queued[-1].pcm == b"newest"


def test_asr_warmup_retains_audio_and_retries_when_ready(tmp_path):
    cb = _callbacks()
    asr = _MockAsr("retained speech")
    asr.configured = False
    asr.warming_up = True
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    job = _Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False)
    engine._process_job(job)

    assert not asr.calls
    assert list(engine._deferred_asr_jobs[Direction.OUTBOUND]) == [job]

    asr.configured = True
    asr.warming_up = False
    engine._retry_deferred_asr_jobs()

    assert len(asr.calls) == 1
    assert Direction.OUTBOUND not in engine._deferred_asr_jobs
    cb.on_source_text.assert_called_with(Direction.OUTBOUND, "retained speech", False)


def test_mt_warmup_retains_pending_text_until_ready(tmp_path):
    cb = _callbacks()
    mt = _MockMt("__echo__")
    mt.configured = False
    mt.warming_up = True
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=_MockAsr("recognized sentence"),
        mt=mt,
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    job = _Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "recognized sentence")
    engine._flush_stable_text(force=True)

    assert Direction.OUTBOUND in engine._pending_text
    assert not mt.calls

    mt.configured = True
    mt.warming_up = False
    engine._flush_stable_text(force=True)

    assert Direction.OUTBOUND not in engine._pending_text
    assert mt.calls == ["recognized sentence"]


def test_loading_models_reports_each_warming_backend(tmp_path):
    asr = _MockAsr()
    mt = _MockMt()
    tts = _MockTts()
    asr.warming_up = True
    mt.warming_up = True
    tts.warming_up = True
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=mt,
        tts=tts,
    )

    assert engine.loading_models == ("本地 ASR", "NLLB 翻译")

    engine._ensure_tts_started()
    assert engine.loading_models == ("本地 ASR", "NLLB 翻译", "Kokoro-82M")


def test_voice_model_only_loads_for_channels_that_speak(tmp_path):
    tts = _MockTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=tts,
    )

    assert engine.start_direction(Direction.INBOUND, play_voice=False) is True
    assert tts.started is False

    assert engine.start_direction(Direction.OUTBOUND, play_voice=True) is True
    assert tts.started is True
    engine.close()


def test_inbound_incomplete_phrase_waits_across_audio_bursts(tmp_path, monkeypatch):
    cb = _callbacks()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_sentence_pause_ms=900,
        ),
        callbacks=cb,
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "This is an incomplete")
    # The next phrase is still being captured: not a sentence end yet.
    engine._buffers[Direction.INBOUND].push(_pcm_ms(500))
    now = 101.5
    engine._flush_stable_text()
    assert not engine._mt.calls

    engine._buffers[Direction.INBOUND].flush()
    engine._buffer_recognized_text(job, "sentence that goes on")
    now = 102.0
    engine._flush_stable_text()
    assert not engine._mt.calls
    now = 103.0
    engine._flush_stable_text()
    assert engine._mt.calls == ["This is an incomplete sentence that goes on"]


def test_continuous_pcm_does_not_postpone_stable_text_translation(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_sentence_pause_ms=900,
        ),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    engine._buffer_recognized_text(
        _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False),
        "Recognition is stable without punctuation",
    )

    # Raw capture is still active, but the ASR hypothesis has not changed.
    now = 102.5
    engine._buffers[Direction.INBOUND].mark_capture_active()
    engine._flush_stable_text()

    assert engine._mt.calls == ["Recognition is stable without punctuation"]


def test_continuous_asr_updates_hit_short_max_wait(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_sentence_pause_ms=900,
            economy_sentence_max_wait_ms=2800,
        ),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "This sentence starts")
    now = 102.0
    engine._buffer_recognized_text(job, "and continues with more context")
    now = 102.9
    engine._flush_stable_text()

    assert engine._mt.calls == ["This sentence starts and continues with more context"]


def test_recent_speech_pcm_postpones_unpunctuated_commit(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_sentence_pause_ms=900,
            economy_sentence_max_wait_ms=2800,
        ),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "This sentence starts")
    now = 102.0
    engine._buffer_recognized_text(job, "and keeps going")
    # Speech PCM arrived just now (between VAD-cut chunks): the speaker has not paused.
    engine._last_pcm_at[Direction.INBOUND] = 102.5
    now = 102.8
    engine._flush_stable_text()
    assert not engine._mt.calls

    now = 103.5
    engine._flush_stable_text()
    assert engine._mt.calls == ["This sentence starts and keeps going"]


def test_punctuated_sentence_commits_without_long_pause(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    engine._buffer_recognized_text(
        _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False), "It is done."
    )
    now = 100.4
    engine._flush_stable_text()
    assert engine._mt.calls == ["It is done."]


def test_old_default_sentence_max_wait_is_migrated() -> None:
    assert AppConfigModel(economy_sentence_max_wait_ms=2800).economy_sentence_max_wait_ms == 7000
    assert AppConfigModel(economy_sentence_max_wait_ms=3600).economy_sentence_max_wait_ms == 3600


def test_short_final_asr_pass_does_not_erase_accumulated_text(tmp_path):
    asr = _MockAsr("only the ending fragment")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    full_text = "This is the complete beginning and only the ending fragment"
    engine._buffer_recognized_text(
        _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False),
        full_text,
    )
    engine._flush_stable_text(force=True)

    assert engine._mt.calls == [full_text]


def test_stopping_direction_keeps_pending_text_for_worker_flush(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    engine._buffer_recognized_text(
        _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False),
        "Translate the final sentence",
    )
    engine.stop_direction(Direction.INBOUND)
    engine._flush_stable_text(force=True)

    assert engine._mt.calls == ["Translate the final sentence"]


def test_stopping_direction_enqueues_unflushed_audio_tail(tmp_path):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_utterance_min_ms=400,
        ),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )
    engine._active.add(Direction.OUTBOUND)
    engine._play_voice[Direction.OUTBOUND] = False
    pcm = _pcm_ms(100)

    engine.send_pcm(Direction.OUTBOUND, pcm)
    assert engine._lane[Direction.OUTBOUND].jobs.empty()
    engine.stop_direction(Direction.OUTBOUND)

    queued = engine._lane[Direction.OUTBOUND].jobs.get_nowait()
    assert queued is not None
    assert queued.pcm == pcm


def test_terminal_punctuation_commits_quickly(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    engine._buffer_recognized_text(
        _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False),
        "This is complete.",
    )
    now = 100.4
    engine._flush_stable_text()
    assert engine._mt.calls == ["This is complete."]


def test_committing_sentence_clears_asr_overlap_before_next_sentence(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr("First sentence."),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    first_pcm = _pcm_ms(100)
    job = _Job(Direction.OUTBOUND, first_pcm, "en", "zh", False, mid_speech=True)
    engine._process_job(job)
    assert engine._asr_audio_tail[Direction.OUTBOUND] == first_pcm

    now = 100.4
    engine._flush_stable_text()

    assert engine._asr_audio_tail[Direction.OUTBOUND] == b""


def test_chunk_cut_at_a_pause_is_not_reheard_by_the_next_one(tmp_path):
    from src.engines.pipeline.engine import _Job

    asr = _MockAsr("")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    engine._process_job(_Job(Direction.INBOUND, _pcm_ms(600), "en", "zh", False))
    assert engine._asr_audio_tail[Direction.INBOUND] == b""


def test_stopping_last_direction_keeps_models_loaded_until_close(tmp_path):
    asr = _MockAsr()
    mt = _MockMt()
    tts = _MockTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=mt,
        tts=tts,
    )

    assert engine.start_direction(Direction.INBOUND, play_voice=True) is True
    engine.stop_direction(Direction.INBOUND)
    assert asr.started is True
    assert mt.started is True
    assert tts.started is True

    engine.close()
    assert asr.started is False
    assert mt.started is False
    assert tts.started is False


def test_single_chunk_sentence_skips_second_asr_pass(tmp_path):
    asr = _MockAsr("Hello there.")
    mt = _MockMt("__echo__")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=mt,
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False))
    engine._flush_stable_text(force=True)

    assert len(asr.calls) == 1
    assert mt.calls == ["Hello there."]


def test_multi_chunk_sentence_runs_final_asr_pass(tmp_path):
    asr = _MockAsr("Hello there")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=asr,
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False))
    asr._text = "my friend."
    engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False))
    asr._text = "Hello there my friend."
    engine._flush_stable_text(force=True)

    assert len(asr.calls) == 3
    stages = engine.inference.profile(Direction.OUTBOUND)["stages"]
    assert stages["whole_asr"]["calls"] == 1 and stages["final_asr"]["calls"] == 2
    assert stages["final_mt"]["calls"] == 1 and stages["final_mt_wait"]["calls"] == 1
    assert engine._mt.calls == ["Hello there my friend."]


def test_cancel_pending_audio_drops_in_flight_and_queued_tts(tmp_path):
    cb = _callbacks()
    tts = _BlockingTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=cb,
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=tts,
    )
    engine._enqueue_tts(Direction.OUTBOUND, "in flight", "en")
    assert tts.entered.wait(timeout=1.0)
    engine._enqueue_tts(Direction.OUTBOUND, "queued", "en")

    engine.cancel_pending_audio(Direction.OUTBOUND)
    tts.release.set()
    _wait_until(lambda: engine._tts_queue.unfinished_tasks == 0)

    cb.on_audio.assert_not_called()
    assert tts.calls == ["in flight"]

    engine._enqueue_tts(Direction.OUTBOUND, "after interrupt", "en")
    _wait_until(lambda: cb.on_audio.called)
    engine.close()

    assert tts.calls == ["in flight", "after interrupt"]


def test_trim_repeated_head_keeps_new_words() -> None:
    from src.engines.pipeline.engine import _trim_repeated_head

    assert _trim_repeated_head("我们先去推中路", "推中路然后打肉山") == "然后打肉山"
    assert _trim_repeated_head("push mid now.", "Mid now, then Roshan") == "then Roshan"
    assert _trim_repeated_head("完全不同", "另一句话") == "另一句话"
    assert _trim_repeated_head("abcd", "abcd") == "abcd"
    assert _trim_repeated_head("push", "pushing mid") == "pushing mid"


def test_independent_repeated_callouts_reach_mt_and_tts(tmp_path, monkeypatch) -> None:
    from src.engines.pipeline.engine import _Job

    mt = _MockMt("Fall back!")
    callbacks = _callbacks()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=callbacks,
        asr=_MockAsr("快撤！"),
        mt=mt,
        tts=_MockTts(),
    )
    enqueue = MagicMock()
    monkeypatch.setattr(engine, "_enqueue_tts", enqueue)
    for ms in (100, 120):
        engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(ms), "zh", "en", True))
        engine._flush_stable_text(force=True)
    assert len(mt.calls) == 2
    assert callbacks.on_translated_text.call_count == 2
    assert enqueue.call_count == 2


def test_each_channel_uses_its_own_asr(tmp_path):
    from src.engines.pipeline.engine import _Job

    mic_asr = _MockAsr("我说的话")
    game_asr = _MockAsr("game line")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr={Direction.OUTBOUND: mic_asr, Direction.INBOUND: game_asr},
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    assert engine.start_direction(Direction.INBOUND)
    assert game_asr.started and not mic_asr.started

    engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(100), "zh", "en", False))
    engine._process_job(_Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False))

    assert [lang for _pcm, lang in mic_asr.calls] == ["zh"]
    assert [lang for _pcm, lang in game_asr.calls] == ["en"]
    engine.close()
    assert not game_asr.started


def test_build_channel_asr_shares_instances_by_model(tmp_path, monkeypatch):
    from src.engines.pipeline import engine as engine_mod

    built: list[str] = []

    def fake_local(_config, _device, model):
        built.append(model)
        return _MockAsr(model)

    monkeypatch.setattr(engine_mod, "_build_local_asr", fake_local)
    base = {"log_dir": str(tmp_path), "economy_asr_backend": "local"}

    split = engine_mod.build_channel_asr(
        AppConfigModel(**base, economy_asr_mic_model="mic-model", economy_asr_game_model="auto")
    )
    assert split[Direction.OUTBOUND] is not split[Direction.INBOUND]
    from src.engines.pipeline.model_catalog import ZIPFORMER_EN, ZIPFORMER_ZH_EN

    assert built == ["mic-model", ZIPFORMER_EN]

    built.clear()
    same = engine_mod.build_channel_asr(
        AppConfigModel(**base, economy_asr_mic_model="auto", economy_asr_game_model="auto")
    )
    assert same[Direction.OUTBOUND] is not same[Direction.INBOUND]
    assert built == [ZIPFORMER_ZH_EN, ZIPFORMER_EN]

    built.clear()
    shared = engine_mod.build_channel_asr(
        AppConfigModel(**base, economy_asr_mic_model=ZIPFORMER_EN, economy_asr_game_model="auto")
    )
    assert shared[Direction.OUTBOUND] is shared[Direction.INBOUND]
    assert built == [ZIPFORMER_EN]

    cloud = engine_mod.build_channel_asr(
        AppConfigModel(log_dir=str(tmp_path), economy_asr_backend="qwen_flash")
    )
    assert cloud[Direction.OUTBOUND] is cloud[Direction.INBOUND]


def test_worker_survives_housekeeping_failure(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=_MockTts(),
    )
    calls = 0

    def flaky(*, directions) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("transcript locked")

    monkeypatch.setattr(engine, "_flush_stable_text", flaky)
    assert engine.start_direction(Direction.INBOUND, play_voice=False) is True

    deadline = time.monotonic() + 3
    while calls < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    engine.close()

    assert calls >= 3


def test_finished_sentences_commit_before_trailing_phrase(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "First we check the settings. Then we push mid before")
    # The speaker is still talking: the trailing phrase must keep waiting.
    engine._last_pcm_at[Direction.INBOUND] = now
    engine._flush_stable_text()

    assert engine._mt.calls == ["First we check the settings."]
    assert engine._pending_text[Direction.INBOUND].text == "Then we push mid before"


def _preview_engine(tmp_path, asr, mt=None, **config):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path), translation_mode="economy", economy_asr_backend="local", **config
        ),
        callbacks=_callbacks(),
        asr=asr,
        mt=mt or _MockMt("__echo__"),
        tts=_MockTts(),
    )
    engine._active.add(Direction.INBOUND)
    engine._buffers[Direction.INBOUND].push(_pcm_ms(1200))
    return engine


def test_new_pending_utterance_reserves_generation_before_old_final(tmp_path):
    from src.engines.pipeline.engine import _Job

    engine = _preview_engine(tmp_path, _MockAsr("stable"))
    published = []
    engine._publish_caption = lambda *args, **kwargs: published.append((args, kwargs))
    engine._whole_recognition = lambda *_args: None
    d = Direction.INBOUND
    job = _Job(d, _pcm_ms(100), "en", "zh", False)
    start = engine._preview_gen[d]

    try:
        engine._buffer_recognized_text(job, "first phrase")
        reserved = engine._preview_gen[d]
        assert reserved == start + 1
        assert published[-1][0][2] == reserved

        engine._buffer_recognized_text(job, "first phrase continues")
        assert engine._preview_gen[d] == reserved

        pending = engine._pending_text.pop(d)
        engine._commit(d, pending)
        assert published[-1][1]["final"] and published[-1][0][2] == reserved
    finally:
        engine.close()


def test_live_preview_shows_partial_without_committing(tmp_path):
    engine = _preview_engine(tmp_path, _MockAsr("we push mid"))
    from src.engines.pipeline.engine import _Job

    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "Okay so")
    engine._callbacks.on_source_text.reset_mock()

    engine._preview_once(Direction.INBOUND)

    engine._callbacks.on_source_text.assert_called_once_with(
        Direction.INBOUND, "Okay so we push mid", False
    )
    engine._callbacks.on_translated_text.assert_called_once_with(
        Direction.INBOUND, "T(Okay so we push mid)", False
    )
    assert engine._pending_text[Direction.INBOUND].text == "Okay so"
    assert engine._buffers[Direction.INBOUND].has_audio
    assert not engine._tts.calls


def test_live_preview_waits_for_new_audio(tmp_path):
    engine = _preview_engine(tmp_path, _MockAsr("hello there"))
    engine._preview_once(Direction.INBOUND)
    engine._preview_state[Direction.INBOUND].at = 0.0
    engine._preview_once(Direction.INBOUND)

    assert len(engine._asr_for(Direction.INBOUND).calls) == 1


def test_live_preview_is_dropped_after_commit(tmp_path):
    class _CommitDuringAsr(_MockAsr):
        def recognize(self, pcm, *, language):
            engine._preview_gen[Direction.INBOUND] += 1
            return super().recognize(pcm, language=language)

    engine = _preview_engine(tmp_path, _CommitDuringAsr("stale text"))
    engine._preview_once(Direction.INBOUND)

    engine._callbacks.on_source_text.assert_not_called()
    engine._callbacks.on_translated_text.assert_not_called()


def test_live_preview_yields_to_busy_worker(tmp_path):
    engine = _preview_engine(tmp_path, _MockAsr("hello"))
    engine._lane[Direction.INBOUND].busy.set()
    engine._preview_once(Direction.INBOUND)

    assert not engine._asr_for(Direction.INBOUND).calls


def test_live_preview_skips_cloud_asr_and_cloud_mt(tmp_path):
    def build(**config):
        return EconomyPipelineEngine(
            config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy", **config),
            callbacks=_callbacks(),
            asr=_MockAsr(),
            mt=_MockMt(),
            tts=_MockTts(),
        )

    assert not build(economy_asr_backend="qwen_flash")._preview_enabled
    assert not build(economy_asr_backend="local", economy_live_preview=False)._preview_enabled
    llm = build(economy_asr_backend="local", economy_mt_backend="llm")
    assert llm._preview_enabled and not llm._preview_mt


def test_chunk_cut_mid_sentence_is_not_a_sentence_end() -> None:
    from src.engines.pipeline.engine import _continue_text, _ends_mid_sentence

    assert _ends_mid_sentence("Despite her ability to.")
    assert _ends_mid_sentence("She's first tied down when.")
    assert _ends_mid_sentence("我们先去检查一下他的。")
    assert not _ends_mid_sentence("She doesn't even try.")
    assert not _ends_mid_sentence("我们先去检查一下。")

    assert _continue_text("Despite her ability to.", "Break free, she doesn't try.") == (
        "Despite her ability to",
        "break free, she doesn't try.",
    )
    assert _continue_text("And when.", "I was young.") == ("And when", "I was young.")
    assert _continue_text("She can't.", "Try.") == ("She can't.", "Try.")


def test_dangling_chunk_joins_next_chunk_instead_of_committing(tmp_path, monkeypatch):
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("__echo__"),
        tts=_MockTts(),
    )
    from src.engines.pipeline.engine import _Job

    now = 100.0
    monkeypatch.setattr("src.engines.pipeline.engine.time.monotonic", lambda: now)
    job = _Job(Direction.INBOUND, _pcm_ms(100), "en", "zh", False)
    engine._buffer_recognized_text(job, "Despite her ability to.")
    engine._last_pcm_at[Direction.INBOUND] = 100.0
    # A punctuated sentence would commit after 0.35 s and an unpunctuated one after
    # a 0.45 s pause; a dangling one waits for the speaker to continue.
    now = 100.8
    engine._flush_stable_text()
    assert not engine._mt.calls

    engine._buffer_recognized_text(job, "Break free, she doesn't even try.")
    now = 101.3
    engine._flush_stable_text()
    assert engine._mt.calls == ["Despite her ability to break free, she doesn't even try."]


def test_long_translation_is_spoken_clause_by_clause() -> None:
    from src.engines.pipeline.engine import _tts_clauses

    assert _tts_clauses("她甚至没有尝试。") == ["她甚至没有尝试。"]
    assert _tts_clauses("尽管她有能力挣脱绳子，她却连试都不试，因为她从小就被拴着。") == [
        "尽管她有能力挣脱绳子，",
        "她却连试都不试，",
        "因为她从小就被拴着。",
    ]
    # A short tail is not spoken on its own.
    assert _tts_clauses("我们现在必须马上去推中路，好吗？") == ["我们现在必须马上去推中路，好吗？"]


def test_first_write_trace_survives_asr_mt_tts_and_player(tmp_path, monkeypatch):
    from src.core.audio_player import AudioPlayer
    from src.core.pipeline import TranslationPipeline

    config = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_utterance_min_ms=50,
        economy_utterance_max_ms=500,
        economy_live_preview=False,
    )
    pipeline = TranslationPipeline(config)
    pipeline._play_outbound_voice = True
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer()
    player._running = True
    pipeline._player = player
    stream = MagicMock(latency=0.0)
    monkeypatch.setattr(player, "_ensure_stream_locked", lambda: stream)
    engine = EconomyPipelineEngine(
        config=config,
        callbacks=pipeline._engine_callbacks(),
        asr=_MockAsr("快撤！"),
        mt=_MockMt("Retreat!"),
        tts=_MockTts(_pcm_ms(150)),
    )
    d = Direction.OUTBOUND
    try:
        engine._active.add(d)
        engine._play_voice[d] = True
        engine.send_pcm(d, _pcm_ms(500))
        engine._process_job(engine._lane[d].jobs.get_nowait())
        engine._flush_stable_text(force=True)
        generation, pcm, written = player._queue.get(timeout=2)
        assert not pipeline.write_metrics.snapshot(d)
        assert player._play_immediate(pcm, generation, written)
        samples = pipeline.write_metrics.snapshot(d)
        assert len(samples) == 1
        trace = samples[0].trace
        assert trace.last_pcm <= trace.translated <= trace.synthesized <= samples[0].written
        assert "Retreat" not in pipeline.write_metrics.summary()
    finally:
        engine.close()
        player.stop()


def test_release_commits_short_repeated_callouts_without_merging(tmp_path):
    from src.core.latency import WriteMetrics

    callbacks = _callbacks()
    callbacks.write_metrics = WriteMetrics()
    asr = _MockAsr("Go")
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=callbacks,
        asr=asr,
        mt=_MockMt("走"),
        tts=_MockTts(),
    )
    direction = Direction.OUTBOUND
    engine._active.add(direction)
    for _ in range(2):
        engine.send_pcm(direction, _pcm_ms(120))
        engine.finish_utterance(direction)
        job = engine._lane[direction].jobs.get_nowait()
        assert job.end_turn and job.last_pcm is not None
        engine._process_job(job)
        engine._lane[direction].jobs.task_done()
    assert callbacks.on_translated_text.call_count == 2
    engine.send_pcm(direction, _pcm_ms(120))
    engine.abort_microphone()
    engine.finish_utterance(direction)
    assert engine._lane[direction].jobs.empty()
    engine.close()


def test_reset_during_inbound_translation_drops_old_result(tmp_path):
    from src.core.latency import WriteMetrics
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    metrics = WriteMetrics()
    engine = _preview_engine(tmp_path, _MockAsr("old"))
    engine._callbacks.write_metrics = metrics
    engine._buffer_recognized_text(_Job(d, _pcm_ms(100), "en", "zh", False), "old")
    engine._translate_sentence = MagicMock(side_effect=lambda *a, **kw: metrics.reset(d) or "旧")
    engine._flush_stable_text(force=True)
    engine._translate_sentence.assert_called_once()
    engine._callbacks.on_translated_text.assert_not_called()


def test_preview_respects_backend_without_disabling_final_inference(tmp_path):
    from src.engines.pipeline.engine import _Job

    class FinalOnly(_MockAsr):
        preview_supported = False

    asr = FinalOnly("Wait for me.")
    engine = _preview_engine(tmp_path, asr)
    engine._preview_once(Direction.INBOUND)
    assert not asr.calls
    engine._process_job(_Job(Direction.INBOUND, _pcm_ms(1200), "en", "zh", False))
    assert len(asr.calls) == 1


def test_warmup_keeps_two_key_releases_before_fresh_speech(tmp_path):
    from src.engines.pipeline.engine import _Job

    asr = _MockAsr("Go!")
    engine = _preview_engine(tmp_path, asr)
    direction = Direction.OUTBOUND
    asr.configured, asr.warming_up = False, True
    for i in (1, 2):
        engine._process_job(_Job(direction, _pcm_ms(i), "en", "zh", False, end_turn=True))
    asr.configured, asr.warming_up = True, False
    # Readiness changed while the worker was waiting on queue.get().
    engine._process_job(_Job(direction, _pcm_ms(3), "en", "zh", False, end_turn=True))
    for _ in range(3):
        engine._retry_deferred_asr_jobs()
    assert [pcm for pcm, _ in asr.calls] == [_pcm_ms(i) for i in (1, 2, 3)]
    assert engine._callbacks.on_translated_text.call_count == 3
    assert not engine._deferred_asr_jobs


def test_preview_skips_mt_if_other_direction_queued_during_asr(tmp_path):
    class _QueueDuringAsr(_MockAsr):
        def recognize(self, pcm, *, language):
            engine._enqueue(Direction.OUTBOUND, _pcm_ms(100), end_turn=True)
            return super().recognize(pcm, language=language)

    mt = _MockMt()
    engine = _preview_engine(tmp_path, _QueueDuringAsr(), mt=mt)
    engine._preview_once(Direction.INBOUND)
    engine._callbacks.on_source_text.assert_called_once()
    assert not mt.calls


def test_other_direction_backlog_does_not_hold_a_finished_pause(tmp_path):
    from src.engines.pipeline.engine import _Job

    engine = _preview_engine(tmp_path, _MockAsr())
    direction = Direction.OUTBOUND
    engine._buffer_recognized_text(_Job(direction, _pcm_ms(100), "en", "zh", False), "go now")
    engine._last_pcm_at[direction] = time.monotonic() - 5
    engine._enqueue(Direction.INBOUND, _pcm_ms(500))
    engine._flush_stable_text()
    engine._callbacks.on_translated_text.assert_called_once()


def test_mt_warmup_does_not_merge_different_key_releases(tmp_path):
    from src.engines.pipeline.engine import _Job

    asr, mt = _MockAsr(), _MockMt("__echo__")
    engine = _preview_engine(tmp_path, asr, mt=mt)
    mt.warming_up = True
    for word in ("Go", "No"):
        asr._text = word
        engine._process_job(
            _Job(Direction.OUTBOUND, _pcm_ms(100), "en", "zh", False, end_turn=True)
        )
    mt.warming_up = False
    engine._flush_stable_text()
    assert len(asr.calls) == 2
    assert mt.calls == ["Go.", "No."]


def test_warmup_is_bounded_per_direction_and_drops_old_sessions(tmp_path):
    from src.core.latency import WriteMetrics
    from src.engines.pipeline.engine import _Job

    incoming, outgoing = _MockAsr(), _MockAsr()
    engine = _preview_engine(tmp_path, {Direction.INBOUND: incoming, Direction.OUTBOUND: outgoing})
    metrics = WriteMetrics()
    engine._callbacks.write_metrics = metrics
    for asr in (incoming, outgoing):
        asr.configured, asr.warming_up = False, True
    for i in range(10):
        engine._process_job(_Job(Direction.INBOUND, _pcm_ms(10 + i), "en", "zh", False))
    for i in (16, 17):
        engine._process_job(_Job(Direction.OUTBOUND, _pcm_ms(1000 * i), "zh", "en", False))
    queued = engine._deferred_asr_jobs
    assert len(queued[Direction.INBOUND]) == 8
    assert len(queued[Direction.OUTBOUND]) == 1
    outgoing.configured, outgoing.warming_up = True, False
    engine._retry_deferred_asr_jobs()
    assert outgoing.calls == [(_pcm_ms(17000), "zh")]
    assert not incoming.calls
    metrics.reset(Direction.INBOUND)
    engine._retry_deferred_asr_jobs()
    assert not queued
    assert not any(lane.busy.is_set() for lane in engine._lanes)


def test_warmup_retains_mid_speech_context_and_waits_for_same_direction(tmp_path):
    from src.engines.pipeline.engine import _Job

    asr = _MockAsr("hold")
    engine = _preview_engine(tmp_path, asr)
    direction = Direction.OUTBOUND
    asr.configured, asr.warming_up = False, True
    for mid in (True, False):
        engine._process_job(_Job(direction, _pcm_ms(60), "en", "zh", False, mid_speech=mid))
    asr.configured, asr.warming_up = True, False
    engine._retry_deferred_asr_jobs()
    engine._last_pcm_at[direction] = time.monotonic() - 5
    engine._flush_stable_text()
    assert not engine._mt.calls
    engine._retry_deferred_asr_jobs()
    assert asr.calls[1][0] == _pcm_ms(120)
    engine._enqueue(direction, _pcm_ms(60))
    engine._flush_stable_text()
    assert not engine._mt.calls


def test_short_game_clip_flushes_after_confirmed_gap_without_next_sentence(tmp_path):
    from unittest.mock import patch

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("Go!"))
    engine._buffers[d].clear()
    with patch("src.engines.pipeline.utterance.time") as clock:
        clock.monotonic.return_value = 10
        engine.send_pcm(d, _pcm_ms(140))
        clock.monotonic.return_value = 10.2
        engine._poll_active_buffers()
        assert engine._lane[d].jobs.empty()
        clock.monotonic.return_value = 10.6
        engine._poll_active_buffers()
        assert engine._lane[d].jobs.get_nowait().pcm == _pcm_ms(140)


def test_preview_does_not_shrink_or_repeat_draft_and_final_can_correct(tmp_path):
    from src.engines.pipeline.engine import _Job

    asr = _MockAsr("hold the bridge")
    engine = _preview_engine(tmp_path, asr)
    d = Direction.INBOUND
    for text in ["hold the bridge", "hold the bridge", "hold the"]:
        asr._text = text
        engine._buffers[d].push(_pcm_ms(2000))
        engine._preview_once(d)
        engine._preview_state[d].at = 0
    assert len(asr.calls) == 3  # Exercise suppression, not the audio growth throttle.
    assert engine._callbacks.on_source_text.call_count == 1
    assert engine._mt.calls == ["hold the bridge"]
    asr._text = "hold"
    engine._process_job(_Job(d, _pcm_ms(100), "en", "zh", False, end_turn=True))
    assert engine._callbacks.on_translated_text.call_args.args[-1] is True
    assert engine._mt.calls[-1] == "hold"


def test_preview_throttles_slow_translation_and_recovers_after_fast_finals(tmp_path):
    from unittest.mock import patch

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("cover me"))
    for _ in range(3):
        engine.inference.recognition(d, 1100, 1000)
    assert not engine.inference.preview_overloaded(Direction.OUTBOUND)
    engine._preview_once(d)
    assert not engine._asr_for(d).calls
    for _ in range(3):
        engine.inference.recognition(d, 50, 1000)
    with patch("src.engines.pipeline.engine.time") as clock:
        clock.monotonic.return_value = 10.0
        clock.perf_counter.side_effect = [1.0, 1.1, 2.25]
        engine._preview_once(d)
        assert engine._preview_state[d].interval == 2.5
        engine._buffers[d].push(_pcm_ms(600))
        clock.monotonic.return_value = 11.1
        engine._preview_once(d)
        assert len(engine._asr_for(d).calls) == 1


def test_caption_timing_uses_first_buffered_pcm_and_matching_preview(tmp_path):
    from unittest.mock import patch

    from src.core.latency import CaptionSample, FirstTranslation, WriteMetrics

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("go now"))
    metrics = WriteMetrics()
    engine._callbacks.write_metrics = metrics
    engine._buffers[d].clear()
    with (
        patch("src.engines.pipeline.utterance.time") as audio_clock,
        patch("src.engines.pipeline.engine.time") as clock,
    ):
        audio_clock.monotonic.return_value = 10.0
        clock.monotonic.return_value = 10.0
        clock.time.return_value = 10.0
        clock.perf_counter.return_value = 1.0
        engine.send_pcm(d, _pcm_ms(850))
        clock.monotonic.return_value = 11.0

        def mt(*args, **kwargs):
            clock.monotonic.return_value += 0.25
            return "走！"

        engine._mt.translate = mt
        engine._preview_once(d)
        assert not metrics.captions(d)
        audio_clock.monotonic.return_value = 11.5
        engine.send_pcm(d, _pcm_ms(250))
        engine.finish_utterance(d)
        clock.monotonic.return_value = 12.0
        engine._process_job(engine._lane[d].jobs.get_nowait())
        assert metrics.captions(d) == (
            CaptionSample(1000, 1250, 2250, True, FirstTranslation(0, 0, 0, 0, 250)),
        )
        assert not metrics.snapshot(d)
        assert "首译 1250" in metrics.summary()
        metrics.reset(d)
        assert not metrics.captions(d)


def test_aborted_mic_drops_inflight_preview(tmp_path):
    class _AbortDuringAsr(_MockAsr):
        def recognize(self, pcm, *, language):
            engine.abort_microphone()
            return super().recognize(pcm, language=language)

    engine = _preview_engine(tmp_path, _AbortDuringAsr("stale"))
    d = Direction.OUTBOUND
    engine._active.add(d)
    engine.send_pcm(d, _pcm_ms(1100))
    engine._preview_once(d)
    engine._callbacks.on_source_text.assert_not_called()
    engine._callbacks.on_translated_text.assert_not_called()
    assert not engine._buffers[d].has_audio


def test_ungated_game_audio_keeps_normal_minimum(tmp_path):
    from unittest.mock import patch

    engine = _preview_engine(tmp_path, _MockAsr(), vad_game_enabled=False)
    d = Direction.INBOUND
    engine._buffers[d].clear()
    with patch("src.engines.pipeline.utterance.time") as clock:
        clock.monotonic.return_value = 2
        engine.send_pcm(d, _pcm_ms(120))
        clock.monotonic.return_value = 3
        engine._poll_active_buffers()
        assert engine._lane[d].jobs.empty() and engine._buffers[d].has_audio


def test_local_terminal_credits_only_confirmed_silence(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr())
    engine._buffers[d].clear()
    job = _Job(d, _pcm_ms(800), "en", "zh", False, last_pcm=10.0)
    engine._last_pcm_at[d] = 10.0
    engine._buffer_recognized_text(job, "Hold here!")
    pending = engine._pending_text[d]
    pending.updated_at = pending.created_at = 10.32

    def complete():
        return engine._sentence_complete(d, pending, 10.36, 0.9)

    assert not engine._sentence_complete(d, pending, 10.34, 0.9)
    assert complete()
    engine._enqueue(Direction.OUTBOUND, _pcm_ms(500))
    assert complete()
    engine.notify_pcm_pending(d)
    assert not complete()
    engine._last_pcm_at[d] = 10.0
    engine._buffers[d].push(_pcm_ms(200))
    assert not complete()
    engine._buffers[d].clear()
    engine._enqueue(d, _pcm_ms(500))
    assert not complete()
    assert engine._sentence_complete(d, pending, 10.7, 0.9)


def test_terminal_does_not_credit_hard_cut_or_unfinished_phrase(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr())
    engine._buffers[d].clear()
    engine._last_pcm_at[d] = 10.0
    for hard_cut, text in [(True, "Hold here!"), (False, "Her ability to.")]:
        job = _Job(d, _pcm_ms(800), "en", "zh", False, last_pcm=10.0, mid_speech=hard_cut)
        engine._buffer_recognized_text(job, text)
        pending = engine._pending_text.pop(d)
        pending.updated_at = pending.created_at = 10.32
        assert not engine._sentence_complete(d, pending, 10.36, 0.9)


def test_sherpa_reuses_only_same_segment_and_reports_real_calls(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("Hold here!")
    asr.reusable_preview = True
    engine = _preview_engine(tmp_path, asr)
    engine._preview_once(d)
    engine.finish_utterance(d)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    assert len(asr.calls) == 1
    assert not engine.inference._asr[d]
    assert engine._callbacks.on_translated_text.call_args.args[-1] is True
    engine.send_pcm(d, _pcm_ms(1200))
    engine.finish_utterance(d)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    assert len(asr.calls) == 2
    assert len(engine.inference._asr[d]) == 1


def test_preview_never_substitutes_for_changed_input_or_session(tmp_path):
    from src.core.latency import WriteMetrics

    d = Direction.INBOUND
    for change in (
        "growth",
        "overlap",
        "session",
        "generation",
        "language",
        "empty",
        "unsupported",
    ):
        asr = _MockAsr("" if change == "empty" else "draft")
        asr.reusable_preview = change != "unsupported"
        engine = _preview_engine(tmp_path, asr)
        metrics = WriteMetrics()
        engine._callbacks.write_metrics = metrics
        engine._preview_once(d)
        if change == "growth":
            engine.send_pcm(d, _pcm_ms(40))
        elif change == "overlap":
            engine._asr_audio_tail[d] = _pcm_ms(200)
        elif change == "session":
            metrics.reset(d)
        elif change == "generation":
            engine._preview_gen[d] += 1
        elif change == "language":
            engine._config.target_language = "ja"
        asr._text = "corrected"
        engine.finish_utterance(d)
        engine._process_job(engine._lane[d].jobs.get_nowait())
        assert len(asr.calls) == 2, change
        assert engine._mt.calls[-1] == "corrected", change


def test_long_preview_requires_growth_without_delaying_final(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("hold")
    engine = _preview_engine(tmp_path, asr)
    engine._buffers[d].push(_pcm_ms(2800))
    engine._preview_once(d)
    engine._preview_state[d].at = 0
    engine._buffers[d].push(_pcm_ms(1000))
    engine._preview_once(d)
    assert len(asr.calls) == 1
    engine._buffers[d].push(_pcm_ms(1000))
    engine._preview_once(d)
    assert len(asr.calls) == 2
    engine._buffers[d].push(_pcm_ms(40))
    engine.finish_utterance(d)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    assert asr.calls[-1][0] == _pcm_ms(6040)


def test_preview_prefers_fresh_segments_then_least_recently_decoded(tmp_path, monkeypatch):
    from src.engines.pipeline.engine import _PreviewState

    engine = _preview_engine(tmp_path, _MockAsr())
    a, b = Direction.INBOUND, Direction.OUTBOUND
    engine._active.add(b)
    seen = []
    ticks = iter([False, False, False, False, True])
    monkeypatch.setattr(engine._stop_event, "wait", lambda _: next(ticks))

    def preview(d):
        seen.append(d)
        if len(seen) == 4:
            engine._preview_state[a] = _PreviewState(generation=0, at=4)
            engine._preview_state[b] = _PreviewState(generation=0, at=2)
        if len(seen) == 6:
            engine._preview_gen[a] += 1

    monkeypatch.setattr(engine, "_preview_once", preview)
    engine._preview_loop(engine._lane[a])
    assert seen == [a, b, a, b, b, a, a, b]


def test_offline_preview_and_final_share_only_successful_nllb_results(tmp_path, monkeypatch):
    from src.engines.pipeline.nllb_mt import NllbCt2Mt
    from src.utils import offline

    monkeypatch.setattr(offline, "_enabled", True)
    for size in (0, 2):
        mt = NllbCt2Mt(auto_download=False)
        translate = MagicMock(side_effect=[None, "走！", "走！"])
        monkeypatch.setattr(mt, "translate", translate)
        engine = _preview_engine(tmp_path, _MockAsr("Go!"), mt=mt, economy_mt_cache_size=size)
        d = Direction.INBOUND
        assert engine._mt.translate("Go!", source_lang="en", target_lang="zh") is None
        engine._preview_once(d)
        engine.finish_utterance(d)
        engine._process_job(engine._lane[d].jobs.get_nowait())
        assert translate.call_count == (2 if size else 3)
        engine._callbacks.on_translated_text.assert_called_with(d, "走！", True)


class _BlockedAsr(_MockAsr):
    def __init__(self):
        super().__init__("Game audio")
        self.entered = threading.Event()
        self.release = threading.Event()

    def recognize(self, pcm, *, language):
        self.entered.set()
        assert self.release.wait(5)
        return super().recognize(pcm, language=language)


def _duplex_engine(tmp_path, game, mic, **options):
    return EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            economy_asr_backend="local",
            economy_mt_backend="nllb",
            **options,
        ),
        callbacks=_callbacks(),
        asr={Direction.INBOUND: game, Direction.OUTBOUND: mic},
        mt=_MockMt("__echo__"),
    )


def test_blocked_game_asr_does_not_delay_mic_preview_or_release(tmp_path):
    game = _BlockedAsr()
    engine = _duplex_engine(tmp_path, game, _MockAsr("Mic audio"))
    preview, final = threading.Event(), threading.Event()
    inbound, outbound = Direction.INBOUND, Direction.OUTBOUND

    def record(direction, text, done):
        if direction == outbound:
            (final if done else preview).set()

    engine._callbacks.on_translated_text.side_effect = record
    try:
        assert engine.start_direction(inbound) and engine.start_direction(outbound)
        engine.send_pcm(inbound, _pcm_ms(400))
        engine.finish_utterance(inbound)
        assert game.entered.wait(1)
        engine.send_pcm(outbound, _pcm_ms(1200))
        assert preview.wait(1)
        engine.finish_utterance(outbound)
        assert final.wait(1)
        assert not game.release.is_set()
    finally:
        game.release.set()
        engine.close()


def test_duplex_fifo_overflow_only_evicts_from_its_own_lane(tmp_path):
    engine = _duplex_engine(tmp_path, _MockAsr(), _MockAsr())
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    engine._enqueue(mic, b"keep")
    for i in range(12):
        engine._enqueue(game, bytes([i]))
    assert [job.pcm for job in engine._lane[game].jobs.queue] == [bytes([i]) for i in range(4, 12)]
    assert [job.pcm for job in engine._lane[mic].jobs.queue] == [b"keep"]
    engine.close()
    assert all(lane.jobs.unfinished_tasks == 0 for lane in engine._lanes)


def test_shared_recognizer_serializes_preview_and_final_across_channels(tmp_path):
    shared = _BlockedAsr()
    engine = _duplex_engine(tmp_path, shared, shared, economy_utterance_silence_ms=2000)
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    try:
        assert engine.start_direction(game) and engine.start_direction(mic)
        lane = engine._lane[game]
        assert lane is engine._lane[mic]
        engine.send_pcm(game, _pcm_ms(900))
        assert shared.entered.wait(2)
        engine.send_pcm(mic, _pcm_ms(200))
        engine.finish_utterance(mic)
        assert lane.busy.wait(1)
        assert lane.decode.locked()
        shared.release.set()
        _wait_until(lambda: not lane.jobs.unfinished_tasks and not engine.pending_translations(mic))
        assert [len(pcm) // 32 for pcm, _ in shared.calls] == [900, 200]
        assert any(
            c.args[0] == mic and c.args[2]
            for c in engine._callbacks.on_translated_text.call_args_list
        )
    finally:
        shared.release.set()
        engine.close()
    assert not lane.worker.is_alive() and not lane.preview.is_alive()


def test_duplex_shared_mt_rechecks_session_after_waiting(tmp_path):
    from src.core.latency import WriteMetrics

    game, mic = Direction.INBOUND, Direction.OUTBOUND
    engine = _duplex_engine(tmp_path, _MockAsr("old"), _MockAsr("mic"), economy_live_preview=False)
    metrics = WriteMetrics()
    engine._callbacks.write_metrics = metrics
    entered, release = threading.Event(), threading.Event()
    calls = []

    def translate(text, **kwargs):
        calls.append(text)
        entered.set()
        assert release.wait(5)
        return text

    engine._mt.translate = translate
    try:
        assert engine.start_direction(mic)
        assert engine._lane[game].worker is None
        assert engine.start_direction(game)
        engine.send_pcm(mic, _pcm_ms(230))
        engine.finish_utterance(mic)
        assert entered.wait(1)
        engine.send_pcm(game, _pcm_ms(300))
        engine.finish_utterance(game)
        assert engine._lane[game].waiting_for_mt.wait(1)
        assert calls == ["mic"]
        metrics.reset(game)
        engine.stop_direction(game)
        assert engine.start_direction(game)
        engine._asr_for(game)._text = "new"
        engine.send_pcm(game, _pcm_ms(150))
        engine.finish_utterance(game)
        release.set()
        _wait_until(lambda: engine._callbacks.on_translated_text.call_count == 2)
        assert calls == ["mic", "new"]
        assert [c.args for c in engine._callbacks.on_translated_text.call_args_list] == [
            (mic, "mic", True),
            (game, "new", True),
        ]
    finally:
        release.set()
        engine.close()


def test_duplex_restart_skips_queued_and_running_old_audio_without_metrics(tmp_path):
    game = _BlockedAsr()
    engine = _duplex_engine(tmp_path, game, _MockAsr(), economy_live_preview=False)
    d = Direction.INBOUND
    try:
        assert engine.start_direction(d)
        engine.send_pcm(d, _pcm_ms(100))
        engine.finish_utterance(d)
        assert game.entered.wait(1)
        engine.send_pcm(d, _pcm_ms(120))
        engine.stop_direction(d)
        assert engine.start_direction(d)
        for size in (140, 160):
            engine.send_pcm(d, _pcm_ms(size))
            engine.finish_utterance(d)
        game.release.set()
        _wait_until(
            lambda: not engine._lane[d].jobs.unfinished_tasks and not engine.pending_translations(d)
        )
        assert [len(pcm) // 32 for pcm, _ in game.calls] == [100, 140, 160]
        assert engine._callbacks.on_translated_text.call_count == 2
        # A draft can be suppressed while the preceding final owns this direction.
        assert 2 <= engine._callbacks.on_source_text.call_count <= 4
        assert all(
            call.args == (d, "Game audio", False)
            for call in engine._callbacks.on_source_text.call_args_list
        )
    finally:
        game.release.set()
        engine.close()


def test_duplex_reset_does_not_relabel_unpolled_audio(tmp_path):
    from src.core.latency import WriteMetrics

    engine = _duplex_engine(tmp_path, _MockAsr(), _MockAsr())
    metrics = WriteMetrics()
    engine._callbacks.write_metrics = metrics
    d = Direction.INBOUND
    engine._active.add(d)
    engine.send_pcm(d, _pcm_ms(900))
    metrics.reset(d)
    engine._preview_once(d)
    engine.send_pcm(d, _pcm_ms(250))
    engine.finish_utterance(d)
    job = engine._lane[d].jobs.get_nowait()
    assert job.pcm == _pcm_ms(250) and job.session == metrics.session(d)
    engine._lane[d].jobs.task_done()
    assert not engine._asr_for(d).calls
    engine.close()


def test_duplex_close_waits_for_native_decode_before_unloading(tmp_path, monkeypatch):
    game = _BlockedAsr()
    engine = _duplex_engine(tmp_path, game, _MockAsr())
    d = Direction.INBOUND
    assert engine.start_direction(d) and engine.start_direction(Direction.OUTBOUND)
    engine.send_pcm(d, _pcm_ms(300))
    engine.finish_utterance(d)
    assert game.entered.wait(1)
    # Simulate the join deadline expiring without spending two seconds in the test.
    worker = engine._lane[d].worker
    join = worker.join
    monkeypatch.setattr(worker, "join", lambda timeout=None: join() if timeout is None else None)
    try:
        engine.close()
        assert game.started and not engine.start_direction(d)
    finally:
        game.release.set()
    _wait_until(lambda: not game.started)
    assert not game.started and not worker.is_alive()
    engine._callbacks.on_source_text.assert_not_called()
    engine._callbacks.on_translated_text.assert_not_called()


def test_slow_finals_keep_first_preview_and_full_release(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("early draft")
    engine = _preview_engine(tmp_path, asr)
    for _ in range(3):
        engine.inference.recognition(d, 650, 1000)
    engine._preview_once(d)
    engine._preview_state[d].at = 0
    engine.send_pcm(d, _pcm_ms(1000))
    engine._preview_once(d)
    assert len(asr.calls) == 1
    asr._text = "full sentence"
    engine.finish_utterance(d)
    jobs = engine._lane[d].jobs
    engine._process_job(jobs.get_nowait())
    jobs.task_done()
    assert asr.calls[-1][0] == _pcm_ms(2200)
    engine._callbacks.on_translated_text.assert_called_with(d, "T(full sentence)", True)
    engine.close()


def test_inflight_preview_is_handed_to_final_only_for_the_same_audio(tmp_path):
    d = Direction.INBOUND
    for change in ("none", "growth", "empty", "cancel"):
        game = _BlockedAsr()
        game.reusable_preview = True
        engine = _preview_engine(tmp_path, game)
        draft = threading.Thread(target=engine._preview_once, args=(d,))
        draft.start()
        try:
            assert game.entered.wait(2)
            if change == "growth":
                engine.send_pcm(d, _pcm_ms(40))
            if change == "empty":
                game._text = "  "
            engine.finish_utterance(d)
            job = engine._lane[d].jobs.get_nowait()
            assert job.preview is not None and job.preview.text is None
            if change == "cancel":
                engine._reset_session(d)
        finally:
            game.release.set()
            draft.join(2)
        assert not draft.is_alive() and not engine._callbacks.on_source_text.called
        game._text = "corrected"
        engine._process_job(job)
        profile = engine.inference.profile(d)
        assert profile["stages"]["first_preview_asr"]["calls"] == 1
        assert profile["reused_previews"] == int(change == "none")
        assert len(game.calls) == (2 if change in ("growth", "empty") else 1)
        if change == "cancel":
            assert not engine._mt.calls
        else:
            assert engine._mt.calls == ["Game audio" if change == "none" else "corrected"]
            assert engine._callbacks.on_translated_text.call_args.args[-1] is True


def test_pause_decode_never_commits_or_replaces_later_audio(tmp_path):
    d = Direction.INBOUND
    for resume in (False, True):
        game = _MockAsr("early")
        game.reusable_preview = game.predecode_on_pause = True
        engine = _duplex_engine(tmp_path, game, _MockAsr())
        engine._active.add(d)
        engine.send_pcm(d, _pcm_ms(900))
        engine._preview_once(d)
        engine.send_pcm(d, _pcm_ms(500))
        state = engine._preview_state[d]
        state.slow_prefix = True
        game._text = "at pause"
        engine._buffers[d].last_push_at = time.monotonic() - 0.16
        engine._preview_once(d)
        assert len(game.calls) == 2 and engine._buffers[d].has_audio
        assert engine._mt.calls == ["early"]
        assert engine._callbacks.on_source_text.call_count == 1
        assert not engine.inference._asr[d]
        if resume:
            engine.send_pcm(d, _pcm_ms(100))
            game._text = "whole sentence"
            engine._buffers[d].last_push_at = time.monotonic() - 0.16
            engine._preview_once(d)
            assert len(game.calls) == 2
        engine.finish_utterance(d)
        engine._process_job(engine._lane[d].jobs.get_nowait())
        assert engine._mt.calls[-1] == ("whole sentence" if resume else "at pause")
        assert len(engine.inference._asr[d]) == 1
        profile = engine.inference.profile(d)
        assert profile["stages"]["pause_asr"]["calls"] == 1
        assert profile["stages"]["final_asr"]["calls"] == int(resume)
        assert profile["reused_previews"] == int(not resume)


def test_slow_cpu_prefix_skips_repeat_before_final_history_exists(tmp_path):
    from unittest.mock import patch

    game = _MockAsr("draft")
    game.reusable_preview = game.predecode_on_pause = True
    engine = _duplex_engine(tmp_path, game, _MockAsr())
    d = Direction.INBOUND
    engine._active.add(d)
    engine.send_pcm(d, _pcm_ms(1000))
    with patch("src.engines.pipeline.engine.time.perf_counter", side_effect=[1, 1.5, 1.6]):
        engine._preview_once(d)
    state = engine._preview_state[d]
    assert state.slow_prefix
    state.at = 0.0
    engine.send_pcm(d, _pcm_ms(1000))
    engine._preview_once(d)
    assert len(game.calls) == 1
    engine.finish_utterance(d)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    assert game.calls[-1][0] == _pcm_ms(2000)
    engine.send_pcm(d, _pcm_ms(1000))
    engine._preview_once(d)
    assert len(game.calls) == 3


def test_pause_decode_yields_to_voice_activity_and_other_finals(tmp_path):
    d, mic = Direction.INBOUND, Direction.OUTBOUND
    game = _MockAsr("draft")
    game.reusable_preview = game.predecode_on_pause = True
    for shared, vad, silence in (
        (True, True, 300),
        (False, False, 300),
        (False, True, 800),
        (False, True, 300),
    ):
        game.calls.clear()
        engine = _duplex_engine(
            tmp_path,
            game,
            game if shared else _MockAsr(),
            vad_game_enabled=vad,
            economy_utterance_silence_ms=silence,
        )
        engine._active.add(d)
        engine.send_pcm(d, _pcm_ms(900))
        engine._preview_once(d)
        engine.send_pcm(d, _pcm_ms(500))
        engine._buffers[d].last_push_at = time.monotonic() - 0.16
        if not shared and vad and silence == 300:
            engine._lane[mic].busy.set()
        engine._preview_once(d)
        engine._lane[mic].busy.clear()
        engine.notify_pcm_pending(d)
        engine._preview_once(d)
        assert len(game.calls) == 1


def test_vad_mic_short_tail_leaves_buffer_once_before_next_sentence(tmp_path):
    from unittest.mock import patch

    d = Direction.OUTBOUND
    engine = _preview_engine(tmp_path, _MockAsr(), vad_enabled=True, mic_mode="continuous")
    engine._active.add(d)
    tail = _pcm_ms(120)
    with patch("src.engines.pipeline.utterance.time") as clock:
        clock.monotonic.return_value = 10
        engine.send_pcm(d, tail)
        clock.monotonic.return_value = 10.25
        engine.notify_pcm_pending(d)
        clock.monotonic.return_value = 10.4
        engine._poll_active_buffers((d,))
        assert engine._buffers[d].has_audio
        clock.monotonic.return_value = 11
        engine._poll_active_buffers((d,))
        assert not engine._buffers[d].has_audio
        jobs = engine._lane[d].jobs
        job = jobs.get_nowait()
        assert job.pcm == tail and job.last_pcm == 10
        engine._poll_active_buffers((d,))
        engine.send_pcm(d, _pcm_ms(500))
        assert jobs.empty() and engine._buffers[d].snapshot() == _pcm_ms(500)


def test_hold_and_unfiltered_mic_keep_minimum_until_explicit_release(tmp_path):
    from unittest.mock import patch

    d = Direction.OUTBOUND
    for mode, enabled in (("hold", True), ("continuous", False), ("direct", True)):
        engine = _preview_engine(tmp_path, _MockAsr(), vad_enabled=enabled, mic_mode=mode)
        engine._active.add(d)
        with patch("src.engines.pipeline.utterance.time") as clock:
            clock.monotonic.return_value = 5
            engine.send_pcm(d, _pcm_ms(120))
            clock.monotonic.return_value = 6
            engine._poll_active_buffers((d,))
            assert engine._lane[d].jobs.empty() and engine._buffers[d].has_audio
            engine.finish_utterance(d)
            assert engine._lane[d].jobs.get_nowait().pcm == _pcm_ms(120)


def test_preview_never_queues_behind_busy_translation(tmp_path):
    engine = _preview_engine(tmp_path, _MockAsr("go now"))
    done = threading.Event()

    def preview():
        engine._preview_once(Direction.INBOUND)
        done.set()

    thread = threading.Thread(target=preview)
    try:
        with engine._mt_lock:
            thread.start()
            assert done.wait(1), "preview waited on another translation"
            engine._callbacks.on_source_text.assert_called_once()
            engine._callbacks.on_translated_text.assert_not_called()
            assert not engine._mt.calls
    finally:
        thread.join(2)
    engine.finish_utterance(Direction.INBOUND)
    engine._process_job(engine._lane[Direction.INBOUND].jobs.get_nowait())
    engine._callbacks.on_translated_text.assert_called_once_with(
        Direction.INBOUND, "T(go now)", True
    )


def test_local_translation_does_not_block_next_decode_or_mispair_captions(tmp_path):
    d = Direction.INBOUND
    game = _MockAsr("first")
    engine = _duplex_engine(tmp_path, game, _MockAsr(), economy_live_preview=False)
    started, release, decoded = threading.Event(), threading.Event(), threading.Event()
    events = []

    def decode(pcm, *, language):
        if not started.is_set():
            return "first"
        decoded.set()
        return "second"

    def translate(text, **kwargs):
        if text == "first":
            started.set()
            assert release.wait(5)
        return f"t:{text}"

    game.recognize = decode
    engine._mt.translate = translate
    engine._callbacks.on_source_text.side_effect = lambda _, text, done: events.append(
        ("source", text)
    )
    engine._callbacks.on_translated_text.side_effect = lambda _, text, done: events.append(
        ("final", text)
    )
    try:
        assert engine.start_direction(d)
        engine.send_pcm(d, _pcm_ms(200))
        engine.finish_utterance(d)
        assert started.wait(1)
        engine.send_pcm(d, _pcm_ms(300))
        engine.finish_utterance(d)
        assert decoded.wait(1), "ASR blocked by previous translation"
        assert ("source", "second") not in events
        release.set()
        _wait_until(lambda: ("final", "t:second") in events)
        assert [events[i - 1][1] for i, e in enumerate(events) if e[0] == "final"] == [
            "first",
            "second",
        ]
        assert [v for k, v in events if k == "final"] == ["t:first", "t:second"]
    finally:
        release.set()
        engine.close()


def test_queued_mt_restart_discards_old_inflight_and_waiting_text(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("old")
    engine = _duplex_engine(tmp_path, asr, _MockAsr(), economy_live_preview=False)
    started, release = threading.Event(), threading.Event()
    calls = []

    def translate(text, **kwargs):
        calls.append(text)
        started.set()
        assert release.wait(4)
        return text

    engine._mt.translate = translate
    try:
        assert engine.start_direction(d)
        for _ in range(2):
            engine.send_pcm(d, _pcm_ms(200))
            engine.finish_utterance(d)
        assert started.wait(1)
        _wait_until(lambda: engine.pending_translations(d) == 2)
        assert engine.pending_translations(d) == 2
        with engine._mt_jobs.mutex:
            assert not engine._mt_jobs.queue[0].pending.pcm
        engine.stop_direction(d)
        assert engine.start_direction(d)
        asr._text = "fresh"
        engine.send_pcm(d, _pcm_ms(200))
        engine.finish_utterance(d)
        release.set()
        _wait_until(lambda: engine._callbacks.on_translated_text.called)
        assert calls == ["old", "fresh"]
        engine._callbacks.on_translated_text.assert_called_once_with(d, "fresh", True)
    finally:
        release.set()
        engine.close()
    assert engine.pending_translations(d) == 0 and not engine._mt_jobs.unfinished_tasks


def test_queued_mt_retries_only_untranslated_suffix_before_later_turn(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("First sentence. Second sentence.")
    engine = _duplex_engine(tmp_path, asr, _MockAsr(), economy_live_preview=False)
    calls = []
    waiting = threading.Event()

    def translate(text, **kwargs):
        calls.append(text)
        if len(calls) == 2:
            engine._mt.warming_up = True
            waiting.set()
            return None
        return text

    engine._mt.translate = translate
    try:
        assert engine.start_direction(d)
        engine.send_pcm(d, _pcm_ms(300))
        engine.finish_utterance(d)
        assert waiting.wait(1)
        asr._text = "Last sentence."
        engine.send_pcm(d, _pcm_ms(300))
        engine.finish_utterance(d)
        _wait_until(lambda: len(asr.calls) == 2)
        assert len(asr.calls) == 2
        engine._mt.warming_up = False
        _wait_until(lambda: engine._callbacks.on_translated_text.call_count == 3)
        assert calls == [
            "First sentence.",
            "Second sentence.",
            "Second sentence.",
            "Last sentence.",
        ]
        assert [c.args[1] for c in engine._callbacks.on_translated_text.call_args_list] == [
            "First sentence.",
            "Second sentence.",
            "Last sentence.",
        ]
    finally:
        engine.close()


def test_close_drains_full_translation_queue_after_native_call_returns(tmp_path, monkeypatch):
    d = Direction.INBOUND
    engine = _duplex_engine(tmp_path, _MockAsr("slow"), _MockAsr(), economy_live_preview=False)
    started, release = threading.Event(), threading.Event()

    def translate(text, **kwargs):
        started.set()
        assert release.wait(5)
        return text

    engine._mt.translate = translate
    try:
        assert engine.start_direction(d)
        for _ in range(6):
            engine.send_pcm(d, _pcm_ms(300))
            engine.finish_utterance(d)
        assert started.wait(1)
        _wait_until(lambda: engine.pending_translations(d) == 6)
        assert engine.pending_translations(d) == 6 and engine._mt_jobs.full()
        worker = engine._mt_worker
        join = worker.join
        monkeypatch.setattr(
            worker, "join", lambda timeout=None: join() if timeout is None else None
        )
        engine.close()
        assert engine._mt.started and not engine.start_direction(d)
    finally:
        release.set()
        engine.close()
    _wait_until(lambda: not engine._mt.started)
    assert not worker.is_alive() and not engine._mt.started
    assert not engine._mt_jobs.unfinished_tasks and engine.pending_translations(d) == 0
    engine._callbacks.on_translated_text.assert_not_called()


def test_busy_mt_retries_first_draft_without_redecoding_or_queuing(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("go now")
    engine = _preview_engine(tmp_path, asr)
    with engine._mt_lock:
        engine._preview_once(d)
    snapshot = engine.inference.profile(d)["preview_events"]
    assert snapshot["first_source"] == snapshot["lock_busy"] == 1
    engine._lane[d].waiting_for_mt.set()
    engine._preview_once(d)
    assert not engine._mt.calls
    engine._lane[d].waiting_for_mt.clear()
    engine._preview_once(d)
    engine._preview_once(d)
    assert snapshot["retry_shown"] == 0
    assert engine.inference.profile(d)["preview_events"]["retry_shown"] == 1
    assert engine._mt.calls == ["go now"]
    assert len(asr.calls) == 1
    engine._callbacks.on_translated_text.assert_called_once_with(d, "T(go now)", False)


def test_skipped_preview_expires_on_commit_and_timeout(tmp_path):
    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("go now"))
    with engine._mt_lock:
        engine._preview_once(d)
    engine._preview_state[d].at -= 5
    engine._preview_once(d)
    assert engine.inference.profile(d)["preview_events"]["retry_expired"] == 1
    assert not engine._mt.calls
    engine.finish_utterance(d)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    engine._preview_once(d)
    assert engine._mt.calls == ["go now"]


def test_retracted_or_restarted_draft_never_retries_old_text(tmp_path):
    d = Direction.INBOUND
    for restart in (False, True):
        asr = _MockAsr("go now")
        engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
        with engine._mt_lock:
            engine._preview_once(d)
        assert engine._preview_state[d].retry is not None
        if restart:
            engine._reset_session(d)
        else:
            engine._lane[d].waiting_for_mt.set()
            engine._preview_state[d].at -= 1.0
            engine._buffers[d].push(_pcm_ms(900))
            asr._text = "go"
            engine._preview_once(d)
            assert len(asr.calls) == 2
            engine._lane[d].waiting_for_mt.clear()
        engine._preview_once(d)
        assert not engine._mt.calls
        assert engine._preview_state[d].retry is None


def test_long_game_turn_checks_whole_sentence_before_merging_next_preview(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    asr = _MockAsr("We need to regroup. Hold the bridge.")
    asr.model_id = SENSEVOICE
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    job = _Job(d, _pcm_ms(6000), "en", "zh", False)
    engine._buffer_recognized_text(job, "We need to")
    engine._buffer_recognized_text(job, "regroup hold the")
    engine._flush_stable_text()
    assert engine._mt.calls == ["We need to regroup.", "Hold the bridge."]
    assert engine.inference.profile(d)["confirmed_boundaries"] == 1
    assert d not in engine._pending_text
    assert engine._buffers[d].snapshot() == _pcm_ms(1200)
    asr._text = "Next callout"
    engine._preview_once(d)
    assert engine._callbacks.on_source_text.call_args.args[1] == "Next callout"
    assert len(asr.calls) == 2


def test_long_game_recheck_keeps_incomplete_text_and_does_not_spin(tmp_path):
    from src.engines.pipeline.engine import _Job

    for result in ("We must protect the person who.", "Oops.", "", "We must protect the person"):
        d = Direction.INBOUND
        asr = _MockAsr(result)
        asr.model_id = SENSEVOICE
        engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
        job = _Job(d, _pcm_ms(6000), "en", "zh", False)
        engine._buffer_recognized_text(job, "We must protect")
        engine._buffer_recognized_text(job, "the person who")
        for _ in range(4):
            engine._flush_stable_text()
        assert len(asr.calls) == 1
        assert engine.inference.profile(d)["boundary_checks"] == 1
        assert engine.inference.profile(d)["confirmed_boundaries"] == 0
        assert not engine._mt.calls
        assert engine._pending_text[d].text == "We must protect the person who"
        engine._flush_stable_text(force=True)
        assert len(asr.calls) == 1
        assert len(engine._mt.calls) == 1


def test_boundary_check_yields_to_jobs_and_skips_other_models_and_hard_cuts(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    asr = _MockAsr("We need to regroup now.")
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    job = _Job(d, _pcm_ms(6000), "en", "zh", False)
    engine._buffer_recognized_text(job, "We need to")
    engine._buffer_recognized_text(job, "regroup with")
    pending = engine._pending_text[d]
    engine._flush_stable_text()
    asr.model_id = SENSEVOICE
    pending.mid_speech = True
    engine._flush_stable_text()
    pending.mid_speech = False
    pending.source_lang = "zh"
    engine._flush_stable_text()
    pending.source_lang = "en"
    engine._enqueue(Direction.OUTBOUND, _pcm_ms(500))
    engine._flush_stable_text()
    assert not asr.calls and not engine._mt.calls
    assert engine.inference.profile(d)["boundary_checks"] == 0


def test_boundary_check_cannot_publish_after_session_reset(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    asr = _MockAsr()
    asr.model_id = SENSEVOICE
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    job = _Job(d, _pcm_ms(6000), "en", "zh", False)
    engine._buffer_recognized_text(job, "We need to")
    engine._buffer_recognized_text(job, "regroup with")
    engine._callbacks.on_source_text.reset_mock()

    def recognize(pcm, *, language):
        engine._reset_session(d)
        return "We need to regroup with friends."

    asr.recognize = recognize
    engine._flush_stable_text()
    assert not engine._lane[d].busy.is_set()
    assert d not in engine._pending_text and not engine._mt.calls
    engine._callbacks.on_source_text.assert_not_called()


def test_new_audio_invalidates_rejected_boundary_pass(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    asr = _MockAsr("We need to regroup with.")
    asr.model_id = SENSEVOICE
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    job = _Job(d, _pcm_ms(6000), "en", "zh", False)
    engine._buffer_recognized_text(job, "We need to")
    engine._buffer_recognized_text(job, "regroup with")
    engine._flush_stable_text()
    assert not engine._mt.calls and len(asr.calls) == 1
    engine._buffer_recognized_text(job, "friends at the bridge")
    asr._text = "We need to regroup with friends at the bridge."
    engine._flush_stable_text(force=True)
    assert len(asr.calls) == 2
    assert engine._mt.calls == [asr._text]


def test_preview_events_separate_final_priority_from_chunk_replacement(tmp_path):
    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("draft"), economy_mt_backend="hymt")
    engine._lane[d].waiting_for_mt.set()
    engine._preview_once(d)
    engine.finish_utterance(d)
    engine._lane[d].waiting_for_mt.clear()
    engine._preview_once(d)
    events = engine.inference.profile(d)["preview_events"]
    assert events["final_priority"] == events["retry_replaced"] == 1
    assert not events["lock_busy"] and not engine._mt.calls
    assert not any(engine.inference.profile(Direction.OUTBOUND)["preview_events"].values())


def test_preview_result_lost_during_mt_is_not_a_retry_success(tmp_path):
    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("draft"), economy_mt_backend="hymt")
    with engine._mt_lock:
        engine._preview_once(d)

    def translate(*args, **kwargs):
        engine.finish_utterance(d)
        return "late translation"

    engine._mt.translate = translate
    engine._preview_once(d)
    events = engine.inference.profile(d)["preview_events"]
    assert events["stale_result"] == 1 and not events["retry_shown"]
    engine._callbacks.on_translated_text.assert_not_called()


def test_hymt_first_draft_can_outlast_slow_final_but_never_competes(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("go now")
    engine = _preview_engine(
        tmp_path, asr, economy_mt_backend="hymt", economy_hymt_model="hy-mt3-1.8b"
    )
    engine._untranslated_retry_s = 3.0
    for _ in range(3):
        engine.inference.translation(d, 2000)
    engine._lane[d].waiting_for_mt.set()
    engine._preview_once(d)
    engine._preview_state[d].at -= 2.0
    engine._buffers[d].push(_pcm_ms(1200))
    engine._preview_once(d)
    assert not engine._mt.calls
    engine._lane[d].waiting_for_mt.clear()
    engine._preview_once(d)
    engine._preview_once(d)
    assert engine._mt.calls == ["go now"] and len(asr.calls) == 1
    assert engine.inference.profile(d)["preview_events"]["retry_shown"] == 1


def test_replay_retry_budget_expires_and_only_applies_before_first_translation(tmp_path):
    d = Direction.INBOUND
    for model, age, already_translated, extended in (
        ("hy-mt3-1.8b", 3.1, False, True),
        ("hy-mt3-1.8b", 2, True, True),
        ("hy-mt3-1.8b", 2, False, False),
        ("hy-mt3-7b", 0, False, False),
    ):
        engine = _preview_engine(
            tmp_path, _MockAsr("draft"), economy_mt_backend="hymt", economy_hymt_model=model
        )
        if extended:
            engine._untranslated_retry_s = 3.0
        with engine._mt_lock:
            engine._preview_once(d)
        state = engine._preview_state[d]
        if already_translated:
            state.retry[1].translation = state.at
        state.at -= age
        engine._preview_once(d)
        assert state.retry is None and not engine._mt.calls


def test_sensevoice_tail_recovery_only_appends_confirmed_words_on_first_game_chunk(tmp_path):
    from src.engines.pipeline.engine import _Job
    from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr

    d = Direction.INBOUND
    asr = SherpaOnnxAsr(model_id=SENSEVOICE, auto_download=False)
    asr.recognize = MagicMock(return_value="We should go to.")
    asr.recheck_quiet_tail = MagicMock(return_value="We should go to cover.")
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    job = _Job(d, _pcm_ms(6000), "en", "zh", False)
    engine._process_job(job)
    assert engine._pending_text[d].text == "We should go to cover."
    assert engine.inference.profile(d)["restored_tails"] == 1
    engine._process_job(job)
    asr.recheck_quiet_tail.assert_called_once_with(job.pcm)
    engine._pending_text.clear()
    for wrong in (
        "We should not go to cover.",
        "We should go to the.",
        "We should go to cover",
        None,
    ):
        asr.recheck_quiet_tail.return_value = wrong
        assert engine._recover_game_tail(job, asr, "We should go to.") == "We should go to."
    asr.recheck_quiet_tail.reset_mock()
    job.mid_speech = True
    engine._process_job(job)
    asr.recheck_quiet_tail.assert_not_called()
    assert engine.inference.profile(d)["restored_tails"] == 1


def test_tail_recheck_cannot_publish_across_sessions(tmp_path):
    from src.engines.pipeline.engine import _Job
    from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr

    d = Direction.INBOUND
    asr = SherpaOnnxAsr(model_id=SENSEVOICE, auto_download=False)
    engine = _preview_engine(tmp_path, asr, economy_mt_backend="nllb")
    asr.recognize = MagicMock(return_value="We should go to.")

    def reset(pcm):
        assert engine._lane[d].decode.locked()
        engine._reset_session(d)
        return "We should go to cover."

    asr.recheck_quiet_tail = reset
    engine._process_job(_Job(d, _pcm_ms(6000), "en", "zh", False))
    assert d not in engine._pending_text and not engine._mt.calls
    assert engine.inference.profile(d)["restored_tails"] == 0
    engine._callbacks.on_source_text.assert_not_called()


def test_disjoint_english_chunks_preserve_negation_and_separate_commands(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    for first, second, expected in [
        ("Do not.", "Notice the signal.", "Do not notice the signal."),
        ("There is no.", "North exit.", "There is no north exit."),
        ("Go", "Good luck.", "Go Good luck."),
        ("Stop!", "Stop moving.", "Stop! Stop moving."),
        ("Turn around", "Turn", "Turn around Turn"),
    ]:
        asr = _MockAsr(first)
        engine = _preview_engine(tmp_path, asr)
        job = _Job(d, _pcm_ms(500), "en", "zh", False)
        engine._process_job(job)
        asr._text = second
        engine._preview_once(d)
        assert engine._callbacks.on_source_text.call_args.args[1] == expected
        engine._process_job(job)
        assert engine._pending_text[d].text == expected
        assert engine._pending_text[d].pcm == job.pcm * 2
        engine._mt.calls.clear()
        asr._text = ""  # No replacement from a whole-utterance pass.
        engine._flush_stable_text(force=True)
        assert " ".join(engine._mt.calls) == expected


def test_hard_cut_still_reconciles_reheard_english_prefix(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    asr = _MockAsr("Protect the north")
    engine = _preview_engine(tmp_path, asr)
    first = _Job(d, _pcm_ms(500), "en", "zh", False, mid_speech=True)
    engine._process_job(first)
    asr._text = "north gate."
    engine._preview_once(d)
    assert engine._callbacks.on_source_text.call_args.args[1] == "Protect the north gate."
    second = _Job(d, _pcm_ms(200), "en", "zh", False)
    engine._process_job(second)
    assert asr.calls[-1][0] == first.pcm + second.pcm
    assert engine._pending_text[d].text == "Protect the north gate."


def test_cumulative_captions_and_cjk_keep_existing_chunk_merger(tmp_path):
    from src.engines.pipeline.engine import LiveCaptionsAsr, _Job

    d = Direction.INBOUND
    live = MagicMock(spec=LiveCaptionsAsr)
    engine = _preview_engine(tmp_path, live)
    job = _Job(d, _pcm_ms(500), "en", "zh", False)
    engine._buffer_recognized_text(job, "Go")
    engine._buffer_recognized_text(job, "Go left.")
    assert engine._pending_text[d].text == "Go left."

    engine = _preview_engine(tmp_path, _MockAsr())
    job = _Job(d, _pcm_ms(500), "zh", "en", False)
    engine._buffer_recognized_text(job, "我们去北门")
    engine._buffer_recognized_text(job, "北门集合。")
    assert engine._pending_text[d].text == "我们去北门集合。"


def test_empty_decode_cancels_split_preview_once_but_not_a_retry(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("Go!")
    engine = _preview_engine(tmp_path, asr)
    engine._preview_once(d)
    engine._poll_buffer(d, engine._buffers[d], end_turn=True)
    job = engine._lane[d].jobs.get_nowait()
    source = engine._callbacks.on_source_text
    source.reset_mock()
    asr._text = "  "
    asr.warming_up = True
    engine._process_job(job)
    source.assert_not_called()
    asr.warming_up = False
    engine._retry_deferred_asr_jobs()
    source.assert_called_once_with(d, "", True)
    engine._withdraw_empty_preview(job)
    source.assert_called_once_with(d, "", True)


def test_empty_job_cannot_cancel_a_newer_preview_in_same_generation(tmp_path):
    d = Direction.INBOUND
    asr = _MockAsr("First")
    engine = _preview_engine(tmp_path, asr)
    engine._preview_once(d)
    engine._poll_buffer(d, engine._buffers[d], end_turn=True)
    job = engine._lane[d].jobs.get_nowait()
    # Same words, same generation, different audio. Comparing text is unsafe.
    engine._buffers[d].push(_pcm_ms(1200))
    engine._preview_once(d)
    source = engine._callbacks.on_source_text
    assert source.call_count == 2
    source.reset_mock()
    asr._text = ""
    engine._process_job(job)
    source.assert_not_called()


def test_no_retraction_for_pending_sentence_or_superseded_generation(tmp_path):
    from src.engines.pipeline.engine import _Job

    d = Direction.INBOUND
    for scenario in ("pending", "commit", "stopped", "stale", "valid"):
        asr = _MockAsr("Go!")
        engine = _preview_engine(tmp_path, asr)
        engine._preview_once(d)
        engine._poll_buffer(d, engine._buffers[d], end_turn=True)
        job = engine._lane[d].jobs.get_nowait()
        if scenario == "pending":
            engine._buffer_recognized_text(_Job(d, _pcm_ms(400), "en", "zh", False), "We need")
        elif scenario == "commit":
            engine._preview_gen[d] += 1
        elif scenario == "stopped":
            engine._active.clear()
        elif scenario == "stale":
            job.session += 1
        asr._text = "Go!" if scenario == "valid" else ""
        source = engine._callbacks.on_source_text
        source.reset_mock()
        engine._process_job(job)
        assert not any(call.args == (d, "", True) for call in source.call_args_list), scenario
        if scenario == "pending":
            assert engine._pending_text[d].text == "We need"
        elif scenario == "valid":
            assert engine._mt.calls[-1] == "Go!"


def test_first_translation_tracks_review_queue_dispatch_and_skips_stale_draft(tmp_path):
    from unittest.mock import patch

    from src.core.latency import CaptionTrace, FirstTranslation, WriteMetrics
    from src.engines.pipeline.engine import _PendingText

    d = Direction.INBOUND
    metrics = WriteMetrics()
    engine = _preview_engine(tmp_path, _MockAsr("wait"))
    engine._callbacks.write_metrics = metrics
    engine._callbacks.on_caption = MagicMock()
    trace = CaptionTrace(10, 11)
    pending = _PendingText("wait", "en", "zh", False, 11, 11, b"", 1, caption=trace)
    with (
        patch("src.engines.pipeline.engine.time", wraps=time) as clock,
        patch.object(engine, "_mt_worker", MagicMock()),
        patch.object(engine, "_whole_recognition") as review,
    ):
        clock.monotonic.return_value = 12

        def recheck(*_):
            clock.monotonic.return_value = 12.25
            return None

        def publish(*_):
            clock.monotonic.return_value = 13.125

        def translate(*_, **__):
            clock.monotonic.return_value = 13.625
            return "等待"

        review.side_effect = recheck
        engine._callbacks.on_caption.side_effect = publish
        engine._mt.translate = translate
        gen = engine._preview_gen[d]
        engine._commit(d, pending)
        assert not engine._emit_preview(
            d, gen, engine._chunk_seq[d], 0, "wait", translated="等", caption=trace, mt_started=11.5
        )
        assert trace.first_mt_started is None
        clock.monotonic.return_value = 13
        engine._run_translation(engine._mt_jobs.get_nowait())
        (sample,) = metrics.captions(d)
        assert not sample.had_translation_preview and sample.translation_ms == 3625
        assert sample.breakdown == FirstTranslation(1000, 250, 750, 125, 500)


def test_serial_first_translation_has_no_fifo_wait(tmp_path):
    from src.core.latency import WriteMetrics

    d = Direction.INBOUND
    engine = _preview_engine(tmp_path, _MockAsr("go now"))
    engine._callbacks.write_metrics = metrics = WriteMetrics()
    engine._poll_buffer(d, engine._buffers[d], end_turn=True)
    engine._process_job(engine._lane[d].jobs.get_nowait())
    (sample,) = metrics.captions(d)
    assert not sample.had_translation_preview
    assert sample.breakdown is not None and sample.breakdown.queue_ms == 0


def test_every_tts_clause_keeps_session_even_without_a_latency_sample(tmp_path, monkeypatch):
    from src.core.pipeline import TranslationPipeline
    from src.engines.pipeline.engine import _PendingText

    config = AppConfigModel(
        log_dir=str(tmp_path), translation_mode="economy", economy_asr_backend="local"
    )
    pipeline = TranslationPipeline(config)
    player = pipeline._player = MagicMock(queued_seconds=0.0)
    pipeline._play_inbound_voice = pipeline._play_outbound_voice = True
    # Defer delivery after the TTS worker has already checked cancellation.
    deliver = pipeline._on_engine_audio
    delayed = MagicMock()
    monkeypatch.setattr(pipeline, "_on_engine_audio", delayed)
    engine = EconomyPipelineEngine(
        config=config,
        callbacks=pipeline._engine_callbacks(),
        asr=_MockAsr(),
        mt=_MockMt("尽管她有能力挣脱绳子，她却连试都不试，因为她从小就被拴着。"),
        tts=_MockTts(),
    )
    try:
        for direction in Direction:
            for last_pcm in (1.0, None):
                delayed.reset_mock()
                player.play.reset_mock()
                session = pipeline.write_metrics.session(direction)
                pending = _PendingText(
                    "Hello!", "en", "zh", True, 1, 1, b"", 1, last_pcm=last_pcm, session=session
                )
                engine._translate_sentences(direction, pending)
                _wait_until(lambda: not engine._tts_queue.unfinished_tasks)
                assert not engine._tts_queue.unfinished_tasks
                calls = delayed.call_args_list
                assert len(calls) == 3
                for c in calls:
                    deliver(*c.args, **c.kwargs)
                assert player.play.call_count == 3
                # Continuations must not generate extra first-write latency samples.
                assert sum("on_first_write" in c.kwargs for c in player.play.call_args_list) == int(
                    last_pcm is not None
                )
                player.play.reset_mock()
                pipeline.write_metrics.reset(direction)
                for c in calls:
                    deliver(*c.args, **c.kwargs)
                player.play.assert_not_called()
    finally:
        engine.close()


def test_reset_during_clause_submission_does_not_relabel_the_tail(tmp_path, monkeypatch):
    from src.core.latency import WriteMetrics
    from src.engines.pipeline.engine import _PendingText

    callbacks = _callbacks()
    metrics = callbacks.write_metrics = WriteMetrics()
    tts = _MockTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(
            log_dir=str(tmp_path), translation_mode="economy", economy_asr_backend="local"
        ),
        callbacks=callbacks,
        asr=_MockAsr(),
        mt=_MockMt("尽管她有能力挣脱绳子，她却连试都不试，因为她从小就被拴着。"),
        tts=tts,
    )
    enqueue = engine._enqueue_tts
    direction = Direction.INBOUND

    def reset_on_first_clause(*args, **kwargs):
        if metrics.session(direction) == 0:
            metrics.reset(direction)
            engine.cancel_pending_audio(direction)
        enqueue(*args, **kwargs)

    try:
        monkeypatch.setattr(engine, "_enqueue_tts", reset_on_first_clause)
        pending = _PendingText("Hello!", "en", "zh", True, 1, 1, b"", 1, session=0)
        engine._translate_sentences(direction, pending)
        _wait_until(lambda: not engine._tts_queue.unfinished_tasks)
        assert not engine._tts_queue.unfinished_tasks
        assert metrics.session(direction) == 1
        assert not tts.calls
        callbacks.on_audio.assert_not_called()
    finally:
        engine.close()


def test_session_reset_drops_inflight_and_waiting_clauses_only_for_that_direction(tmp_path):
    from src.core.latency import WriteMetrics

    callbacks = _callbacks()
    metrics = callbacks.write_metrics = WriteMetrics()
    callbacks.on_session_audio = MagicMock()
    tts = _BlockingTts()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(log_dir=str(tmp_path), translation_mode="economy"),
        callbacks=callbacks,
        asr=_MockAsr(),
        mt=_MockMt(),
        tts=tts,
    )
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    try:
        engine._enqueue_tts(game, "first", "zh", session=0)
        assert tts.entered.wait(timeout=1)
        engine._enqueue_tts(mic, "other", "en", session=0)
        engine._enqueue_tts(game, "tail", "zh", session=0)
        metrics.reset(game)  # No explicit cancel or worker restart.
        engine._enqueue_tts(game, "new", "zh", session=1)
        tts.release.set()
        _wait_until(lambda: not engine._tts_queue.unfinished_tasks)
        assert not engine._tts_queue.unfinished_tasks
        assert tts.calls == ["first", "other", "new"]
        assert [c.args for c in callbacks.on_session_audio.call_args_list] == [
            (mic, tts._pcm, 0),
            (game, tts._pcm, 1),
        ]
        callbacks.on_audio.assert_not_called()
    finally:
        tts.release.set()
        engine.close()
