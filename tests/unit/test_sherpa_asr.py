"""Regression tests for local sherpa/SenseVoice recognition."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr


class _OfflineStream:
    def __init__(self) -> None:
        self.result = SimpleNamespace(text="continuous speech")
        self.samples: np.ndarray | None = None

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        assert sample_rate == 16000
        self.samples = samples


class _OfflineRecognizer:
    def __init__(self) -> None:
        self.decode_count = 0

    def create_stream(self) -> _OfflineStream:
        return _OfflineStream()

    def decode_stream(self, stream: _OfflineStream) -> None:
        assert stream.samples is not None
        self.decode_count += 1


def test_sensevoice_decodes_each_vad_gated_utterance_without_quiet_windows() -> None:
    asr = SherpaOnnxAsr.__new__(SherpaOnnxAsr)
    asr._model_id = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    recognizer = _OfflineRecognizer()
    # Upstream VAD commonly produces a steady voiced signal with no quiet gaps.
    pcm = np.full(16000 * 3, 4000, dtype=np.int16).tobytes()

    first = asr._recognize_with(recognizer, pcm, "en")
    second = asr._recognize_with(recognizer, pcm, "en")

    assert first == "continuous speech"
    assert second == "continuous speech"
    assert recognizer.decode_count == 2


class _OnlineStream:
    def __init__(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.finished_after: int | None = None

    def accept_waveform(self, sample_rate: int, samples: np.ndarray) -> None:
        assert sample_rate == 16000
        assert self.finished_after is None
        self.chunks.append(samples)

    def input_finished(self) -> None:
        self.finished_after = len(self.chunks)


class _OnlineRecognizer:
    def __init__(self) -> None:
        self.stream = _OnlineStream()

    def create_stream(self) -> _OnlineStream:
        return self.stream

    def is_ready(self, _stream: _OnlineStream) -> bool:
        return False

    def get_result(self, _stream: _OnlineStream) -> str:
        return "THE MOST BEAUTIFUL"


def test_streaming_decode_pads_silence_before_finishing_input() -> None:
    asr = SherpaOnnxAsr.__new__(SherpaOnnxAsr)
    asr._model_id = "auto"
    recognizer = _OnlineRecognizer()
    pcm = np.full(16000, 4000, dtype=np.int16).tobytes()

    text = asr._recognize_with(recognizer, pcm, "en")

    stream = recognizer.stream
    assert text == "The most beautiful"
    assert stream.finished_after == 2
    tail = stream.chunks[-1]
    assert tail.size >= int(0.5 * 16000)
    assert not np.any(tail)


def test_short_noise_words_are_dropped_but_standalone_questions_kept() -> None:
    from src.engines.pipeline.sherpa_asr import _is_meaningless_output

    for noise in (".", "F.", "No.", "The.", "Yeah."):
        assert _is_meaningless_output(noise), noise
    for real in ("Why?", "Why.", "What?", "Wait!", "gg", "She can't.", "你好"):
        assert not _is_meaningless_output(real), real


def test_resolved_english_channel_loads_one_model_and_still_recases_text():
    from src.engines.pipeline.engine import build_channel_asr
    from src.engines.pipeline.model_catalog import ZIPFORMER_EN
    from src.models.config import AppConfigModel
    from src.models.enums import Direction

    cfg = AppConfigModel(
        economy_asr_backend="local", target_language="en", economy_asr_game_model="auto"
    )
    asr = build_channel_asr(cfg)[Direction.INBOUND]
    assert isinstance(asr, SherpaOnnxAsr)
    keys = asr._lang_keys_to_load()
    assert [asr._model_id_for_lang_key(key) for key in keys] == [ZIPFORMER_EN]
    key = asr._lang_key_for_language("en")
    assert key == keys[0]
    pcm = np.full(16000, 4000, dtype=np.int16).tobytes()
    assert asr._recognize_with(_OnlineRecognizer(), pcm, key) == "The most beautiful"


def test_xasr_uses_temporary_text_vocabulary_for_mixed_hotwords(monkeypatch, tmp_path):
    import sys
    from pathlib import Path
    from unittest.mock import Mock

    from src.engines.pipeline.model_catalog import XASR
    from src.engines.pipeline.model_sources import asr_source
    from src.engines.pipeline.sherpa_asr import local_asr_model_info

    files = local_asr_model_info(XASR)["files"]
    assert set(files.values()) == {item.path for item in asr_source(XASR).manifest.files}
    sp = Mock()
    sp.get_piece_size.return_value = 2
    sp.id_to_piece.side_effect = ["▁上", "▁海"]
    sp.get_score.return_value = -1.0
    monkeypatch.setitem(
        sys.modules, "sentencepiece", SimpleNamespace(SentencePieceProcessor=lambda **kwargs: sp)
    )

    def build(**kw):
        assert kw["modeling_unit"] == "bpe"
        vocab = Path(kw["bpe_vocab"])
        assert vocab.read_text(encoding="utf-8") == "▁上 -1.0\n▁海 -1.0\n"
        assert Path(kw["hotwords_file"]).read_text(encoding="utf-8") == "上 海\ndragon\n"
        return vocab

    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=build)),
    )
    asr = SherpaOnnxAsr(model_id=XASR, hotwords=["上海", "dragon"])
    ok, exc = asr._init_recognizer("fixed", local_asr_model_info(XASR), tmp_path, "cpu")
    assert ok, exc
    assert not asr._recognizers["fixed"].parent.exists()


def test_xasr_flush_preserves_extra_right_context_without_changing_zipformer() -> None:
    from src.engines.pipeline.model_catalog import XASR, ZIPFORMER_EN, ZIPFORMER_ZH_EN

    for model, size in ((XASR, 16000), (ZIPFORMER_EN, 10560), (ZIPFORMER_ZH_EN, 10560)):
        recognizer = _OnlineRecognizer()
        asr = SherpaOnnxAsr(model_id=model)
        asr._recognize_with(recognizer, bytes(32000), "fixed")
        assert recognizer.stream.finished_after == 2
        assert recognizer.stream.chunks[-1].size == size
        assert not np.any(recognizer.stream.chunks[-1])


def test_sensevoice_preserves_short_calls_only_with_audio_evidence():
    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE)
    for word in ("No.", "Left!", "Mid", "Rush!", "CT", "AK", "3", "撤！", "左", "别", "停"):

        class Recognizer(_OfflineRecognizer):
            def decode_stream(self, stream, text=word):
                stream.result.text = text

        loud = np.full(6400, 3000, dtype=np.int16).tobytes()
        assert asr._recognize_with(Recognizer(), loud, "fixed") == word
        assert asr._recognize_with(Recognizer(), bytes(12800), "fixed") is None
        assert asr._recognize_with(Recognizer(), loud[:1200] + bytes(11600), "fixed") is None
        assert asr._recognize_with(Recognizer(), (loud[:640] + bytes(640)) * 10, "fixed") is None


def test_sensevoice_ambiguous_tokens_still_filtered():
    from src.engines.pipeline.sherpa_asr import _audible_callout

    for token in ("A", "B!", "The", "F.", "嗯", "??"):
        assert not _audible_callout(token, np.ones(6400, dtype=np.float32))


def test_sensevoice_event_tags_block_new_short_word_exceptions():
    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE)
    pcm = np.full(6400, 3000, dtype=np.int16).tobytes()

    class Recognizer(_OfflineRecognizer):
        def decode_stream(self, stream):
            stream.result.text = f"<|en|><|{event}|>No."

    for event in ("BGM", "Noise", "Music", "Laughter", "Applause"):
        assert asr._recognize_with(Recognizer(), pcm, "fixed") is None, event
    event = "Speech"
    assert asr._recognize_with(Recognizer(), pcm, "fixed") == "No."


def test_quiet_chunk_gain_is_bounded_and_rejects_silence_clicks_and_steady_noise():
    from src.engines.pipeline.sherpa_asr import _quiet_speech_gain

    levels = np.repeat(np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32), 512)
    for quiet in [np.zeros(8192), np.full(8192, 0.001), levels / 32768, levels[:1024]]:
        assert _quiet_speech_gain(quiet) == 1
    click = np.zeros(8192)
    click[1024] = 0.08
    assert _quiet_speech_gain(click) == 1
    assert _quiet_speech_gain(levels * 0.25) == 1
    assert _quiet_speech_gain(levels * 0.001) == 32
    assert _quiet_speech_gain(levels * 0.0625) == 2


def test_low_level_sensevoice_tail_survives_without_promoting_noise_callouts():
    from unittest.mock import Mock

    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE)
    recognizer = Mock()
    stream = _OfflineStream()
    recognizer.create_stream.return_value = stream
    values = np.repeat(np.array([0, 0, 0, 32, 32, 32, 32, 32, 32, 32] * 4, dtype="<i2"), 512)
    stream.result.text = "No."
    assert asr._recognize_with(recognizer, values.tobytes(), "fixed") is None
    assert stream.samples is not None and len(stream.samples) == len(values)
    assert max(stream.samples) == 32 * 32 / 32768
    stream.result.text = "a quiet sentence"
    assert asr._recognize_with(recognizer, values.tobytes(), "fixed") == stream.result.text


def test_sensevoice_short_answers_use_separate_and_embedded_events() -> None:
    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE)
    pcm = np.full(6400, 3000, dtype=np.int16).tobytes()

    class Recognizer(_OfflineRecognizer):
        def __init__(self, result):
            super().__init__()
            self.result = result

        def decode_stream(self, stream):
            stream.result = self.result

    for result in (
        SimpleNamespace(text="Left.", event="<|Noise|>"),
        {"text": "No.", "event": "<|BGM|>"},
        {"text": "Up!", "event": "Music"},
        {"text": "<|en|><|Applause|>No."},
        SimpleNamespace(text="", event="<|Speech|>"),
    ):
        assert asr._recognize_with(Recognizer(result), pcm, "fixed") is None
    for result in (
        SimpleNamespace(text="Okay.", event=None),
        {"text": "Okay.", "event": "<|Speech|>"},
    ):
        assert asr._recognize_with(Recognizer(result), pcm, "fixed") == "Okay."
    result = SimpleNamespace(text="Yes.", event="<|BGM|>")
    assert asr._recognize_with(Recognizer(result), pcm, "fixed") == "Yes."
    assert asr._recognize_with(Recognizer(result), bytes(len(pcm)), "fixed") is None
    result = {"text": "<|Music|>Go to the left."}
    assert asr._recognize_with(Recognizer(result), pcm, "fixed") == "Go to the left."


def test_sensevoice_broadband_noise_is_not_a_spoken_reply() -> None:
    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE)
    noise = np.random.default_rng(42).normal(0, 2400, 16000).astype("<i2")
    voiced = noise.copy()
    voiced[4000:8000] = 8000 * np.sin(2 * np.pi * 180 * np.arange(4000) / 16000)

    class Recognizer(_OfflineRecognizer):
        def decode_stream(self, stream):
            stream.result = SimpleNamespace(text=word, event="<|Speech|>")

    for word in ("Okay.", "No.", "Yes!", "Left!", "撤！"):
        assert asr._recognize_with(Recognizer(), noise.tobytes(), "fixed") is None
        assert asr._recognize_with(Recognizer(), voiced.tobytes(), "fixed") == word
    word = "Okay, go left!"
    assert asr._recognize_with(Recognizer(), noise.tobytes(), "fixed") == word


def test_sensevoice_tail_recheck_requires_sustained_discarded_signal():
    from src.engines.pipeline.model_catalog import SENSEVOICE

    asr = SherpaOnnxAsr(model_id=SENSEVOICE, auto_download=False)
    recognizer = _OfflineRecognizer()
    asr._recognizers["fixed"] = recognizer
    asr._started = True
    voiced = np.full(32000, 6000, dtype=np.int16)
    tail = np.zeros(32000, dtype=np.int16)
    for suffix in (voiced, tail, tail[:5000]):
        assert asr.recheck_quiet_tail(np.concatenate([voiced, suffix]).tobytes()) is None
    tail[16000] = 150
    assert asr.recheck_quiet_tail(np.concatenate([voiced, tail]).tobytes()) is None
    assert recognizer.decode_count == 0
    tail[12000:20000] = 45
    audio = np.concatenate([voiced, tail]).tobytes()
    assert asr.recheck_quiet_tail(audio) == "continuous speech"
    assert recognizer.decode_count == 1
    asr.stop()
    assert asr.recheck_quiet_tail(audio) is None


def test_zipformer_encodes_wordpieces_without_sending_partial_hints(monkeypatch, tmp_path):
    import sys
    from pathlib import Path

    from src.engines.pipeline.model_catalog import ZIPFORMER_EN
    from src.engines.pipeline.sherpa_asr import local_asr_model_info

    (tmp_path / "tokens.txt").write_text(
        "<blk> 0\n▁ 1\n▁DO 2\nD 3\nO 4\nT 5\nA 6\n", encoding="utf-8"
    )

    def build(**kw):
        assert kw["modeling_unit"] == "cjkchar+bpe"
        assert kw["decoding_method"] == "modified_beam_search"
        vocab = Path(kw["bpe_vocab"])
        assert "▁DO -2\n" in vocab.read_text(encoding="utf-8")
        assert Path(kw["hotwords_file"]).read_text(encoding="utf-8") == "DOTA\nDO AT\n"
        return vocab

    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=build)),
    )
    asr = SherpaOnnxAsr(model_id=ZIPFORMER_EN, hotwords=["Dota", "DOTA", "do  at", "Dota 2", "中"])
    ok, exc = asr._init_recognizer("fixed", local_asr_model_info(ZIPFORMER_EN), tmp_path, "cpu")
    assert ok, exc
    assert not asr._recognizers["fixed"].parent.exists()


def test_zipformer_uses_greedy_search_when_no_hints_are_encodable(monkeypatch, tmp_path):
    import sys

    from src.engines.pipeline.model_catalog import ZIPFORMER_EN
    from src.engines.pipeline.sherpa_asr import local_asr_model_info

    (tmp_path / "tokens.txt").write_text("▁ 1\nA 2\n", encoding="utf-8")
    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(OnlineRecognizer=SimpleNamespace(from_transducer=lambda **kw: kw)),
    )
    asr = SherpaOnnxAsr(model_id=ZIPFORMER_EN, hotwords=["A2", "天辉"])
    ok, exc = asr._init_recognizer("fixed", local_asr_model_info(ZIPFORMER_EN), tmp_path, "cpu")
    assert ok, exc
    options = asr._recognizers["fixed"]
    assert options["decoding_method"] == "greedy_search" and "hotwords_file" not in options
