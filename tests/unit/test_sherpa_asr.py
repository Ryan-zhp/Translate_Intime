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
