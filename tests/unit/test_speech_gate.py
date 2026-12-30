"""Unit tests for SpeechGate and pre-roll buffering."""

from __future__ import annotations

import array

import pytest

from src.core.audio_pre_roll import AudioPreRoll
from src.core.speech_gate import SpeechGate, _pcm16_rms


def test_pcm16_rms_matches_known_values() -> None:
    assert _pcm16_rms(b"") == 0.0
    square = array.array("h", [16384, -16384] * 80).tobytes()
    assert _pcm16_rms(square) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        _pcm16_rms(b"\x00")


class _PendingSilero:
    def __init__(self) -> None:
        self.started = False

    def start_loading(self) -> None:
        self.started = True

    def is_available(self) -> bool:
        return False


def _pcm(value: int, samples: int = 320) -> bytes:
    return array.array("h", [value] * samples).tobytes()


def test_audio_pre_roll_keeps_recent_bytes() -> None:
    pre = AudioPreRoll(sample_rate=16000, preroll_ms=20)
    pre.push(b"a" * 200)
    pre.push(b"b" * 600)

    assert pre.size_bytes == 640
    assert pre.drain() == b"a" * 40 + b"b" * 600
    assert pre.drain() == b""


def test_rms_accepts_loud_audio() -> None:
    gate = SpeechGate(backend="rms", sensitivity="medium", open_ms=20, hangover_ms=20)

    assert gate.accept(_pcm(0)) is False
    assert gate.accept(_pcm(2000)) is True
    assert gate.stats().open is True


def test_preroll_returned_on_rising_edge() -> None:
    gate = SpeechGate(
        backend="rms",
        sensitivity="medium",
        open_ms=20,
        hangover_ms=20,
        preroll_ms=60,
    )
    silence = _pcm(0)
    loud = _pcm(3000)

    assert gate.process(silence).passed is False
    result = gate.process(loud)

    assert result.passed is True
    assert result.opened_now is True
    assert result.preroll == silence


def test_auto_backend_uses_rms_while_silero_loads() -> None:
    silero = _PendingSilero()
    gate = SpeechGate(backend="auto", silero_engine=silero)

    assert silero.started is True
    assert gate.backend == "rms"
    assert gate.accept(_pcm(3000)) is True


def test_game_rejects_transient_and_preserves_confirmed_onset_without_extra_preroll():
    gate = SpeechGate(profile="game", backend="rms", open_ms=80, preroll_ms=0, hangover_ms=20)
    assert not gate.process(_pcm(9000)).passed
    assert not gate.process(_pcm(0)).passed
    frames = [_pcm(2000 + i, 160) for i in range(8)]
    for frame in frames[:-1]:
        assert not gate.process(frame).passed
    result = gate.process(frames[-1])
    assert result.opened_now and result.preroll == b"".join(frames[:-1])
    assert gate.process(_pcm(0)).passed
    assert not gate.process(_pcm(0)).passed


def test_reopening_does_not_send_previous_speech_twice():
    gate = SpeechGate(profile="game", backend="rms", open_ms=20, preroll_ms=300, hangover_ms=20)
    assert gate.process(_pcm(3000)).passed
    for _ in range(4):
        gate.process(_pcm(0))
    result = gate.process(_pcm(4000))
    assert result.opened_now and result.preroll == _pcm(0) * 3


def test_game_silero_confirms_probabilities_and_falls_back_once():
    from unittest.mock import Mock

    model = Mock()
    model.is_available.return_value = True
    model.prob.side_effect = [0.01, 0.85, 0.9, 0.95, RuntimeError("bad session")]
    gate = SpeechGate(profile="game", silero_engine=model, open_ms=80, hangover_ms=20, preroll_ms=0)
    for _ in range(3):
        assert not gate.process(_pcm(8000, 512)).passed
    result = gate.process(_pcm(8000, 512))
    assert result.opened_now and len(result.preroll) == 2 * 1024
    for _ in range(5):
        gate.process(_pcm(0, 512))
    assert gate.backend == "rms" and not gate.is_open and model.prob.call_count == 5


def test_rms_partial_frame_does_not_count_as_a_full_confirmation_block():
    gate = SpeechGate(profile="game", backend="rms", open_ms=60, preroll_ms=0)
    frames = [_pcm(1234, 96) for _ in range(10)]
    for frame in frames[:-1]:
        assert not gate.process(frame).passed
    assert gate.process(frames[-1]).preroll == b"".join(frames[:-1])


def test_quiet_game_compensation_only_reaches_silero() -> None:
    from unittest.mock import Mock

    import numpy as np

    model = Mock()
    model.is_available.return_value = True
    model.prob.return_value = 0.1
    aux = model.new_stream.return_value
    aux.prob.side_effect = lambda x: float(x.max() > 0.01)
    game = SpeechGate(profile="game", silero_engine=model, open_ms=80, preroll_ms=0)
    quiet = _pcm(64, 512)
    assert not game.process(quiet * 6).passed
    result = game.process(quiet)
    assert result.opened_now and result.preroll == quiet * 6
    assert game.stats().rms == pytest.approx(64 / 32768)
    np.testing.assert_allclose(aux.prob.call_args.args[0], 8 * 64 / 32768)
    np.testing.assert_allclose(model.prob.call_args.args[0], 64 / 32768)
    mic = SpeechGate(profile="mic", silero_engine=model)
    assert not mic.process(quiet).passed
    game.process(_pcm(16000, 512))
    game.process(quiet)
    game.process(_pcm(0, 512 * 120))
    aux.reset.assert_called()
    game.process(quiet)
    assert model.new_stream.call_count == 1 and aux.prob.call_count < model.prob.call_count
    np.testing.assert_allclose(aux.prob.call_args.args[0], 8 * 64 / 32768)


def test_auxiliary_error_does_not_disable_primary_silero() -> None:
    from unittest.mock import Mock

    model = Mock()
    model.is_available.return_value = True
    model.prob.return_value = 0.6
    model.new_stream.return_value.prob.side_effect = RuntimeError("failed")
    gate = SpeechGate(profile="game", silero_engine=model)
    assert gate.process(_pcm(100, 1536)).passed
    assert gate.backend == "silero" and model.prob.call_count == 3
    assert model.new_stream.return_value.prob.call_count == 1


def test_weak_or_interrupted_quiet_evidence_does_not_open_game_gate() -> None:
    from unittest.mock import Mock

    model = Mock()
    model.is_available.return_value = True
    model.prob.return_value = 0.1
    model.new_stream.return_value.prob.side_effect = [0.89] * 10 + [0.95] * 4 + [0.2] + [0.95] * 4
    gate = SpeechGate(profile="game", silero_engine=model, open_ms=20)
    assert not gate.process(_pcm(100, 512 * 19)).passed
