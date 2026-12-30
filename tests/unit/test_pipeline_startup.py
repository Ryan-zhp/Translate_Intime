"""Transactional startup tests for translation channels."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from src.core.exceptions import EngineRuntimeError
from src.core.pipeline import TranslationPipeline
from src.models.config import AppConfigModel
from src.models.enums import Direction


class _FakeEngine:
    engine_id = "economy"

    def __init__(self) -> None:
        self.started: list[Direction] = []
        self.stopped: list[Direction] = []

    @property
    def active_directions(self) -> frozenset[Direction]:
        return frozenset(set(self.started) - set(self.stopped))

    def start_direction(self, direction: Direction, *, play_voice: bool = False) -> bool:
        del play_voice
        self.started.append(direction)
        return True

    def stop_direction(self, direction: Direction) -> None:
        self.stopped.append(direction)

    def send_pcm(self, direction: Direction, pcm: bytes) -> None:
        del direction, pcm

    def close(self) -> None:
        return None


class _FailOnceCapture:
    instances: list[_FailOnceCapture] = []
    should_fail = True

    def __init__(self, direction: Direction, device: object, **kwargs: object) -> None:
        del kwargs
        self.direction = direction
        self.device = device
        self.on_pcm = None
        self.on_error = None
        self.running = False
        self.stop_calls = 0
        self.__class__.instances.append(self)

    def start(self) -> None:
        if self.__class__.should_fail:
            self.__class__.should_fail = False
            raise EngineRuntimeError("capture unavailable")
        self.running = True

    def stop(self) -> None:
        self.running = False
        self.stop_calls += 1

    def is_running(self) -> bool:
        return self.running


class _FailingPlayer:
    instances: list[_FailingPlayer] = []

    def __init__(self, device: object) -> None:
        del device
        self.on_segment_finished = None
        self.stop_calls = 0
        self.__class__.instances.append(self)

    def start(self) -> None:
        raise EngineRuntimeError("output unavailable")

    def stop(self) -> None:
        self.stop_calls += 1


@pytest.mark.parametrize("direction", [Direction.OUTBOUND, Direction.INBOUND])
def test_failed_capture_start_rolls_back_and_allows_retry(
    tmp_path, monkeypatch, direction: Direction
) -> None:
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        vad_enabled=False,
        vad_game_enabled=False,
    )
    pipeline = TranslationPipeline(config)
    engine = _FakeEngine()
    pipeline._engine = engine
    begin_session = Mock(return_value=tmp_path / "subtitles.txt")
    pipeline._subtitle_logger.begin_session = begin_session

    _FailOnceCapture.instances = []
    _FailOnceCapture.should_fail = True
    monkeypatch.setattr("src.core.pipeline.AudioCapture", _FailOnceCapture)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _direction: None)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: "loopback:test")

    with pytest.raises(EngineRuntimeError, match="capture unavailable"):
        pipeline.start_channel(direction, play_voice=False)

    assert engine.stopped == [direction]
    assert pipeline._capture_outbound is None
    assert pipeline._capture_inbound is None
    assert pipeline.active_channels() == []
    assert pipeline._running is False
    assert begin_session.call_count == 0
    assert _FailOnceCapture.instances[0].stop_calls == 1

    pipeline.start_channel(direction, play_voice=False)

    assert engine.started == [direction, direction]
    assert pipeline.is_channel_active(direction) is True
    assert begin_session.call_count == 1

    pipeline.stop_channel(direction)


def test_failed_player_start_stops_capture_and_engine(tmp_path, monkeypatch) -> None:
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        vad_enabled=False,
    )
    pipeline = TranslationPipeline(config)
    engine = _FakeEngine()
    pipeline._engine = engine
    pipeline._subtitle_logger.begin_session = Mock(return_value=tmp_path / "subtitles.txt")

    _FailOnceCapture.instances = []
    _FailOnceCapture.should_fail = False
    _FailingPlayer.instances = []
    monkeypatch.setattr("src.core.pipeline.AudioCapture", _FailOnceCapture)
    monkeypatch.setattr("src.core.pipeline.AudioPlayer", _FailingPlayer)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _direction: None)

    with pytest.raises(EngineRuntimeError, match="output unavailable"):
        pipeline.start_channel(Direction.OUTBOUND, play_voice=True)

    assert engine.stopped == [Direction.OUTBOUND]
    assert pipeline._capture_outbound is None
    assert pipeline._player is None
    assert pipeline._play_outbound_voice is False
    assert _FailOnceCapture.instances[0].stop_calls == 1
    assert _FailingPlayer.instances[0].stop_calls == 1


def test_application_target_bypasses_endpoint_and_failure_keeps_mic(tmp_path, monkeypatch):
    from src.audio.application_capture import ApplicationTarget
    from src.core.exceptions import EngineLoadError

    pipeline = TranslationPipeline(
        AppConfigModel(
            log_dir=str(tmp_path),
            translation_mode="economy",
            capture_backend="application",
            economy_asr_backend="local",
            vad_enabled=False,
            vad_game_enabled=False,
        )
    )
    pipeline._engine = engine = _FakeEngine()
    pipeline._loopback_device = "speaker.monitor"
    pipeline._subtitle_logger.begin_session = Mock(return_value=tmp_path / "session.txt")
    monkeypatch.setattr("src.core.pipeline.AudioCapture", _FailOnceCapture)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: pytest.fail("mixed endpoint"))
    monkeypatch.setattr(_FailOnceCapture, "instances", [])
    monkeypatch.setattr(_FailOnceCapture, "should_fail", False)
    pipeline.start_channel(Direction.OUTBOUND, play_voice=False)
    with pytest.raises(EngineLoadError, match="选择"):
        pipeline.start_channel(Direction.INBOUND, play_voice=False)
    assert engine.started == [Direction.OUTBOUND]
    target = ApplicationTarget("pipewire", 42, 777, "game")
    _FailOnceCapture.should_fail = True
    with pytest.raises(EngineRuntimeError, match="unavailable"):
        pipeline.start_channel(Direction.INBOUND, play_voice=False, application=target)
    assert pipeline.active_channels() == [Direction.OUTBOUND]
    pipeline.start_channel(Direction.INBOUND, play_voice=False, application=target)
    assert _FailOnceCapture.instances[-1].device == target
    assert pipeline._loopback_device == "speaker.monitor"
    pipeline.stop_channel(Direction.INBOUND)
    assert pipeline.active_channels() == [Direction.OUTBOUND]
    pipeline.stop_channel(Direction.OUTBOUND)


def test_restarting_game_ignores_retired_capture_and_keeps_mic(tmp_path, monkeypatch):
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    cfg = AppConfigModel(
        log_dir=str(tmp_path), translation_mode="economy", vad_enabled=False, vad_game_enabled=False
    )
    pipeline = TranslationPipeline(cfg)
    engine = Mock(engine_id="economy", active_directions={game, mic})
    pipeline._engine = engine
    pipeline._subtitle_logger.begin_session = Mock(return_value=tmp_path / "none")
    monkeypatch.setattr("src.core.pipeline.AudioCapture", _FailOnceCapture)
    monkeypatch.setattr(_FailOnceCapture, "instances", [])
    monkeypatch.setattr(_FailOnceCapture, "should_fail", False)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: "loopback:test")
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    lost = Mock()
    pipeline.channel_lost.connect(lost)
    try:
        pipeline.start_channel(mic, play_voice=False)
        pipeline.start_channel(game, play_voice=False)
        for _ in range(20):
            old = pipeline._capture_inbound
            old_pcm, old_error = old.on_pcm, old.on_error
            pipeline.stop_channel(game)
            assert old.stop_calls == 1 and pipeline.active_channels() == [mic]
            pipeline.start_channel(game, play_voice=False)
            old_pcm(b"old!")
            old_error(OSError("late disconnect"))
            lost.assert_not_called()
            engine.send_pcm.assert_not_called()
            pipeline._capture_inbound.on_pcm(b"new!")
            engine.send_pcm.assert_called_once_with(game, b"new!")
            engine.send_pcm.reset_mock()
        pipeline._capture_inbound.on_error(OSError("unplugged"))
        lost.assert_called_once()
        assert lost.call_args.args[0] == game.value
    finally:
        pipeline.stop()
        pipeline.stop()
    assert all(cap.stop_calls == 1 for cap in _FailOnceCapture.instances)
    engine.close.assert_called_once()


def test_retired_player_cannot_interrupt_new_output(tmp_path, monkeypatch):
    pipeline = TranslationPipeline(
        AppConfigModel(log_dir=str(tmp_path), translation_mode="economy", vad_enabled=False)
    )
    pipeline._engine = Mock(engine_id="economy", active_directions={Direction.OUTBOUND})
    monkeypatch.setattr("src.core.pipeline.AudioCapture", _FailOnceCapture)
    monkeypatch.setattr(_FailOnceCapture, "instances", [])
    monkeypatch.setattr(_FailOnceCapture, "should_fail", False)
    monkeypatch.setattr("src.core.pipeline.AudioPlayer", lambda _: Mock(queued_seconds=0.0))
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    monkeypatch.setattr(pipeline, "_refresh_outbound_echo_route", lambda: None)
    lost = Mock()
    pipeline.channel_lost.connect(lost)
    try:
        pipeline.start_channel(Direction.OUTBOUND, play_voice=True)
        old = pipeline._player
        error, finished = old.on_error, old.on_segment_finished
        pipeline.stop_channel(Direction.OUTBOUND)
        pipeline.start_channel(Direction.OUTBOUND, play_voice=True)
        assert pipeline._player is not old
        pipeline._tts_playing_until = 0
        error(OSError("retired output"))
        finished(1.0)
        lost.assert_not_called()
        assert pipeline._tts_playing_until == 0
        pipeline._player.on_segment_finished(1.0)
        assert pipeline._tts_playing_until > 0
        pipeline._player.on_error(OSError("current output"))
        lost.assert_called_once()
    finally:
        pipeline.stop()
