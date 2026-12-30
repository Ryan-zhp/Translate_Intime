"""Microphone routing and safety; no live audio devices, models or network."""

from unittest.mock import MagicMock, Mock, call

import pytest

from src.core.audio_capture import AudioCapture
from src.core.audio_player import AudioPlayer
from src.core.exceptions import EngineLoadError
from src.core.mic_control import MicControl, mic_problem
from src.core.pipeline import TranslationPipeline
from src.models.config import AppConfigModel, HotkeyConfig
from src.models.enums import Direction

OUT = Direction.OUTBOUND
IN = Direction.INBOUND
PCM = b"\x00\x10" * 640


def config(**updates):
    fields = {
        "mic_mode": "hold",
        "output_device": 8,
        "output_device_name": "CABLE Input",
        "play_mic_voice": True,
        "translation_mode": "economy",
        "economy_asr_backend": "local",
        "vad_enabled": False,
        "original_audio": "mix",
        "transcript_logging_enabled": False,
    }
    return AppConfigModel(**(fields | updates))


@pytest.mark.parametrize(
    ("update", "problem"),
    [
        ({}, ""),
        ({"input_device": "named mic"}, "采集时间"),
        ({"input_device": 0, "input_device_name": "sink.monitor"}, "真实麦克风"),
        ({"input_device": 1, "input_device_name": "Stereo Mix"}, "真实麦克风"),
        ({"input_device": 2, "input_device_name": "USB Headset"}, ""),
        ({"input_device": "named mic", "mic_mode": "continuous"}, ""),
        ({"mic_hold_key": ""}, "设置"),
        ({"mic_hold_key": "<ctrl>+<alt>+m"}, "冲突"),
        ({"music_hold_key": "<f10>", "music_play_mode": "hold"}, "冲突"),
        ({"hotkeys": HotkeyConfig(enabled=False)}, "启用"),
        ({"mic_mode": "direct", "output_device": None}, "虚拟声卡"),
        ({"mic_mode": "direct", "output_device_name": "Speakers"}, "虚拟声卡"),
        ({"monitor_device": 8, "monitor_device_name": "Headphones"}, "独立"),
        ({"monitor_device": 4, "monitor_device_name": "CABLE Input"}, "独立"),
        ({"monitor_device": 4, "monitor_device_name": "Headphones"}, ""),
        ({"mic_mode": "direct", "monitor_device": 4, "monitor_device_name": "Headphones"}, "关闭"),
    ],
)
def test_route_guard(update, problem):
    message = mic_problem(config(**update))
    assert problem in message if problem else not message


def test_capture_gate_rejects_private_prepress_and_old_queue(monkeypatch):
    now = [10.0]
    monkeypatch.setattr("src.core.mic_control.time.monotonic", lambda: now[0])
    control = MicControl("hold")
    cap = AudioCapture(OUT, 1)
    cap.mic_control = control
    cap._hold_clock.synchronize(lambda: 11.95)
    sent = []
    cap.on_pcm = sent.append
    cap._callback(PCM, 640, {}, 0)
    assert cap._raw.get_nowait() == (0, bytes(len(PCM)))
    control.hold(True)
    assert not control.stamp(0.04)
    now[0] += 0.05
    cap._callback(PCM, 640, {"current_time": 12.0, "input_buffer_adc_time": 11.96}, 0)
    stamp, data = cap._raw.get_nowait()
    cap._deliver_input(stamp, data)
    control.hold(False)
    control.hold(True)
    cap._deliver_input(stamp, data)
    control.close()
    control.hold(True)
    assert sent == [PCM, b""] and not control.stamp()


@pytest.mark.parametrize("dead_hook", [True, False])
def test_dead_listener_and_lost_release_fail_closed(monkeypatch, dead_hook):
    now = [20.0]
    monkeypatch.setattr("src.core.mic_control.time.monotonic", lambda: now[0])
    control = MicControl("hold", healthy=lambda: not dead_hook)
    control.hold(True)
    if not dead_hook:
        now[0] += 31
    cap = AudioCapture(OUT, 1)
    cap.mic_control = control
    cap._running = True
    cap.on_error = Mock()
    cap.on_pcm = Mock()
    cap._deliver_input(1, PCM)
    assert not cap.is_running()
    cap.on_error.assert_called_once()
    cap.on_pcm.assert_not_called()


@pytest.fixture
def make_pipeline(monkeypatch, tmp_path):
    instances = []

    def make(**kwargs):
        cfg = config(log_dir=str(tmp_path), **kwargs)
        pipeline = TranslationPipeline(cfg)
        instances.append(pipeline)
        pipeline._output_device = cfg.output_device
        pipeline._input_device = 1
        engine = MagicMock(engine_id="economy", active_directions={OUT})
        pipeline._engine = engine
        pipeline._subtitle_logger.begin_session = Mock(return_value=tmp_path / "none")
        monkeypatch.setattr(pipeline, "_ensure_ducker", lambda: None)
        monkeypatch.setattr(pipeline, "_refresh_ducker_config", lambda: None)
        monkeypatch.setattr(pipeline, "_device_name", lambda *a, **kw: "Mic")
        return pipeline, engine

    players = MagicMock(side_effect=lambda _device: MagicMock(is_virtual_output=True))
    players.list_devices.return_value = [
        {"index": 8, "name": "CABLE Input"},
        {"index": 4, "name": "Headphones"},
    ]
    monkeypatch.setattr("src.core.pipeline.AudioPlayer", players)
    monkeypatch.setattr(
        "src.core.pipeline.AudioCapture", MagicMock(side_effect=lambda *a, **kw: MagicMock())
    )
    yield make
    for pipeline in instances:
        pipeline.stop()


def test_hold_boundary_and_emergency_cut(make_pipeline):
    pipeline, engine = make_pipeline()
    control = MicControl("hold")
    pipeline.start_channel(OUT, play_voice=True, mic_control=control)

    def feed(data):
        pipeline._capture_outbound.on_held_pcm(data, control.stamp())

    feed(b"before")
    control.hold(True)
    feed(b"first")
    control.hold(True)
    feed(b"last")
    control.hold(False)
    feed(b"after")
    feed(b"")
    engine.finish_utterance.assert_called_once_with(OUT)
    pipeline._on_engine_audio(OUT, b"translated")
    pipeline.silence_mic()
    control.hold(True)
    feed(b"private")
    pipeline._on_engine_audio(OUT, b"late")
    assert engine.send_pcm.call_args_list == [call(OUT, b"first"), call(OUT, b"last")]
    pipeline._player.play.assert_called_once_with(b"translated", game=False)
    pipeline._player.discard_pending.assert_called_once()


def test_direct_never_connects_or_translates(make_pipeline, monkeypatch):
    pipeline, engine = make_pipeline(mic_mode="direct")
    monkeypatch.setattr(pipeline, "can_start", lambda: pytest.fail("credentials"))
    monkeypatch.setattr(pipeline, "_ensure_engine", lambda: pytest.fail("engine"))
    pipeline.start_channel(OUT, play_voice=True)
    player = pipeline._player
    feed = pipeline._capture_outbound.on_pcm
    feed(PCM)
    pipeline._on_engine_audio(OUT, b"old translation")
    assert player.live_input
    player.pin_output.assert_called_once()
    pipeline.stop_channel(OUT)
    feed(b"late")
    player.play.assert_called_once_with(PCM)
    engine.start_direction.assert_not_called()
    engine.stop_direction.assert_not_called()
    engine.send_pcm.assert_not_called()


def test_monitor_only_duplicates_translated_mic_and_disconnect_closes_both(make_pipeline):
    pipeline, engine = make_pipeline(monitor_device=4, monitor_device_name="Headphones")
    pipeline.start_channel(OUT, play_voice=True)
    player = pipeline._player
    monitor = pipeline._monitor
    assert monitor is not None and monitor is not player
    pipeline._on_engine_audio(IN, b"game")
    pipeline._on_engine_audio(OUT, PCM)
    monitor.on_error(OSError("unplugged"))
    pipeline._on_engine_audio(OUT, b"late")
    assert pipeline._mic.closed
    player.play.assert_called_once_with(PCM, game=False)
    monitor.play.assert_called_once_with(PCM)
    for output in (player, monitor):
        output.discard_pending.assert_called_once()
    pipeline.stop_channel(OUT)
    monitor.stop.assert_called_once()
    player.stop.assert_called_once()


def test_reused_output_id_rejected_before_capture(make_pipeline):
    pipeline, engine = make_pipeline(mic_mode="direct", output_device=4)
    with pytest.raises(EngineLoadError, match="设备已变化"):
        pipeline.start_channel(OUT, play_voice=True)
    assert pipeline._capture_outbound is None
    engine.start_direction.assert_not_called()


def test_live_captions_cannot_bypass_gate(make_pipeline, monkeypatch):
    pipeline, engine = make_pipeline()
    monkeypatch.setattr(
        "src.engines.pipeline.engine.resolve_economy_asr_backend", lambda cfg: "live_captions"
    )
    with pytest.raises(EngineLoadError, match="实时字幕"):
        pipeline.start_channel(OUT, play_voice=False)
    engine.start_direction.assert_not_called()


def test_live_player_bounds_backlog_and_never_reopens_disconnected_output(monkeypatch):
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer(1)
    player.live_input = True
    player._running = True
    for _ in range(25):
        player.play(PCM)
    assert player.queue_size == 4
    player.discard_pending()
    assert not player.queue_size
    player._pinned = True
    player._stream = MagicMock(active=False)
    with pytest.raises(OSError, match="断开"):
        player._ensure_stream_locked()
    player.stop()


def test_press_changes_between_capture_and_engine_dispatch(make_pipeline):
    pipeline, engine = make_pipeline()
    control = MicControl("hold")
    pipeline.start_channel(OUT, play_voice=False, mic_control=control)
    cap = AudioCapture(OUT, 1)
    cap.mic_control = control
    control.hold(True)

    def switch_before_dispatch(pcm, stamp):
        control.hold(False)
        control.hold(True)
        pipeline._capture_outbound.on_held_pcm(pcm, stamp)

    cap.on_held_pcm = switch_before_dispatch
    cap._deliver_input(control.stamp(), PCM)
    engine.send_pcm.assert_not_called()
    cap.on_held_pcm = pipeline._capture_outbound.on_held_pcm
    cap._deliver_input(control.stamp(), PCM)
    engine.send_pcm.assert_called_once_with(OUT, PCM)


@pytest.mark.parametrize("mic_first", [True, False])
@pytest.mark.parametrize(
    "route", [{"mic_mode": "direct"}, {"monitor_device": 4, "monitor_device_name": "Headphones"}]
)
def test_exclusive_and_game_voice_conflict_in_both_start_orders(
    make_pipeline, monkeypatch, mic_first, route
):
    pipeline, _ = make_pipeline(vad_game_enabled=False, **route)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: 12)
    first, second = (OUT, IN) if mic_first else (IN, OUT)
    pipeline.start_channel(first, play_voice=True)
    original_player = pipeline._player
    with pytest.raises(EngineLoadError, match="仅保留游戏字幕"):
        pipeline.start_channel(second, play_voice=True)
    assert pipeline._player is original_player
    assert pipeline.active_channels() == [first]


def test_mute_keeps_game_queue_and_invalidates_active_mic(make_pipeline, monkeypatch):
    pipeline, _ = make_pipeline()
    pipeline.start_channel(OUT, play_voice=True)
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer(8)
    player._running = True
    pipeline._player = player
    pipeline._play_inbound_voice = True
    for data in (b"first", b"last"):
        pipeline._on_engine_audio(OUT, b"mic")
        pipeline._on_engine_audio(IN, data)
    mic_generation = player._queue.queue[0][0]
    game_generation = player._queue.queue[1][0]
    pipeline.silence_mic()
    assert not player._is_current(mic_generation)
    assert player._is_current(game_generation)
    assert [item[1] for item in player._queue.queue] == [b"first", b"last"]
    assert player.queued_seconds == 9 / 32000
    player.stop()
    assert not player._is_current(game_generation)


@pytest.mark.parametrize("monitor", [True, False])
def test_pinned_output_open_failure_closes_capture_and_authorization(
    make_pipeline, monkeypatch, monitor
):
    settings = (
        {"monitor_device": 4, "monitor_device_name": "Headphones"}
        if monitor
        else {"mic_mode": "direct"}
    )
    pipeline, engine = make_pipeline(**settings)
    control = MicControl(pipeline._config.mic_mode)
    capture = MagicMock()
    monkeypatch.setattr("src.core.pipeline.AudioCapture", lambda *a, **kw: capture)
    outputs = [MagicMock(), MagicMock()] if monitor else [MagicMock()]
    outputs[-1].pin_output.side_effect = OSError("device vanished")
    import src.core.pipeline as module

    monkeypatch.setattr(module.AudioPlayer, "side_effect", outputs)
    with pytest.raises(OSError, match="vanished"):
        pipeline.start_channel(OUT, play_voice=True, mic_control=control)
    assert not pipeline.active_channels() and control.closed
    assert pipeline._monitor is None and pipeline._player is None
    capture.stop.assert_called_once()
    for player in outputs:
        player.stop.assert_called_once()
    if monitor:
        engine.stop_direction.assert_called_once_with(OUT)
    else:
        engine.start_direction.assert_not_called()


@pytest.mark.parametrize("restart", [False, True])
def test_stopping_game_on_shared_player_keeps_only_mic(make_pipeline, monkeypatch, restart):
    pipeline, _ = make_pipeline(vad_game_enabled=False)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: 12)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    pipeline.start_channel(OUT, play_voice=True)
    pipeline.start_channel(IN, play_voice=True)
    monkeypatch.setattr(AudioPlayer, "_query_device", lambda self: None)
    player = AudioPlayer(8)
    player._running = True
    pipeline._player = player
    for data in (b"first", b"last"):
        pipeline._on_engine_audio(IN, b"game")
        pipeline._on_engine_audio(OUT, data)
    game_generation = player._queue.queue[0][0]
    mic_generation = player._queue.queue[1][0]
    pipeline.stop_channel(IN)
    pipeline._on_engine_audio(IN, b"late")
    assert pipeline._player is player
    assert not player._is_current(game_generation)
    assert player._is_current(mic_generation)
    assert player.queued_seconds == 9 / 32000
    expected = [b"first", b"last"]
    if restart:
        pipeline.start_channel(IN, play_voice=True)
        pipeline._on_engine_audio(IN, b"new")
        expected.append(b"new")
    assert [item[1] for item in player._queue.queue] == expected


@pytest.mark.parametrize("direction", [IN, OUT])
def test_old_callback_crossing_restart_never_reaches_shared_output(
    make_pipeline, monkeypatch, direction
):
    pipeline, _ = make_pipeline(vad_game_enabled=False)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: 12)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    pipeline.start_channel(OUT, play_voice=True)
    pipeline.start_channel(IN, play_voice=True)
    player = pipeline._player

    def restart():
        pipeline.stop_channel(direction)
        pipeline.start_channel(direction, play_voice=True)

    # Force the stop/start between the initial callback guard and enqueue.
    pipeline._ducker = Mock()
    pipeline._ducker.pulse.side_effect = restart
    pipeline._on_engine_audio(direction, b"old")
    pipeline._ducker.pulse.side_effect = None
    pipeline._on_engine_audio(direction, b"new")
    player.play.assert_called_once_with(b"new", game=direction == IN)


@pytest.mark.parametrize("direction", [IN, OUT])
@pytest.mark.parametrize("device", ["sf27.sink", 8, None])
def test_regular_translation_pins_named_output_before_start(
    make_pipeline, monkeypatch, direction, device
):
    pipeline, _ = make_pipeline(output_device=device, vad_game_enabled=False)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: 12)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    pipeline.start_channel(direction, play_voice=True)
    if isinstance(device, str):
        pipeline._player.assert_has_calls([call.pin_output(), call.start()])
    else:
        pipeline._player.pin_output.assert_not_called()
        pipeline._player.start.assert_called_once()


@pytest.mark.parametrize("direction", [IN, OUT])
def test_unavailable_named_output_never_starts_default_or_leaves_capture(
    make_pipeline, monkeypatch, direction
):
    pipeline, engine = make_pipeline(output_device="gone", vad_game_enabled=False)
    monkeypatch.setattr(pipeline, "_resolve_loopback_device", lambda: 12)
    monkeypatch.setattr(pipeline, "_validate_feedback_routes", lambda _: None)
    sink = MagicMock()
    sink.pin_output.side_effect = OSError("missing sink")
    factory = Mock(return_value=sink)
    monkeypatch.setattr("src.core.pipeline.AudioPlayer", factory)
    with pytest.raises(OSError, match="missing sink"):
        pipeline.start_channel(direction, play_voice=True)
    factory.assert_called_once_with("gone")
    sink.start.assert_not_called()
    sink.stop.assert_called_once()
    engine.stop_direction.assert_called_once_with(direction)
    assert not pipeline.active_channels() and pipeline._player is None
    assert pipeline._capture_inbound is None and pipeline._capture_outbound is None


def test_session_passes_saved_names_to_each_device_before_open(make_pipeline):
    pipeline, _ = make_pipeline(
        input_device=1,
        input_device_name="USB Mic",
        monitor_device=4,
        monitor_device_name="Headphones",
    )
    pipeline.start_channel(OUT, play_voice=True)
    assert pipeline._capture_outbound.expected_device_name == "USB Mic"
    assert pipeline._player.expected_device_name == "CABLE Input"
    assert pipeline._monitor.expected_device_name == "Headphones"


@pytest.mark.parametrize("release_frame", [False, True])
def test_hold_aec_never_joins_partial_blocks_across_presses(make_pipeline, release_frame):
    from src.core.echo_canceller import EchoCanceller, PlaybackReference

    pipeline, engine = make_pipeline()
    control = MicControl("hold")
    pipeline.start_channel(OUT, play_voice=False, mic_control=control)
    pipeline._aec = EchoCanceller(PlaybackReference())
    feed = pipeline._capture_outbound.on_held_pcm
    control.hold(True)
    feed(PCM[:160], control.stamp())
    engine.send_pcm.assert_not_called()
    feed(PCM[:320], control.stamp())  # one full block and 80 samples left over
    control.hold(False)
    if release_frame:
        feed(b"", 0)
    control.hold(True)
    feed(bytes(320), control.stamp())
    engine.finish_utterance.assert_called_once_with(OUT)
    assert engine.send_pcm.call_args_list == [call(OUT, PCM[:320]), call(OUT, bytes(320))]


def test_fault_during_hold_revokes_mic_without_committing_partial_utterance(
    make_pipeline, monkeypatch
):
    from types import SimpleNamespace

    now = 100.0
    monkeypatch.setattr("src.core.mic_control.time", SimpleNamespace(monotonic=lambda: now))
    pipeline, engine = make_pipeline()
    control = MicControl("hold")
    pipeline.start_channel(OUT, play_voice=False, mic_control=control)
    errors = []
    pipeline.channel_lost.connect(lambda direction, msg: errors.append((direction, msg)))
    cap = AudioCapture(OUT, 1)
    cap.mic_control = control
    cap.on_held_pcm = pipeline._capture_outbound.on_held_pcm
    cap.on_error = pipeline._capture_outbound.on_error
    cap._hold_clock.synchronize(lambda: 5.0)
    control.hold(True)
    now += 0.1
    cap._callback(PCM, 640, {"current_time": 5.1, "input_buffer_adc_time": 5.06}, 0)
    cap._deliver_input(*cap._raw.get_nowait())
    now += 0.04
    cap._callback(PCM, 640, {}, 0)
    assert cap._raw.get_nowait() == (0, bytes(len(PCM)))  # simulate eviction
    now += 0.04
    cap._callback(PCM, 640, {"current_time": 5.18, "input_buffer_adc_time": 5.14}, 0)
    cap._deliver_input(*cap._raw.get_nowait())
    assert control.closed and len(errors) == 1
    assert errors[0][0] == OUT.value and "采集时间" in errors[0][1] and "断开" not in errors[0][1]
    engine.send_pcm.assert_called_once_with(OUT, PCM)
    engine.finish_utterance.assert_not_called()


@pytest.mark.parametrize("ppm", [-50, 0, 50])
def test_stream_drift_cannot_move_a_late_block_across_key_down(monkeypatch, ppm):
    from types import SimpleNamespace

    from src.core.mic_control import HoldCaptureClock

    now = 0.0
    monkeypatch.setattr("src.core.mic_control.time", SimpleNamespace(monotonic=lambda: now))

    def native(t):
        return 5.0 + t * (1 + ppm * 1e-6)

    clock = HoldCaptureClock()
    control = MicControl("hold")
    for second in range(3600):
        now = float(second)
        if second == 0 or clock.needs_sync():
            clock.synchronize(lambda t=now: native(t))
        # Include the idle callback just before key-down and every frame
        # thereafter. A missing second of callbacks is itself a stall.
        for start in (0.24, 0.28, 0.32, 0.36, 0.4, 0.44):
            if start == 0.28:
                now = second + 0.401
                control.hold(True)
            now = second + start + 0.16
            stamp = clock.stamp(
                control,
                {
                    "current_time": native(second + start + 0.04),
                    "input_buffer_adc_time": native(second + start),
                },
                0.04,
            )
            assert stamp == (0 if start <= 0.4 else control.stamp())
        control.hold(False)
    assert not clock.failed


def test_route_failure_revokes_hold_without_finishing_or_reporting_unplug(make_pipeline):
    from src.audio.hold_input import UNSAFE_INPUT, HoldRouteError

    pipeline, engine = make_pipeline()
    control = MicControl("hold")
    pipeline.start_channel(OUT, play_voice=False, mic_control=control)
    errors = []
    pipeline.channel_lost.connect(lambda direction, msg: errors.append((direction, msg)))
    control.hold(True)
    capture = pipeline._capture_outbound
    capture.on_error(HoldRouteError(UNSAFE_INPUT))
    capture.on_held_pcm(PCM, 1)
    assert control.closed and errors == [(OUT.value, UNSAFE_INPUT)]
    engine.finish_utterance.assert_not_called()
    engine.send_pcm.assert_not_called()
