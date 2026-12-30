"""One pipeline and real economy/playback workers; no audio devices or model files."""

import threading
import time
from dataclasses import replace
from queue import Queue
from unittest.mock import Mock

import pytest

from src.core._split_pipeline import SplitPipeline
from src.core.audio_player import AudioPlayer
from src.core.latency import AudioTrace
from src.core.output_routing import Port, RouteConflictError, RoutingSnapshot, SplitSelection
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline

MIC, GAME = Direction.OUTBOUND, Direction.INBOUND
M = Port(1, "Mic", "microphone", "mic:1", frozenset({"mic"}))
L = Port(4, "Game", "loopback", "game:1", frozenset({"game"}))
C = Port(2, "Remote", "cable", "line:1", frozenset({"line"}))
H = Port(3, "Local", "headphones", "ears:1", frozenset({"ears"}))
SELECT = SplitSelection(M, C, H, L, None)
SCAN = RoutingSnapshot(
    (M, L), (C, H), None, other_audio_idle=True, session_tagged_audio=True, offline_active=True
)
TARGET = {MIC: C.key, GAME: H.key}
ORDERS = [(MIC, GAME), (GAME, MIC)]


def pcm(marker, samples=160):
    return marker.to_bytes(2, "little") * samples


def until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.002)


class Backend:
    configured = True
    warming_up = False

    def start(self):
        pass

    def stop(self):
        pass

    def synthesize(self, text, *, language):
        return pcm(int(text))


class Stream:
    latency = 0.0
    active = False
    closed = False
    fail_write = False

    def __init__(self, driver, key):
        self.driver = driver
        self.key = key
        self.release = threading.Event()
        self.release.set()

    def start(self):
        if self.key == self.driver.fail_start:
            raise OSError("start")
        self.active = True

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True

    def write(self, frames):
        marker = int(frames[0, 0] * 32768)
        if not marker:
            time.sleep(0.002)  # Simulate a paced, pinned stream at idle.
            return False
        if not (frames * 32768 == marker).all() or self.closed:
            self.driver.errors.append("invalid write")
        if self.fail_write:
            raise OSError("unplugged")
        self.driver.writes.put((self.key, marker))  # Already handed off, not retractable.
        if not self.release.wait(5):
            self.driver.errors.append("driver timed out")
        return False


class Driver:
    fail_start = None
    fail_open = None

    def __init__(self):
        self.streams = []
        self.players = []
        self.writes = Queue()
        self.errors = []

    def query_devices(self, key):
        name = {C.key: C.name, H.key: H.name}[key]
        return {"name": name, "max_output_channels": 1, "default_samplerate": 16000}

    def open(self, *, device, **kwargs):
        assert device in TARGET.values()
        if device == self.fail_open:
            raise OSError("open")
        stream = Stream(self, device)
        self.streams.append(stream)
        return stream

    def player(self, key):
        player = AudioPlayer(key)
        self.players.append(player)
        return player

    def expect(self, direction, marker):
        assert self.writes.get(timeout=3) == (TARGET[direction], marker)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    driver = Driver()
    cfg = AppConfigModel(
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
        economy_tts_backend="melo",
        capture_backend="loopback",
        mic_mode="hold",
        input_device=M.key,
        input_device_name=M.name,
        output_device=C.key,
        output_device_name=C.name,
        loopback_device=L.key,
        loopback_device_name=L.name,
        play_game_voice=True,
        play_mic_voice=True,
        vad_enabled=False,
        vad_game_enabled=False,
        aec_enabled=True,
        economy_live_preview=False,
        transcript_logging_enabled=False,
        log_dir=str(tmp_path),
    )
    monkeypatch.setattr(offline, "enabled", lambda: True)
    monkeypatch.setattr("src.engines.pipeline.offline_resources.check_channel", Mock())
    monkeypatch.setattr("src.core.pipeline.configure_logging", Mock())
    monkeypatch.setattr("src.core.pipeline.AudioCapture", lambda *a, **kw: Mock())
    monkeypatch.setattr(
        "src.core.audio_player._sounddevice",
        lambda: Mock(query_devices=driver.query_devices, OutputStream=driver.open),
    )
    pipe = SplitPipeline(cfg, scan=Mock(return_value=SCAN), player_factory=driver.player)
    engine = pipe._engine = EconomyPipelineEngine(
        config=cfg, callbacks=pipe._engine_callbacks(), asr=Backend(), mt=Backend(), tts=Backend()
    )
    try:
        yield pipe, driver
    finally:
        for stream in driver.streams:
            stream.release.set()
        pipe.stop()
        assert pipe.wait_for_outputs(4)
        assert not pipe._lanes and not pipe.active_channels()
        assert all(p.released and not p.queue_size and not p.queued_seconds for p in driver.players)
        assert all(s.closed and not s.active for s in driver.streams)
        assert not driver.errors and driver.writes.empty()
        assert engine._tts_worker is None or not engine._tts_worker.is_alive()


def trace(pipe, d, marker):
    now = time.monotonic()
    return AudioTrace(d, pipe.write_metrics.session(d), marker, now, now, now)


def send(pipe, d, marker, *, timed=False):
    pipe._engine._enqueue_tts(
        d,
        str(marker),
        "en" if d is MIC else "zh",
        trace(pipe, d, marker) if timed else None,
        session=pipe.write_metrics.session(d),
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("voices", [(), (MIC,), (GAME,), (MIC, GAME)])
def test_only_explicit_voice_outputs_open(rig, order, voices):
    pipe, driver = rig
    pipe._config.play_mic_voice = MIC in voices
    pipe._config.play_game_voice = GAME in voices
    pipe.start_routes(SELECT, *order)
    assert pipe._player is pipe._monitor is pipe._ducker is None
    assert [s.key for s in driver.streams] == [TARGET[d] for d in order if d in voices]
    for i, d in enumerate(order, 1):
        pipe._engine_callbacks().on_session_audio(d, pcm(i), pipe.write_metrics.session(d))
        if d in voices:
            driver.expect(d, i)
    assert pipe._tts_playing_until == 0


def test_preflight_and_shared_bypass_never_open_a_stream(rig, monkeypatch):
    pipe, driver = rig
    with pytest.raises(RouteConflictError):
        pipe.start_channel(MIC, play_voice=True)
    with pytest.raises(RouteConflictError):
        pipe.start_routes(replace(SELECT, headphones=C), GAME, MIC)
    monkeypatch.setattr(offline, "enabled", lambda: False)
    with pytest.raises(RouteConflictError):
        pipe.start_routes(SELECT, MIC)
    assert not driver.players


@pytest.mark.parametrize(("first", "second"), ORDERS)
@pytest.mark.parametrize("append", [False, True])
@pytest.mark.parametrize("failure", ["open", "start", "engine", "capture", "rescan", "idle"])
def test_rollback_releases_only_new_resources(rig, monkeypatch, first, second, append, failure):
    pipe, driver = rig
    if append:
        pipe.start_routes(SELECT, first)
        healthy = pipe._lanes[first]
        send(pipe, first, 10)
        driver.expect(first, 10)
    if failure in ("open", "start"):
        setattr(driver, f"fail_{failure}", TARGET[second])
    if failure == "rescan":
        pipe._scan.side_effect = [SCAN, replace(SCAN, outputs=())]
    start = pipe._engine.start_direction

    def start_direction(d, **kwargs):
        if d is second and failure == "engine":
            raise OSError("engine")
        return start(d, **kwargs)

    monkeypatch.setattr(pipe._engine, "start_direction", start_direction)

    def capture(d, *args, **kwargs):
        def on_start():
            if d is second:
                pipe._on_engine_audio(second, pcm(33), trace(pipe, second, 33))
                if not append:
                    pipe._on_engine_audio(first, pcm(34), trace(pipe, first, 34))
                assert all(not lane.player.queue_size for lane in pipe._lanes.values())
                if failure == "capture":
                    raise OSError("capture")
                if failure == "idle":
                    pipe._lanes[second].player.on_error(OSError("lost during start"))

        return Mock(start=on_start)

    monkeypatch.setattr("src.core.pipeline.AudioCapture", capture)
    with pytest.raises((RouteConflictError, OSError)):
        pipe.start_routes(SELECT, *((second,) if append else (first, second)))
    assert pipe.wait_for_outputs(3)
    assert pipe.active_channels() == ([first] if append else [])
    assert set(pipe._engine.active_directions) == set(pipe.active_channels())
    assert all(s.closed for s in driver.streams[int(append) :])
    if append:
        assert pipe._lanes[first] is healthy
        send(pipe, first, 11)
        driver.expect(first, 11)


@pytest.mark.parametrize(("stuck", "healthy"), ORDERS)
def test_blocked_driver_cannot_block_peer_or_reopen_before_release(rig, stuck, healthy):
    pipe, driver = rig
    pipe.start_routes(SELECT, stuck, healthy)
    stream = driver.streams[0]
    stream.release.clear()
    player = pipe._lanes[stuck].player
    pipe._on_engine_audio(stuck, pcm(11, 3200), trace(pipe, stuck, 11))
    driver.expect(stuck, 11)
    pipe._on_engine_audio(stuck, pcm(12), trace(pipe, stuck, 12))
    assert player.queue_size == 1
    send(pipe, healthy, 13, timed=True)
    driver.expect(healthy, 13)
    until(lambda: pipe.write_metrics.snapshot(healthy))
    assert pipe.write_metrics.snapshot(healthy)[0].backlog_ms == 0
    pipe.stop_channel(stuck)
    assert not player.queue_size and not pipe.wait_for_outputs(0)
    with pytest.raises(RouteConflictError, match="release"):
        pipe.start_routes(SELECT, stuck)
    send(pipe, healthy, 14)
    driver.expect(healthy, 14)
    stream.release.set()
    assert pipe.wait_for_outputs(3)
    assert not pipe.write_metrics.snapshot(stuck)
    pipe.start_routes(SELECT, stuck)
    send(pipe, stuck, 15)
    driver.expect(stuck, 15)


def test_emergency_mute_preserves_game_and_blocks_pending_and_future_mic(rig):
    pipe, driver = rig
    pipe.start_routes(SELECT, MIC, GAME)
    for stream in driver.streams:
        stream.release.clear()
    for d, marker in ((MIC, 10), (GAME, 20)):
        pipe._on_engine_audio(d, pcm(marker, 1120), trace(pipe, d, marker))
        driver.expect(d, marker)
        pipe._on_engine_audio(d, pcm(marker + 1), trace(pipe, d, marker + 1))
    pipe.silence_mic()
    assert pipe._mic.closed
    assert pipe._lanes[MIC].player.queue_size == 0
    assert pipe._lanes[GAME].player.queue_size == 1
    pipe._on_engine_audio(MIC, pcm(12), trace(pipe, MIC, 12))
    for stream in driver.streams:
        stream.release.set()
    driver.expect(GAME, 20)
    driver.expect(GAME, 21)
    until(lambda: len(pipe.write_metrics.snapshot(GAME)) == 2)
    assert not pipe.write_metrics.snapshot(MIC)


@pytest.mark.parametrize(("lost", "healthy"), ORDERS)
def test_twenty_disconnects_reject_late_callbacks_and_keep_peer(rig, lost, healthy):
    pipe, driver = rig
    pipe.start_routes(SELECT, lost)
    pipe.start_routes(SELECT, healthy)
    peer = pipe._lanes[healthy]
    callbacks = pipe._engine_callbacks()
    for i in range(20):
        old = pipe._lanes[lost]
        late_error = old.player.on_error
        old_trace = trace(pipe, lost, 100 + i)
        stream = old.player._stream
        if i % 2:
            stream.active = False
        else:
            stream.fail_write = True
            send(pipe, lost, 10 + i)
        until(lambda old=old: old.error is not None)
        if lost is MIC:
            assert pipe._mic.closed
        assert list(pipe.stop_failed()) == [lost]
        assert pipe.wait_for_outputs(3) and stream.closed
        assert pipe._lanes[healthy] is peer
        send(pipe, healthy, 1000 + i, timed=bool(i % 2))
        driver.expect(healthy, 1000 + i)
        assert len(driver.streams) == i + 2
        pipe.start_routes(SELECT, lost)
        assert pipe._lanes[lost].session > old_trace.session
        late_error(OSError("retired"))
        callbacks.on_audio(lost, pcm(43))
        callbacks.on_session_audio(lost, pcm(44), old_trace.session)
        callbacks.on_traced_audio(lost, pcm(45), old_trace)
        callbacks.on_traced_audio(lost, pcm(46), trace(pipe, healthy, 46))
        assert not pipe.stop_failed()
        send(pipe, lost, 2000 + i, timed=not i % 2)
        driver.expect(lost, 2000 + i)
    assert len(driver.streams) == 22


def test_only_local_reference_and_held_mic_still_passes(rig, monkeypatch):
    pipe, driver = rig
    pipe.start_routes(SELECT, MIC, GAME)
    assert pipe._lanes[MIC].player.on_reference is None
    old_reference = pipe._reference
    local = pipe._lanes[GAME].player
    old_push = local.on_reference
    send(pipe, MIC, 41)
    driver.expect(MIC, 41)
    send(pipe, GAME, 42)
    driver.expect(GAME, 42)

    def markers():
        return set(old_reference.read(old_reference.head, 16000) * 32768)

    until(lambda: 42 in markers())
    assert 41 not in markers()
    assert pipe._tts_playing_until == 0
    local._stream.release.clear()
    send(pipe, GAME, 43)
    driver.expect(GAME, 43)
    sent = Mock()
    monkeypatch.setattr(pipe._engine, "send_pcm", sent)
    pipe._mic.hold(True)
    pipe._capture_outbound.on_held_pcm(pcm(80, 960), pipe._mic.stamp())
    sent.assert_called_once()
    assert sent.call_args.args[0] is MIC and sent.call_args.args[1]
    local._stream.release.set()
    pipe.stop_channel(GAME)
    assert pipe._reference is pipe._aec is None
    assert pipe.wait_for_outputs(3)
    pipe.start_routes(SELECT, GAME)
    assert pipe._reference is not old_reference
    old_push([0.5], time.monotonic(), False)
    assert not pipe._reference.read(pipe._reference.head, 16000).any()


def test_mute_during_open_prevents_later_commit(rig, monkeypatch):
    pipe, driver = rig
    original = driver.open

    def mute_during_open(**kwargs):
        pipe.silence_mic()
        return original(**kwargs)

    monkeypatch.setattr(driver, "open", mute_during_open)
    with pytest.raises(RouteConflictError, match="during startup"):
        pipe.start_routes(SELECT, MIC, GAME)
    assert pipe.wait_for_outputs(3) and not pipe.active_channels()


@pytest.mark.parametrize(("lost", "healthy"), ORDERS)
def test_capture_failure_closes_gate_before_owner_stop(rig, lost, healthy):
    pipe, driver = rig
    pipe.start_routes(SELECT, MIC, GAME)
    capture = pipe._capture_outbound if lost is MIC else pipe._capture_inbound
    capture.on_error(OSError("capture"))
    pipe._on_engine_audio(lost, pcm(77), trace(pipe, lost, 77))
    send(pipe, healthy, 78)
    driver.expect(healthy, 78)
    assert list(pipe.stop_failed()) == [lost]
    assert pipe.wait_for_outputs(3)
    pipe.start_routes(SELECT, lost)
    capture.on_error(OSError("late capture error"))
    assert not pipe.stop_failed()
    send(pipe, lost, 79)
    driver.expect(lost, 79)


@pytest.fixture
def watched(rig, monkeypatch):
    from src.audio.pipewire_routes import PipeWireLab

    pipe, driver = rig
    lab = pipe._scan = PipeWireLab({})
    monkeypatch.setattr(PipeWireLab, "__call__", lambda self: SCAN)
    monkeypatch.setattr(AudioPlayer, "pinned_pid", property(lambda self: self.device_id + 100))
    monkeypatch.setattr(
        "src.core.pipeline.AudioCapture",
        lambda d, *a, **kw: Mock(capture_pid=10 if d is MIC else 11),
    )
    lab.bind = Mock(side_effect=lambda requests: requests)
    owner = threading.current_thread()
    lab.startup = Mock()
    lab.periodic = Mock()
    lab.graph = lambda: lab.startup() if threading.current_thread() is owner else lab.periodic()
    lab.subscriptions = []
    lab.initial = Mock()

    def subscribe(notify):
        monitor = Mock()
        monitor.emit = lambda event: notify(monitor, event)
        monitor.start.side_effect = lambda: monitor.emit(lab.initial())
        lab.subscriptions.append(monitor)
        return monitor

    monkeypatch.setattr("src.core._split_pipeline.GraphMonitor", subscribe)
    pipe._engine.send_pcm = Mock()
    pipe._config.aec_enabled = False
    yield pipe, lab, driver
    pipe.stop()
    assert pipe._watcher is None and pipe._graph_monitor is None
    for monitor in lab.subscriptions:
        monitor.close.assert_called_once_with()


def test_named_output_cannot_opt_out_of_graph_proof(rig):
    pipe, driver = rig
    named = replace(H, key="named")
    pipe._scan.return_value = replace(SCAN, outputs=(C, named))
    with pytest.raises(RouteConflictError, match="verifier"):
        pipe.start_routes(replace(SELECT, headphones=named), GAME)
    assert not driver.players


def test_graph_failure_during_start_rolls_back_without_a_watcher(watched):
    pipe, lab, driver = watched
    lab.bind.side_effect = RouteConflictError("invalid links")
    with pytest.raises(RouteConflictError, match="invalid links"):
        pipe.start_routes(SELECT, GAME, MIC)
    assert not pipe.active_channels() and pipe._watcher is None
    assert pipe.wait_for_outputs(3) and all(s.closed for s in driver.streams)


@pytest.mark.parametrize("failure", [RouteConflictError("mirror"), OSError("unreadable")])
def test_runtime_graph_loss_drops_unverified_input_and_closes_both(watched, failure):
    pipe, lab, driver = watched
    entered = threading.Event()
    release = threading.Event()

    def inspect():
        entered.set()
        assert release.wait(3)
        raise failure

    lab.periodic.side_effect = inspect
    pipe.start_routes(SELECT, MIC, GAME)
    try:
        assert entered.wait(2)
        pipe._mic.hold(True)
        pipe._capture_outbound.on_held_pcm(pcm(80), pipe._mic.stamp())
        pipe._capture_inbound.on_pcm(pcm(81))
        assert all(lane.pending for lane in pipe._lanes.values())
    finally:
        release.set()
    until(lambda: all(lane.revoked for lane in pipe._lanes.values()))
    assert pipe._mic.closed and all(not lane.pending for lane in pipe._lanes.values())
    pipe._engine.send_pcm.assert_not_called()
    assert set(pipe.stop_failed()) == {MIC, GAME}
    assert not pipe.active_channels() and not pipe._watcher


def test_capture_waits_for_a_scan_started_after_the_block(watched):
    pipe, lab, _ = watched
    started = Queue()
    release = Queue()

    def inspect():
        started.put(1)
        release.get(timeout=3)
        return Mock()

    lab.periodic.side_effect = inspect
    pipe.start_routes(SELECT, GAME)
    capture = pipe._capture_inbound
    try:
        started.get(timeout=2)
        capture.on_pcm(pcm(30))
        release.put(1)
        started.get(timeout=2)
        capture.on_pcm(pcm(31))
        release.put(1)
        started.get(timeout=2)
        pipe._engine.send_pcm.assert_not_called()
        capture.on_pcm(pcm(32))
        pipe._engine.send_pcm.assert_called_once_with(GAME, pcm(30))
    finally:
        lab.periodic.side_effect = None
        release.put(1)


def test_unlinked_helper_stops_only_affected_lane(watched):
    from src.audio.pipewire_routes import DisconnectedError

    pipe, lab, driver = watched

    def verify(connection):
        if connection.port is C:
            raise DisconnectedError("missing")

    lab.periodic.return_value.bind.side_effect = verify
    pipe.start_routes(SELECT, GAME, MIC)
    until(lambda: pipe._mic.closed)
    assert list(pipe.stop_failed()) == [MIC]
    send(pipe, GAME, 52)
    driver.expect(GAME, 52)
    assert pipe._watcher.is_alive()


def test_stalled_graph_has_bounded_capture_and_does_not_block_silence(watched):
    pipe, lab, _ = watched
    entered = threading.Event()
    release = threading.Event()

    def inspect():
        entered.set()
        assert release.wait(3)
        return Mock()

    lab.periodic.side_effect = inspect
    pipe.start_routes(SELECT, GAME, MIC)
    try:
        assert entered.wait(2)
        for _ in range(9):
            pipe._capture_inbound.on_pcm(pcm(33))
        assert pipe._lanes[GAME].revoked and not pipe._lanes[GAME].pending
        pipe.silence_mic()
        assert pipe._mic.closed
        pipe._engine.send_pcm.assert_not_called()
    finally:
        release.set()


@pytest.mark.parametrize("where", ["spawn", "initial", "snapshot", "handoff"])
def test_event_startup_requires_two_matching_views_and_live_reader(watched, where):
    pipe, lab, _ = watched
    fault = RouteConflictError("no event proof")
    if where == "spawn":
        lab.initial.side_effect = fault
    elif where == "initial":
        lab.initial.return_value.bind.side_effect = fault
    elif where == "snapshot":
        lab.startup.return_value.bind.side_effect = fault
    else:

        def lose_reader():
            lab.subscriptions[0].emit(fault)
            return Mock()

        lab.startup.side_effect = lose_reader
    with pytest.raises(RouteConflictError):
        pipe.start_routes(SELECT, GAME, MIC)
    assert not pipe.active_channels() and pipe.wait_for_outputs(3)
    assert pipe._graph_monitor is None and pipe._event_graph is None
    lab.subscriptions[0].close.assert_called_once_with()
    pipe._engine.send_pcm.assert_not_called()


@pytest.mark.parametrize("first, second", ORDERS)
def test_event_subscription_spans_append_retire_and_restart(watched, first, second):
    pipe, lab, driver = watched
    pipe.start_routes(SELECT, first)
    monitor = lab.subscriptions[0]
    pipe.start_routes(SELECT, second)
    pipe.stop_channel(first)
    assert pipe.wait_for_outputs(3)
    monitor.close.assert_not_called()
    monitor.emit(Mock())
    send(pipe, second, 54)
    driver.expect(second, 54)
    pipe.start_routes(SELECT, first)
    assert lab.subscriptions == [monitor] and pipe._monitor is None
    pipe.stop_channel(first)
    pipe.stop_channel(second)
    monitor.close.assert_called_once_with()
    assert pipe.wait_for_outputs(3)
    pipe.start_routes(SELECT, second)
    monitor.emit(OSError("late EOF"))
    assert len(lab.subscriptions) == 2 and not pipe.stop_failed()
    send(pipe, second, 55)
    driver.expect(second, 55)


def test_event_loss_during_append_also_revokes_original_session(watched):
    pipe, lab, _ = watched
    pipe.start_routes(SELECT, GAME)
    monitor = lab.subscriptions[0]
    lab.startup.side_effect = lambda: monitor.emit(OSError("EOF")) or Mock()
    with pytest.raises(RouteConflictError):
        pipe.start_routes(SELECT, MIC)
    assert pipe._lanes[GAME].revoked
    assert list(pipe.stop_failed()) == [GAME]
    monitor.close.assert_called_once_with()


@pytest.mark.parametrize("failure", ["short_link", "eof", "stalled"])
def test_events_can_revoke_but_never_clear_unverified_input(watched, failure):
    pipe, lab, _ = watched
    gate = threading.Event()
    entered = threading.Event()

    def inspect():
        entered.set()
        assert gate.wait(3)
        return Mock()

    lab.periodic.side_effect = inspect
    pipe.start_routes(SELECT, GAME, MIC)
    monitor = lab.subscriptions[0]
    try:
        assert entered.wait(2)
        pipe._capture_inbound.on_pcm(pcm(20))
        monitor.emit(Mock())
        pipe._capture_inbound.on_pcm(pcm(21))
        assert len(pipe._lanes[GAME].pending) == 2
        if failure == "short_link":
            event = Mock()
            event.bind.side_effect = RouteConflictError("mirror")
            monitor.emit(event)
            monitor.emit(Mock())  # link already gone before the next snapshot
        elif failure == "eof":
            monitor.emit(OSError("EOF"))
        else:
            monitor.sync.side_effect = RouteConflictError("stalled")
            gate.set()
            until(lambda: pipe._mic.closed)
        assert all(lane.revoked and not lane.pending for lane in pipe._lanes.values())
        pipe._engine.send_pcm.assert_not_called()
    finally:
        gate.set()
    assert set(pipe.stop_failed()) == {GAME, MIC}


def test_event_disconnect_preserves_only_verified_peer(watched):
    from src.audio.pipewire_routes import DisconnectedError

    pipe, lab, driver = watched
    pipe.start_routes(SELECT, MIC, GAME)
    event = Mock()
    event.bind.side_effect = [None, DisconnectedError("missing"), None, None]
    lab.subscriptions[0].emit(event)
    assert event.bind.call_count == 4 and list(pipe.stop_failed()) == [MIC]
    send(pipe, GAME, 56)
    driver.expect(GAME, 56)
