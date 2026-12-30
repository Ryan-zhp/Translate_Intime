"""Private single-instance routing experiment. Not an application entry point.

Start/stop and fault collection belong to one serial owner, never the Qt thread.
The harness must supply the topology and the player factory. No platform currently
provides continuous topology proof; do not select this pipeline from settings.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from src.audio.pipewire_monitor import GraphMonitor
from src.audio.pipewire_routes import Connection, DisconnectedError, Graph, PipeWireLab
from src.core.audio_player import AudioPlayer
from src.core.echo_canceller import EchoCanceller, PlaybackReference
from src.core.latency import AudioTrace
from src.core.mic_control import MicControl
from src.core.output_routing import (
    Port,
    RouteConflictError,
    RoutingSnapshot,
    SplitPlan,
    SplitSelection,
    plan_outputs,
)
from src.core.pipeline import TranslationPipeline
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.utils import offline

_MIC, _GAME = Direction.OUTBOUND, Direction.INBOUND


@dataclass(eq=False)
class _Lane:
    port: Port | None
    player: AudioPlayer | None = None
    session: int | None = None  # None while preparing or after revocation
    connections: tuple[Connection, ...] = ()
    pending: list[tuple[bytes, int]] = field(default_factory=list)
    verified: int = 0
    revoked: bool = False
    error: Exception | None = None


class SplitPipeline(TranslationPipeline):
    _shared_playback = False

    def __init__(
        self,
        config: AppConfigModel,
        *,
        scan: Callable[[], RoutingSnapshot],
        player_factory: Callable[[int | str], AudioPlayer],
    ) -> None:
        super().__init__(config)
        self._scan = scan
        self._graph_monitor: GraphMonitor | None = None
        self._event_graph: Graph | None = None
        self._watch_stop = threading.Event()
        self._watcher: threading.Thread | None = None
        self._player_factory = player_factory
        self._plan: SplitPlan | None = None
        self._lanes: dict[Direction, _Lane] = {}
        self._closing: list[tuple[Port, AudioPlayer, threading.Thread]] = []

    def start_channel(self, direction: Direction, **kwargs: object) -> None:
        raise RouteConflictError("use start_routes with explicit selections")

    def _preflight(self, active: frozenset[Direction], selection: SplitSelection) -> SplitPlan:
        if not offline.enabled():
            raise RouteConflictError("offline policy not active")
        plan = plan_outputs(
            self._config, active, selection=selection, snapshot=self._scan(), current=self._plan
        )
        if not isinstance(plan, SplitPlan):
            raise RouteConflictError("split plan required")
        if not isinstance(self._scan, PipeWireLab) and any(
            port is not None and (not isinstance(port, Port) or not isinstance(port.key, int))
            for port in (plan.microphone, plan.game_source, plan.cable, plan.headphones)
        ):
            raise RouteConflictError("named endpoints require the PipeWire lab verifier")
        return plan

    def start_routes(self, selection: SplitSelection, *directions: Direction) -> None:
        if (
            not directions
            or len(set(directions)) != len(directions)
            or any(d in self._lanes for d in directions)
        ):
            raise RouteConflictError("expected new directions")
        active = frozenset(self._lanes).union(directions)
        plan = self._preflight(active, selection)
        self.wait_for_outputs(0)
        for port in (plan.microphone, plan.game_source, plan.cable, plan.headphones):
            if isinstance(port, Port) and any(
                port.key == old.key or port.identity == old.identity or port.paths == old.paths
                for old, _, _ in self._closing
            ):
                raise RouteConflictError("previous output release not confirmed")

        self._input_device = self._config.input_device
        self._output_device = self._config.output_device
        self._loopback_device = self._config.loopback_device
        staged = {d: _Lane(plan.output_for(d)) for d in directions}
        with self._mic_output_lock:
            self._lanes.update(staged)
        try:
            for d, lane in staged.items():
                if lane.port is not None:
                    self._open(d, lane)
            for d, lane in staged.items():
                super().start_channel(
                    d,
                    play_voice=lane.player is not None,
                    application=selection.application if d is _GAME else None,
                )
            if self._preflight(active, selection) != plan:
                raise RouteConflictError("topology changed during startup")
            if isinstance(self._scan, PipeWireLab):
                self._bind_graph(self._scan, plan, staged)
            with self._mic_output_lock:
                if any(lane.revoked for lane in self._lanes.values()) or (
                    _MIC in active and (self._mic is None or self._mic.closed)
                ):
                    raise RouteConflictError("channel failed during startup")
                self._attach_reference()
                for d, lane in staged.items():
                    lane.session = self.write_metrics.session(d)
                self._plan = plan
        except Exception:
            # None of these lanes has admitted input or enqueued business audio.
            for d in reversed(directions):
                super().stop_channel(d)
                self.write_metrics.reset(d)
            for d in reversed(directions):
                self._retire(d)
            raise

    def _bind_graph(
        self, lab: PipeWireLab, plan: SplitPlan, staged: dict[Direction, _Lane]
    ) -> None:
        # Bind real child processes, not stream names. A second start must also
        # prove the original connections have not changed in the meantime.
        requests: list[Connection] = []
        for d, lane in self._lanes.items():
            if d not in staged:
                requests.extend(lane.connections)
                continue
            capture = self._capture_outbound if d is _MIC else self._capture_inbound
            source = plan.microphone if d is _MIC else plan.game_source
            if capture is None or not isinstance(source, Port):
                raise RouteConflictError("missing named capture")
            requests.append(Connection(source, capture.capture_pid or 0))
            if lane.port is not None and lane.player is not None:
                requests.append(Connection(lane.port, lane.player.pinned_pid or 0))
        if len({r.pid for r in requests}) != len(requests):
            raise RouteConflictError("duplicate helper")
        bound = lab.bind(tuple(requests))
        # Keep one subscription across appends. No gap for the original lane,
        # and no audio for the new one before both views agree on all serials.
        if self._graph_monitor is None:
            self._graph_monitor = GraphMonitor(self._on_graph)
            self._graph_monitor.start()
        monitor = self._graph_monitor
        try:
            snapshot = lab.graph()
            monitor.sync(snapshot)
        except Exception as exc:
            self._on_graph(monitor, exc)
            raise
        for connection in bound:
            snapshot.bind(connection)
        with self._mic_output_lock:
            if self._event_graph is None:
                raise RouteConflictError("no live PipeWire subscription")
            for connection in bound:
                self._event_graph.bind(connection)
            bindings = iter(bound)
            for lane in self._lanes.values():
                items: tuple[Connection, ...] = (next(bindings),)
                if lane.player is not None:
                    items += (next(bindings),)
                lane.connections = items
        if self._watcher is None:
            self._watch_stop.clear()
            watcher = threading.Thread(
                target=self._watch_graph, args=(lab, monitor), name="split-graph", daemon=True
            )
            watcher.start()
            self._watcher = watcher

    @staticmethod
    def _faults(graph: Graph, lanes: dict[Direction, _Lane]) -> dict[Direction, Exception]:
        faults: dict[Direction, Exception] = {}
        try:
            for d, lane in lanes.items():
                for connection in lane.connections:
                    try:
                        graph.bind(connection)
                    except DisconnectedError as exc:
                        faults[d] = exc
        except Exception as exc:
            return dict.fromkeys(lanes, exc)
        return faults

    def _on_graph(self, monitor: GraphMonitor, event: Graph | Exception) -> None:
        # Parsing, subprocess waits and checkpoint waits all happen outside
        # this lock. An event can revoke a staged binding, never release PCM.
        with self._mic_output_lock:
            if monitor is not self._graph_monitor:
                return
            lanes = {d: lane for d, lane in self._lanes.items() if not lane.revoked}
            if isinstance(event, Exception):
                self._event_graph = None
                faults = dict.fromkeys(lanes, event)
            else:
                self._event_graph = event
                faults = self._faults(event, lanes)
            for d, exc in faults.items():
                lanes[d].error = exc
                self._revoke(d, lanes[d])

    def _watch_graph(self, lab: PipeWireLab, monitor: GraphMonitor) -> None:
        while not self._watch_stop.wait(0.05):
            with self._mic_output_lock:
                live = {d: lane for d, lane in self._lanes.items() if lane.session is not None}
                # Only blocks present *before* this scan can be cleared by it.
                # The capture thread may drain a previously verified prefix.
                counts = {d: len(lane.pending) - lane.verified for d, lane in live.items()}
            if not live:
                continue
            # Do not hold the admission lock across pw-dump. A local disconnect
            # is isolated only if the rest of the same snapshot checks out.
            try:
                graph = lab.graph()
                monitor.sync(graph)
            except Exception as exc:
                self._on_graph(monitor, exc)
                return
            faults = self._faults(graph, live)
            with self._mic_output_lock:
                if live != {d: lane for d, lane in self._lanes.items() if lane.session is not None}:
                    # No release or revocation on evidence from another group.
                    continue
                for d, lane in live.items():
                    if d in faults:
                        lane.error = faults[d]
                        self._revoke(d, lane)
                    else:
                        lane.verified += counts[d]

    def _open(self, direction: Direction, lane: _Lane) -> None:
        assert lane.port is not None
        player = lane.player = self._player_factory(lane.port.key)
        player.expected_device_name = lane.port.name
        player.on_error = lambda exc: self._fail(direction, lane, exc)
        player.pin_output()
        player.start()

    def _resolve_loopback_device(self) -> int | str:
        # The split preflight validated this exact port. Never auto-select a monitor.
        if self._loopback_device is None:
            raise RouteConflictError("missing loopback")
        return self._loopback_device

    def _validate_feedback_routes(self, direction: Direction) -> None:
        # Only disjoint paths are accepted by plan_outputs; no shared-mode heuristics.
        self._inbound_route_checked = True

    def _attach_reference(self) -> None:
        game = self._lanes.get(_GAME)
        if not game or not game.player or _MIC not in self._lanes or not self._config.aec_enabled:
            return
        reference = PlaybackReference(origin=time.monotonic())
        self._aec = EchoCanceller(reference)
        self._reference = reference
        # Bind the object, not a lookup of a future session's reference.
        game.player.on_reference = reference.push

    def _revoke(self, direction: Direction, lane: _Lane) -> None:
        # Under the admission lock; never wait for a driver or join here.
        lane.revoked = True
        lane.pending.clear()
        lane.verified = 0
        if lane.session is not None:
            self.write_metrics.reset(direction)
            lane.session = None
        if direction is _MIC and self._mic is not None:
            self._mic.close()
        if lane.player is not None:
            lane.player.discard_pending()
        game = self._lanes.get(_GAME)
        if game and game.player:
            game.player.on_reference = None
        self._aec = None
        self._reference = None

    def _fail(self, direction: Direction, lane: _Lane, exc: Exception) -> None:
        with self._mic_output_lock:
            if self._lanes.get(direction) is lane and lane.error is None:
                lane.error = exc
                self._revoke(direction, lane)

    def _on_capture_error(self, direction: Direction, exc: Exception) -> None:
        lane = self._lanes.get(direction)
        if lane is not None:
            self._fail(direction, lane, exc)

    def stop_failed(self) -> dict[Direction, Exception]:
        """Owner-side teardown; do not stop a player from its own callback."""
        with self._mic_output_lock:
            errors = {d: lane.error for d, lane in self._lanes.items() if lane.error is not None}
        for direction in errors:
            self.stop_channel(direction)
        return errors

    def silence_mic(self) -> None:
        with self._mic_output_lock:
            if lane := self._lanes.get(_MIC):
                self._revoke(_MIC, lane)

    def _retire(self, direction: Direction) -> None:
        with self._mic_output_lock:
            lane = self._lanes[direction]
            self._revoke(direction, lane)
            del self._lanes[direction]
            monitor = None
            if not self._lanes:
                monitor, self._graph_monitor = self._graph_monitor, None
                self._event_graph = None
        if monitor is not None:
            self._watch_stop.set()
            monitor.close()
        if not self._lanes and self._watcher is not None:
            self._watch_stop.set()
            self._watcher.join()
            self._watcher = None
        if lane.player is not None and lane.port is not None:
            lane.player.on_error = None
            worker = threading.Thread(target=lane.player.stop, name="split-close", daemon=True)
            self._closing.append((lane.port, lane.player, worker))
            worker.start()

    def wait_for_outputs(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        for _, _, worker in self._closing:
            worker.join(max(0, deadline - time.monotonic()))
        self._closing = [
            entry for entry in self._closing if entry[2].is_alive() or not entry[1].released
        ]
        return not self._closing

    def stop_channel(self, direction: Direction) -> None:
        if direction not in self._lanes:
            return
        self._retire(direction)
        super().stop_channel(direction)
        if not self._lanes:
            self._plan = None
        elif self._plan is not None:
            if direction is _MIC:
                self._plan = replace(self._plan, microphone=None, mic_mode=None, cable=None)
            else:
                self._plan = replace(self._plan, game_source=None, headphones=None)

    def _checked_blocks(
        self, direction: Direction, pcm: bytes, stamp: int = 0
    ) -> list[tuple[bytes, int]]:
        # No inference or driver calls in the graph watcher. The capture thread
        # delivers the cleared prefix in order, never a block from an ongoing scan.
        with self._mic_output_lock:
            lane = self._lanes.get(direction)
            if lane is None or lane.session is None:
                return []
            if not lane.connections:
                return [(pcm, stamp)]  # numeric simulated driver
            ready = lane.pending[: lane.verified]
            del lane.pending[: lane.verified]
            lane.verified = 0
            if len(lane.pending) >= 8:
                lane.error = RouteConflictError("capture verification stalled")
                self._revoke(direction, lane)
                return []
            lane.pending.append((pcm, stamp))
            return ready

    def _mic_pcm(self, control: MicControl, pcm: bytes, stamp: int = 0) -> None:
        if control is self._mic and not control.closed:
            for block, sequence in self._checked_blocks(_MIC, pcm, stamp):
                super()._mic_pcm(control, block, sequence)

    def _engine_direct_pcm(self, direction: Direction, pcm: bytes) -> None:
        if direction is _MIC:  # continuous mic already checked in _mic_pcm
            super()._engine_direct_pcm(direction, pcm)
            return
        lane = self._lanes.get(direction)
        for block, _ in self._checked_blocks(direction, pcm):
            if lane is not None and not lane.revoked and self._lanes.get(direction) is lane:
                super()._engine_direct_pcm(direction, block)

    def _on_engine_audio(
        self,
        direction: Direction,
        data: bytes,
        trace: AudioTrace | None = None,
        *,
        session: int | None = None,
    ) -> None:
        if trace is not None:
            if trace.direction is not direction:
                return
            session = trace.session
        if not data or type(session) is not int or not isinstance(direction, Direction):
            return
        with self._mic_output_lock:
            lane = self._lanes.get(direction)
            if (
                lane is None
                or lane.player is None
                or lane.session != session
                or self.write_metrics.session(direction) != session
                or (direction is _MIC and (self._mic is None or self._mic.closed))
            ):
                return
            player = lane.player
            backlog = round(player.queued_seconds * 1000)
            player.play(
                data,
                game=direction is _GAME,
                on_first_write=(lambda: self.write_metrics.record(trace, backlog))
                if trace
                else None,
            )
