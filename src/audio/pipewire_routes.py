"""Shared read-only graph parsing and private mono null-device lab checks.

Only the graph constructor is shared with microphone capture. The lab supplies roles. No hardware, bridges,
application capture or arbitrary desktop graphs are admitted. Only an explicitly
pinned, single native recorder may consume the virtual cable monitor.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from src.audio.application_capture import _graph
from src.core.output_routing import Port, Role, RouteConflictError, RoutingSnapshot
from src.utils import offline


class DisconnectedError(RouteConflictError):
    """Missing link or helper; only safe to isolate after checking the other route."""


@dataclass(frozen=True)
class CableReceiver:
    """Lab-owned, already linked native recorder; not an application allowlist."""

    cable: Port
    pid: int
    generation: tuple[int, ...]


@dataclass(frozen=True)
class Connection:
    port: Port
    pid: int
    # Helper node, its client, output port, input port and link serials.
    generation: tuple[int, ...] = ()
    receiver: CableReceiver | None = None


def _number(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise RouteConflictError("invalid PipeWire identifier")
    return value


class Graph:
    def __init__(self, objects: list[dict[str, Any]]) -> None:
        self.nodes: dict[int, dict[str, Any]] = {}
        self.clients: dict[int, dict[str, Any]] = {}
        self.ports: dict[int, dict[str, Any]] = {}
        self.links: list[tuple[int, int, dict[str, Any], str]] = []
        tables = {"Node": self.nodes, "Client": self.clients, "Port": self.ports}
        ids: set[int] = set()
        serials: set[int] = set()
        cookies = []
        for obj in objects:
            if not isinstance(obj, dict) or not isinstance(obj.get("type"), str):
                raise RouteConflictError("incomplete PipeWire graph")
            kind = obj["type"].removeprefix("PipeWire:Interface:")
            info = obj.get("info")
            if kind == "Core" and obj.get("id") == 0 and isinstance(info, dict):
                cookies.append(_number(info.get("cookie")))
            if kind not in tables and kind != "Link":
                continue
            index = _number(obj.get("id"))
            props = info.get("props") if isinstance(info, dict) else None
            if not isinstance(props, dict):
                raise RouteConflictError("incomplete PipeWire properties")
            serial = _number(props.get("object.serial"))
            if index in ids or serial in serials:
                raise RouteConflictError("ambiguous PipeWire identity")
            ids.add(index)
            serials.add(serial)
            if kind == "Link":
                source = _number(props.get("link.output.node"))
                target = _number(props.get("link.input.node"))
                self.links.append((source, target, props, obj["info"].get("state", "")))
            else:
                tables[kind][index] = props
        if len(cookies) != 1:
            raise RouteConflictError("ambiguous PipeWire server")
        self.cookie = cookies[0]
        if any(a not in self.nodes or b not in self.nodes for a, b, _, _ in self.links):
            raise RouteConflictError("dangling PipeWire link")

    def endpoint(self, role: Role, key: str) -> tuple[int, Port]:
        name = key.removesuffix(".monitor") if role == "loopback" else key
        if not name.strip() or (role == "loopback" and name == key):
            raise RouteConflictError("explicit monitor required")
        found = [i for i, props in self.nodes.items() if props.get("node.name") == name]
        if not found:
            raise DisconnectedError("missing endpoint")
        if len(found) != 1:
            raise RouteConflictError("ambiguous endpoint")
        node = found[0]
        props = self.nodes[node]
        expected = "Audio/Source/Virtual" if role == "microphone" else "Audio/Sink"
        if (
            props.get("media.class") != expected
            or props.get("factory.name") != "support.null-audio-sink"
        ):
            raise RouteConflictError("not a lab endpoint")
        path = f"pw:{self.cookie}:{props['object.serial']}"
        # A sink and its monitor are one signal path, not separate devices.
        return node, Port(key, key, role, f"{path}:{node}", frozenset({path}))

    def _helper(self, pid: int, capture: bool) -> tuple[int, int]:
        matches = []
        for node, props in self.nodes.items():
            client = self.clients.get(props.get("client.id", -1), {})
            if pid not in (
                props.get("application.process.id"),
                client.get("application.process.id"),
            ):
                continue
            if client.get("application.process.id") != pid:
                raise RouteConflictError("unknown helper owner")
            if capture:
                valid = (
                    props.get("media.class") == "Stream/Input/Audio"
                    and props.get("client.api") == "pipewire-pulse"
                    and props.get("application.process.id") == pid
                )
            else:
                valid = (
                    props.get("media.class") == "Stream/Output/Audio"
                    and client.get("pipewire.sec.pid") == pid
                    and props.get("application.process.id", pid) == pid
                    and str(props.get("node.name", "")).startswith("soundferry-output-")
                )
            if not valid:
                raise RouteConflictError("helper identity mismatch")
            matches.append((node, _number(client.get("object.serial"))))
        if not matches:
            raise DisconnectedError("helper not present")
        if len(matches) != 1:
            raise RouteConflictError("ambiguous helper")
        return matches[0]

    def _port_serials(
        self, source: int, target: int, link: dict[str, Any], *, monitor: bool
    ) -> tuple[int, ...]:
        serials = []
        for end, index, direction in (("output", source, "out"), ("input", target, "in")):
            port = self.ports.get(_number(link.get(f"link.{end}.port")), {})
            if (
                _number(port.get("node.id")) != index
                or port.get("port.direction") != direction
                or port.get("audio.channel") != "MONO"
            ):
                raise RouteConflictError("unverified mono port")
            if monitor and end == "output" and port.get("port.monitor") is not True:
                raise RouteConflictError("not a monitor port")
            serials.append(_number(port.get("object.serial")))
        return tuple(serials)

    def receiver(self, cable: Port, pid: int) -> CableReceiver:
        """Pin the intended consumer before opening any business output."""
        if cable.role != "cable" or not isinstance(cable.key, str):
            raise RouteConflictError("receiver requires the virtual cable")
        node, current = self.endpoint("cable", cable.key)
        if current != cable:
            raise RouteConflictError("cable changed")
        consumers = [edge for edge in self.links if edge[0] == node]
        if not consumers:
            raise DisconnectedError("cable receiver disconnected")
        if len(consumers) != 1:
            raise RouteConflictError("unexpected monitor consumer")
        _, target, link, state = consumers[0]
        props = self.nodes[target]
        client_id = _number(props.get("client.id"))
        client = self.clients.get(client_id, {})
        if (
            _number(client.get("pipewire.sec.pid")) != _number(pid)
            or _number(client.get("application.process.id")) != pid
            or _number(props.get("application.process.id", pid)) != pid
            or props.get("media.class") != "Stream/Input/Audio"
            or props.get("stream.capture.sink") is not True
            or props.get("target.object") != cable.key
            or props.get("node.dont-fallback") is not True
            or props.get("node.dont-reconnect") is not True
            or sum(p.get("pipewire.sec.pid") == pid for p in self.clients.values()) != 1
            or sum(p.get("client.id") == client_id for p in self.nodes.values()) != 1
            or sum(target in edge[:2] for edge in self.links) != 1
        ):
            raise RouteConflictError("unverified cable receiver")
        ports = self._port_serials(node, target, link, monitor=True)
        if state != "active":
            raise DisconnectedError("inactive cable receiver")
        generation = (
            props["object.serial"],
            client["object.serial"],
            *ports,
            link["object.serial"],
        )
        return CableReceiver(cable, pid, generation)

    def bind(self, request: Connection) -> Connection:
        selected = request.port
        if not isinstance(selected.key, str) or selected.role is None:
            raise RouteConflictError("named lab endpoint required")
        capture = selected.role in ("microphone", "loopback")
        helper, client_serial = self._helper(_number(request.pid), capture)
        edges = [link for link in self.links if helper in link[:2]]
        if not edges:
            raise DisconnectedError("unlinked helper")
        if len(edges) != 1:
            raise RouteConflictError("helper mixed or mirrored")
        try:
            node, current = self.endpoint(selected.role, selected.key)
        except DisconnectedError as exc:
            raise RouteConflictError("helper connected after endpoint loss") from exc
        source, target, link, state = edges[0]
        expected = (node, helper) if capture else (helper, node)
        if current != selected or (source, target) != expected:
            raise RouteConflictError("route changed")
        if state != "active":
            raise DisconnectedError("inactive link")
        # An opt-in receiver must be the only consumer, with the same client,
        # node, ports and Link as before playback. Never learn it on the fly.
        receiver = request.receiver
        for a, b, _, _ in self.links:
            if a == node and b != helper and receiver is None:
                raise RouteConflictError("unexpected monitor consumer")
            if (
                b == node
                and a != helper
                and (
                    not capture
                    or self.nodes[a].get("media.class") != "Stream/Output/Audio"
                    or any(dst == a or (src == a and dst != node) for src, dst, _, _ in self.links)
                )
            ):
                raise RouteConflictError("unexpected feeder")
        if receiver is not None and (
            receiver.cable != current or self.receiver(current, receiver.pid) != receiver
        ):
            raise RouteConflictError("cable receiver changed")
        ports = self._port_serials(source, target, link, monitor=selected.role == "loopback")
        generation = (
            self.nodes[helper]["object.serial"],
            client_serial,
            *ports,
            link["object.serial"],
        )
        actual = Connection(current, request.pid, generation, receiver)
        if request.generation and request != actual:
            raise RouteConflictError("connection replaced")
        return actual


class PipeWireLab:
    """Opt-in lab fixture. Only call on the serial worker or the graph watcher."""

    def __init__(
        self, endpoints: dict[Role, str], *, receiver: CableReceiver | None = None
    ) -> None:
        self._endpoints = endpoints.copy()
        self._receiver = receiver

    def graph(self) -> Graph:
        return Graph(_graph(timeout=0.25))

    def __call__(self) -> RoutingSnapshot:
        graph = self.graph()
        inputs: list[Port] = []
        outputs: list[Port] = []
        for role, key in self._endpoints.items():
            try:
                _, port = graph.endpoint(role, key)
            except DisconnectedError:
                continue
            (inputs if role in ("microphone", "loopback") else outputs).append(port)
        return RoutingSnapshot(
            tuple(inputs),
            tuple(outputs),
            None,
            other_audio_idle=True,
            session_tagged_audio=True,
            offline_active=offline.enabled(),
        )

    def bind(self, requests: tuple[Connection, ...]) -> tuple[Connection, ...]:
        receiver = self._receiver
        if receiver is not None and any(r.pid == receiver.pid for r in requests):
            raise RouteConflictError("receiver overlaps a pipeline helper")
        prepared = []
        for request in requests:
            expected = receiver if request.port.role == "cable" else None
            if request.generation or request.receiver is not None:
                if request.receiver != expected:
                    raise RouteConflictError("unexpected receiver selection")
                prepared.append(request)
            else:
                prepared.append(replace(request, receiver=expected))
        deadline = time.monotonic() + 1.0
        while True:
            graph = self.graph()
            try:
                return tuple(graph.bind(request) for request in prepared)
            except DisconnectedError:
                # parec returns from spawn before the policy manager links it.
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.025)
