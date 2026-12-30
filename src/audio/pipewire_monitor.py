"""Read-only PipeWire event evidence, not a server-side routing lock."""

from __future__ import annotations

import json
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Iterator
from typing import IO, Any

from src.audio.pipewire_checkpoint import ClientMarker
from src.audio.pipewire_routes import Graph
from src.core.output_routing import RouteConflictError

_MAX_BATCH = 4 * 1024 * 1024
_MAX_OBJECTS = 4096


def _batches(stream: IO[bytes]) -> Iterator[list[dict[str, Any]]]:
    # pw-dump -m -N writes one pretty-printed array per update. Only the
    # top-level closing bracket starts in column zero. Bound partial lines too.
    data = bytearray()
    while line := stream.readline(_MAX_BATCH + 1 - len(data)):
        data.extend(line)
        if len(data) > _MAX_BATCH:
            raise RouteConflictError("oversized PipeWire event")
        if line.rstrip() != b"]":
            continue
        batch = json.loads(data)
        if not isinstance(batch, list) or not batch or not all(isinstance(o, dict) for o in batch):
            raise RouteConflictError("invalid PipeWire event")
        yield batch
        data.clear()
    raise RouteConflictError("PipeWire event stream ended")


class _Registry:
    """Reconstruct graph evidence, without coalescing short-lived links away."""

    def __init__(self) -> None:
        self.objects: dict[int, dict[str, Any]] = {}

    def update(self, batch: list[dict[str, Any]]) -> Iterator[Graph]:
        initial = not self.objects
        dirty = False
        for obj in batch:
            index = obj.get("id")
            if type(index) is not int or index < 0 or (initial and index in self.objects):
                raise RouteConflictError("invalid PipeWire event identity")
            previous = self.objects.get(index)
            if "info" in obj and obj["info"] is None and "type" not in obj:
                if initial or index == 0 or previous is None:
                    raise RouteConflictError("unexpected PipeWire removal")
                del self.objects[index]
            else:
                kind = obj.get("type")
                if not isinstance(kind, str) or (previous and previous["type"] != kind):
                    raise RouteConflictError("unexpected PipeWire object")
                if previous and kind in (
                    "PipeWire:Interface:Link",
                    "PipeWire:Interface:Node",
                    "PipeWire:Interface:Port",
                    "PipeWire:Interface:Client",
                    "PipeWire:Interface:Core",
                ):
                    info = obj.get("info")
                    if not isinstance(info, dict):
                        raise RouteConflictError("incomplete PipeWire update")
                    obj = {**obj, "info": {**previous["info"], **info}}
                self.objects[index] = obj
                if len(self.objects) > _MAX_OBJECTS:
                    raise RouteConflictError("oversized PipeWire registry")
                if not initial and kind == "PipeWire:Interface:Link":
                    yield Graph(list(self.objects.values()))
                    dirty = False
                    continue
            dirty = True
        if dirty:
            yield Graph(list(self.objects.values()))


class GraphMonitor:
    """One subscription for a recorder or a group of private lab streams."""

    def __init__(self, notify: Callable[[GraphMonitor, Graph | Exception], None]) -> None:
        self._notify = notify
        self._changed = threading.Condition()
        self._marker: ClientMarker | None = None
        self._complete: Graph | None = None
        self._seen: deque[int] = deque(maxlen=64)
        self._cookie: int | None = None
        self._closed = False
        self._failure: Exception | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread = threading.Thread(target=self._read, name="pipewire-events", daemon=True)

    def start(self) -> None:
        self._proc = subprocess.Popen(
            ["stdbuf", "-oL", "pw-dump", "-m", "-N"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread.start()
        with self._changed:
            self._wait(lambda: self._cookie is not None, 1.0)

    def _wait(self, ready: Callable[[], bool], timeout: float) -> None:
        if not self._changed.wait_for(lambda: self._closed or self._failure or ready(), timeout):
            raise RouteConflictError("PipeWire event stream stalled")
        if self._closed or self._failure:
            raise RouteConflictError("PipeWire event stream unavailable") from self._failure

    def sync(self, snapshot: Graph) -> None:
        # A fresh pw-dump is itself a new client. Require its serial (or a
        # newer concurrent dump in the snapshot) in the event stream before
        # releasing input. Silence or unrelated events alone are not proof.
        assert self._proc is not None
        marker = max(
            (
                p["object.serial"]
                for p in snapshot.clients.values()
                if p.get("application.name") == "pw-dump"
                and p.get("pipewire.sec.pid") != self._proc.pid
            ),
            default=None,
        )
        with self._changed:
            if marker is None or self._cookie != snapshot.cookie:
                raise RouteConflictError("missing PipeWire event checkpoint")
            self._wait(lambda: marker in self._seen, 0.25)

    def confirm(self) -> None:
        """Fence a captured block against this subscription, not a previous scan."""
        with self._changed:
            if self._closed or self._failure or self._cookie is None:
                raise RouteConflictError("PipeWire event stream unavailable")
            if self._marker is None:
                self._marker = ClientMarker()
            marker = self._marker
            token = marker.publish()
            self._wait(
                lambda: self._complete is not None and marker.observed(self._complete, token),
                0.08,
            )

    def _read(self) -> None:
        assert self._proc and self._proc.stdout
        registry = _Registry()
        try:
            for batch in _batches(self._proc.stdout):
                complete = None
                for graph in registry.update(batch):
                    if self._cookie is not None and graph.cookie != self._cookie:
                        raise RouteConflictError("PipeWire server changed")
                    self._notify(self, graph)
                    complete = graph
                # A marker can precede a bad link within this very batch. Do
                # not wake the capture worker until all changes were checked.
                if complete is not None:
                    with self._changed:
                        if self._closed:
                            return
                        self._complete = complete
                        self._cookie = complete.cookie
                        for props in complete.clients.values():
                            if props.get("application.name") == "pw-dump":
                                self._seen.append(props["object.serial"])
                        self._changed.notify_all()
        except Exception as exc:
            with self._changed:
                if self._closed:
                    return
                self._failure = exc
                self._changed.notify_all()
            self._notify(self, exc)

    def close(self) -> None:
        with self._changed:
            if self._closed:
                return
            self._closed = True
            self._changed.notify_all()
        if self._marker is not None:
            self._marker.close()
        proc = self._proc
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if self._thread.ident is not None:
                self._thread.join()
            if proc.stdout is not None:
                proc.stdout.close()
