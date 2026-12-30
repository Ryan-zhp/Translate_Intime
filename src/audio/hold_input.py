"""Check the actual recording route behind Linux PortAudio aliases for push-to-talk."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from src.audio.application_capture import _graph
from src.audio.device_guard import is_virtual_or_loopback_input
from src.audio.pipewire_monitor import GraphMonitor
from src.audio.pipewire_routes import Graph

UNSAFE_INPUT = "按住翻译不能使用回采或虚拟输入，请选择真实麦克风。"
_UNVERIFIED = "无法核对麦克风连接或输入已变化，按住翻译已停止。请重新选择麦克风。"


class HoldRouteError(OSError):
    """A recording source cannot be verified, not an ordinary key release."""


def _recorders(view: Graph) -> dict[int, int]:
    result = {}
    for node, props in view.nodes.items():
        if props.get("media.class") != "Stream/Input/Audio":
            continue
        client = view.clients.get(props.get("client.id", -1), {})
        # Pulse's native PID can be that of the bridge. The application
        # PID is on the client (ALSA PipeWire) or stream (Pulse).
        pid = client.get("application.process.id", props.get("application.process.id"))
        if str(pid) == str(os.getpid()):
            result[props["object.serial"]] = node
    return result


@dataclass(frozen=True)
class _Binding:
    recorder: int
    source: int
    links: tuple[int, ...]

    @classmethod
    def read(cls, view: Graph, recorder: int) -> _Binding:
        node = _recorders(view)[recorder]
        edges = [
            (a, props["object.serial"], state) for a, b, props, state in view.links if b == node
        ]
        (upstream,) = {a for a, _, _ in edges}
        source = view.nodes[upstream]
        if (
            view.nodes[node].get("stream.capture.sink")
            or source.get("media.class") != "Audio/Source"
            or source.get("node.virtual")
            or not source.get("node.name")
            or is_virtual_or_loopback_input(source.get("node.name"))
            or any(b == upstream for _, b, _, _ in view.links)
        ):
            raise HoldRouteError(UNSAFE_INPUT)
        if any(state != "active" for _, _, state in edges):
            raise HoldRouteError(_UNVERIFIED)
        return cls(
            recorder, source["object.serial"], tuple(sorted(serial for _, serial, _ in edges))
        )


class HoldInputRoute:
    """Per-open evidence, not a routing lock. Only the capture worker admits PCM."""

    def __init__(self, before: Graph) -> None:
        self._cookie = before.cookie
        self._existing = set(_recorders(before))
        self._binding: _Binding | None = None
        self._monitor = GraphMonitor(self._on_graph)
        self._revoked = threading.Event()
        self._press = 0
        self._checked = 0.0

    @classmethod
    def prepare(cls, name: str, api_type: int) -> HoldInputRoute | None:
        if is_virtual_or_loopback_input(name):
            raise HoldRouteError(UNSAFE_INPUT)
        if sys.platform != "linux" or api_type not in (8, 16):  # paALSA / paPulseAudio
            return None
        if api_type == 8 and re.search(r"(?:^hw:\d+,\d+|\(hw:\d+,\d+\))$", name):
            return None  # direct ALSA hardware does not create a PipeWire stream
        runtime = (
            os.environ.get("PIPEWIRE_RUNTIME_DIR")
            or os.environ.get("XDG_RUNTIME_DIR")
            or f"/run/user/{os.getuid()}"
        )
        remote = os.environ.get("PIPEWIRE_REMOTE") or "pipewire-0"
        try:
            if not (Path(runtime) / remote).is_socket():
                return None  # standalone ALSA/Pulse, no local PipeWire graph
            return cls(Graph(_graph(timeout=0.5)))
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise HoldRouteError(_UNVERIFIED) from exc

    def _matches(self, view: Graph) -> bool:
        binding = self._binding
        return (
            binding is not None
            and view.cookie == self._cookie
            and _Binding.read(view, binding.recorder) == binding
        )

    def _on_graph(self, monitor: GraphMonitor, event: Graph | Exception) -> None:
        # A transient change remains a fault even if the next snapshot looks
        # normal. Never stop/join the event reader from its own callback.
        if self._revoked.is_set():
            return
        try:
            if isinstance(event, Exception) or not self._matches(event):
                self._revoked.set()
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            self._revoked.set()

    def check_active(self) -> None:
        """Report a latched disconnect even when the driver stopped delivering PCM."""
        if self._revoked.is_set():
            raise HoldRouteError(_UNVERIFIED)

    def verify(self, press: int) -> None:
        self.check_active()
        if self._binding is not None and not press:
            return
        try:
            now = time.monotonic()
            if self._binding is None or press != self._press or now - self._checked >= 1.0:
                self._check_snapshot()
                self._press, self._checked = press, now
            # Only a fresh response from the same event reader can authorize
            # this block. Silence is indistinguishable from a stalled reader.
            self._monitor.confirm()
            self.check_active()
        except HoldRouteError:
            self._revoked.set()
            raise
        except (OSError, KeyError, TypeError, ValueError, AttributeError, RuntimeError) as exc:
            self._revoked.set()
            raise HoldRouteError(_UNVERIFIED) from exc

    def _check_snapshot(self) -> None:
        view = Graph(_graph(timeout=0.5))
        if view.cookie != self._cookie:
            raise HoldRouteError(_UNVERIFIED)
        if self._binding is None:
            # An existing game recorder in this process is not our mic.
            (recorder,) = set(_recorders(view)) - self._existing
            self._binding = _Binding.read(view, recorder)
            self._monitor.start()
        else:
            self._monitor.sync(view)
            if not self._matches(view):
                raise HoldRouteError(_UNVERIFIED)

    def close(self) -> None:
        self._monitor.close()
