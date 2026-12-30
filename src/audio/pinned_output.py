"""Named Linux outputs for speech routes; never use the system default."""

from __future__ import annotations

import os
import select
import subprocess
import time
import uuid
from typing import Any

import numpy as np

from src.audio.application_capture import _graph, _objects


def _sink(graph: list[dict[str, Any]], name: str) -> tuple[int, int, int]:
    nodes = _objects(graph, "Node")
    matches = [
        (node, props["object.serial"])
        for node, props in nodes.items()
        if props.get("media.class") == "Audio/Sink" and props.get("node.name") == name
    ]
    if len(matches) != 1:
        raise OSError("未找到唯一的 PipeWire 输出，请刷新设备。")
    cookie = next(x["info"]["cookie"] for x in graph if x["id"] == 0)
    return cookie, *matches[0]


class PinnedOutput:
    """A pre-linked pw-play stream; only silence is supplied before verification."""

    def __init__(self, name: str) -> None:
        target = _sink(_graph(), name)
        stream = "soundferry-output-" + uuid.uuid4().hex
        env = os.environ.copy()
        for key in ("PIPEWIRE_NODE", "PIPEWIRE_TARGET", "PIPEWIRE_PROPS"):
            env.pop(key, None)
        self.proc = subprocess.Popen(
            [
                "pw-play",
                "--raw",
                "--rate=16000",
                "--channels=1",
                "--format=f32",
                "--latency=20ms",
                f"--target={target[2]}",
                "--properties={ node.name="
                + stream
                + " node.dont-fallback=true node.dont-move=true node.dont-reconnect=true }",
                "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            # Unbuffered Python I/O still lets a 64 KiB kernel pipe queue
            # 1.024 s of mono float32 at 16 kHz, including idle silence.
            # Request 64 ms; Linux rounds up to at least one page.
            pipesize=4096,
            bufsize=0,
        )
        try:
            assert self.proc.stdin is not None
            self._fd = self.proc.stdin.fileno()
            os.set_blocking(self._fd, False)
            self.write(np.zeros(640, dtype=np.float32))
            deadline = time.monotonic() + 3
            while self.active and time.monotonic() < deadline:
                graph = _graph()
                if _sink(graph, name) != target:
                    break
                sources = [
                    node
                    for node, props in _objects(graph, "Node").items()
                    if props.get("node.name") == stream
                ]
                links = {
                    props.get("link.input.node")
                    for props in _objects(graph, "Link").values()
                    if props.get("link.output.node") in sources
                }
                if links:
                    if len(sources) == 1 and links == {target[1]}:
                        return
                    break
                time.sleep(0.05)
            raise OSError("无法确认独立输出连接，已拒绝发送音频。")
        except Exception:
            self.close()
            raise

    @property
    def active(self) -> bool:
        return self.proc.poll() is None

    def write(self, frames: np.ndarray) -> bool:
        data = memoryview(frames).cast("B")
        while data:
            try:
                data = data[os.write(self._fd, data) :]
            except BlockingIOError as exc:
                if not select.select([], [self._fd], [], 0.5)[1]:
                    raise OSError("PipeWire 输出阻塞。") from exc
        return False

    def stop(self) -> None:
        if self.active:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=1)

    def close(self) -> None:
        self.stop()
        if self.proc.stdin:
            self.proc.stdin.close()
