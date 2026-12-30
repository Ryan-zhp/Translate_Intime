"""Session-only application sources. No endpoint/default-device fallback is permitted."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import psutil

_LOST = "所选应用或音频流已退出、重启或断开，请刷新应用并重新选择。"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class ApplicationTarget:
    backend: Literal["pipewire", "wasapi"]
    identifier: int  # object.serial or PID
    generation: int  # server cookie or process creation FILETIME
    label: str = field(compare=False, repr=False)


def _helper() -> Path:
    version = getattr(sys, "getwindowsversion", None)
    if version is None or version().build < 20348:
        raise OSError("指定应用需要 Windows 系统内部版本 20348 或更高。")
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / "build"))
    path = root / "SoundFerryCapture.exe"
    if not path.is_file():
        raise OSError("缺少 SoundFerryCapture.exe，请安装含应用捕获组件的版本。")
    return path


def _windows_targets() -> list[ApplicationTarget]:
    result = subprocess.run(
        [str(_helper()), "--list"],
        capture_output=True,
        timeout=5,
        creationflags=_NO_WINDOW,
        check=True,
    )
    targets = []
    for line in result.stdout.splitlines():
        pid, created = map(int, line.split())
        if pid <= 0 or pid == os.getpid() or created <= 0:
            continue
        try:
            name = psutil.Process(pid).name()
        except psutil.Error:
            continue
        targets.append(ApplicationTarget("wasapi", pid, created, f"{name} · PID {pid}（含子进程）"))
    return targets


def _graph(*, timeout: float = 2) -> list[dict[str, Any]]:
    try:
        raw = subprocess.run(["pw-dump"], capture_output=True, timeout=timeout, check=True)
        data = json.loads(raw.stdout)
        if isinstance(data, list):
            return data
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise OSError("无法读取 PipeWire 音频图，请检查服务和访问权限。") from exc
    raise OSError("无法识别 PipeWire 音频图。")


def _objects(graph: list[dict[str, Any]], kind: str) -> dict[int, dict[str, Any]]:
    return {
        item["id"]: item["info"]["props"]
        for item in graph
        if item.get("type") == f"PipeWire:Interface:{kind}"
        and (item.get("info") or {}).get("props")
    }


def _streams(graph: list[dict[str, Any]]) -> dict[ApplicationTarget, int]:
    cookie = next((obj["info"].get("cookie") for obj in graph if obj.get("id") == 0), None)
    if not isinstance(cookie, int):
        raise OSError("无法确认 PipeWire 服务身份。")
    clients = _objects(graph, "Client")
    result = {}
    for node, props in _objects(graph, "Node").items():
        serial = props.get("object.serial")
        if (
            props.get("media.class") != "Stream/Output/Audio"
            or not isinstance(serial, int)
            or serial <= 0
        ):
            continue
        if str(props.get("node.name", "")).startswith("soundferry-output-"):
            continue
        client = clients.get(props.get("client.id", -1), {})
        pid = props.get("application.process.id") or client.get("application.process.id")
        if str(pid) == str(os.getpid()):
            continue
        name = (
            props.get("application.name")
            or client.get("application.name")
            or props.get("node.name")
            or "应用"
        )
        label = f"{name} · 流 #{serial}" + (f" · PID {pid}" if pid else "")
        result[ApplicationTarget("pipewire", serial, cookie, label)] = node
    return result


def list_applications() -> list[ApplicationTarget]:
    if sys.platform == "win32":
        return _windows_targets()
    if sys.platform != "linux" or not all(shutil.which(tool) for tool in ("pw-dump", "pw-record")):
        raise OSError("指定应用需要 PipeWire、pw-dump 和 pw-record。")
    return list(_streams(_graph()))


def _linked(graph: list[dict[str, Any]], target: ApplicationTarget, recorder: str) -> bool:
    source = _streams(graph).get(target)
    if source is None:
        raise OSError(_LOST)
    inputs = [
        node
        for node, props in _objects(graph, "Node").items()
        if props.get("node.name") == recorder
    ]
    if len(inputs) != 1:
        return False
    links = {
        props.get("link.output.node")
        for props in _objects(graph, "Link").values()
        if props.get("link.input.node") == inputs[0]
    }
    if links and links != {source}:
        raise OSError("PipeWire 连接包含非目标音源，已拒绝采集。")
    return bool(links)


class ApplicationStream:
    """Bounded startup on the channel worker; blocking PCM reads on the capture thread."""

    def __init__(self, target: ApplicationTarget) -> None:
        self.target = target
        self._process: subprocess.Popen[bytes] | None = None

    def open(self) -> None:
        target = self.target
        recorder = "soundferry-" + uuid.uuid4().hex
        platform = str(sys.platform)
        if target.backend == "pipewire" and platform == "linux":
            if target not in _streams(_graph()):
                raise OSError(_LOST)
            command = [
                "pw-record",
                "--raw",
                "--rate=16000",
                "--channels=1",
                "--format=s16",
                "--latency=40ms",
                f"--target={target.identifier}",
                "--properties={ node.name="
                + recorder
                + " node.dont-fallback=true node.dont-move=true node.dont-reconnect=true }",
                "-",
            ]
        elif (
            target.backend == "wasapi"
            and platform == "win32"
            and target.identifier not in (0, os.getpid())
        ):
            command = [str(_helper()), str(target.identifier), str(target.generation)]
        else:
            raise OSError("所选应用与当前系统不匹配，请重新选择。")
        env = os.environ.copy()
        for key in ("PIPEWIRE_NODE", "PIPEWIRE_TARGET", "PIPEWIRE_PROPS"):
            env.pop(key, None)
        proc = self._process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
        )
        try:
            if target.backend == "wasapi":
                # The helper emits a protocol marker only after IAudioClient::Start succeeds.
                timer = threading.Timer(6, proc.kill)
                timer.start()
                try:
                    assert proc.stdout is not None
                    if proc.stdout.read(4) != b"SF01":
                        raise self._failure(proc.wait(timeout=1))
                finally:
                    timer.cancel()
                    timer.join()
            else:
                deadline = time.monotonic() + 3
                while not _linked(_graph(), target, recorder):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise OSError("无法连接指定播放流，请检查 PipeWire 会话管理器和权限。")
                    time.sleep(0.05)
        except Exception:
            self.close()
            raise

    def _failure(self, status: int) -> OSError:
        if self.target.backend == "wasapi":
            if status == 3:
                return OSError("无权访问所选应用，请检查进程权限。")
            if status != 2:
                return OSError(f"Windows 进程音频捕获失败（代码 {status}），请检查系统版本和权限。")
        return OSError(_LOST)

    def read(self, size: int) -> bytes:
        proc = self._process
        assert proc is not None and proc.stdout is not None
        data: bytes = proc.stdout.read(size)
        if len(data) != size or proc.poll() is not None:
            raise self._failure(proc.wait(timeout=1))
        return data

    def interrupt(self) -> None:
        proc = self._process
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)

    def close(self) -> None:
        self.interrupt()
        if self._process is not None:
            for pipe in (self._process.stdin, self._process.stdout):
                if pipe is not None:
                    pipe.close()
            self._process = None
