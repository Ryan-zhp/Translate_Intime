"""Process-lifetime network policy. Never switch underneath a running worker."""

from __future__ import annotations

import os
import socket
import sys

_enabled = False


class OfflineError(RuntimeError):
    """A feature requires network access or a missing local resource."""


def enabled() -> bool:
    return _enabled


def require_online(feature: str) -> None:
    if enabled():
        raise OfflineError(f"离线模式已禁止{feature}。请在联网模式下准备资源。")


def _audit(event: str, args: tuple[object, ...]) -> None:
    # Defense in depth for Python dependencies. Leave local IPC (Pulse/DBus) alone.
    if event in {"socket.connect", "socket.sendto", "socket.sendmsg"}:
        if getattr(args[0], "family", None) in (socket.AF_INET, socket.AF_INET6):
            raise PermissionError("离线模式禁止网络连接")
    elif event in {
        "socket.getaddrinfo",
        "socket.gethostbyname",
        "socket.gethostbyaddr",
        "socket.getnameinfo",
    }:
        raise PermissionError("离线模式禁止网络地址查询")


def enable() -> None:
    global _enabled
    if _enabled:
        return
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    sys.addaudithook(_audit)
    _enabled = True
