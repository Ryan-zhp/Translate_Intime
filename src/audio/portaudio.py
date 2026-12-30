"""Lazy, retryable access to sounddevice's process-wide PortAudio instance."""

from __future__ import annotations

import subprocess
import sys
import threading
from types import ModuleType

from src.utils.logger import logger

_lock = threading.Lock()
_backend: ModuleType | None = None
_failed = False


class AudioUnavailableError(RuntimeError):
    """Initialization failed; only an explicit device refresh should retry it."""


def _probe_linux() -> None:
    # Some PulseAudio-enabled PortAudio builds deadlock inside Pa_Initialize
    # without a server. Probe the same bindings, not pactl: ALSA-only is valid.
    if not sys.platform.startswith("linux"):
        return
    args = ["--probe-portaudio"] if getattr(sys, "frozen", False) else ["-c", "import sounddevice"]
    subprocess.run(
        [sys.executable, *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=4,
        check=True,
    )


def sounddevice(*, rescan: bool = False) -> ModuleType:
    """Call with rescan only when no capture/playback streams are open."""
    global _backend, _failed
    with _lock:
        if not rescan:
            if _failed:
                raise AudioUnavailableError("音频服务不可用，请恢复后刷新设备")
            if _backend is not None:
                return _backend
        try:
            _probe_linux()
            if _backend is None:
                import sounddevice as sd

                _backend = sd  # Import itself initializes PortAudio.
            else:
                # A previous _initialize may have failed after a successful _terminate.
                if _backend._initialized:
                    _backend._terminate()
                _backend._initialize()
        except Exception as exc:
            _failed = True
            logger.warning(f"PortAudio 初始化失败: {exc}")
            raise AudioUnavailableError("音频服务不可用，请恢复后刷新设备") from exc
        _failed = False
        return _backend
