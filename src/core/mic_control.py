"""Per-start microphone authorization. A stopped session can never be reopened."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

from src.audio.device_guard import is_vb_cable_input, is_virtual_or_loopback_input
from src.models.config import AppConfigModel
from src.utils.hold_key import combo_tokens


def mic_problem(cfg: AppConfigModel) -> str:
    if cfg.mic_mode == "hold":
        key = combo_tokens(cfg.mic_hold_key)
        if not key or key <= {"ctrl", "alt", "shift", "win"} or not cfg.hotkeys.enabled:
            return "请启用快捷键并设置按住翻译键。"
        others = [v for v in cfg.hotkeys.model_dump().values() if isinstance(v, str)]
        if cfg.music_play_mode == "hold":
            others.append(cfg.music_hold_key)
        if any(key <= combo_tokens(other) for other in others):
            return "按住翻译键与其他快捷键冲突，请换一个键。"
    if (cfg.mic_mode == "direct" or cfg.monitor_device is not None) and (
        not cfg.play_mic_voice
        or cfg.output_device is None
        or not is_vb_cable_input(cfg.output_device_name, cfg.output_device)
    ):
        return "原声直通或译文耳返需要开启语音输出，并明确选择面向队友的虚拟声卡。"
    if cfg.monitor_device is not None:
        if cfg.mic_mode == "direct":
            return "原声直通不播放译文，请关闭译文耳返。"
        if (
            not cfg.monitor_device_name
            or str(cfg.monitor_device) == str(cfg.output_device)
            or cfg.monitor_device_name == cfg.output_device_name
            or is_vb_cable_input(cfg.monitor_device_name, cfg.monitor_device)
            or is_virtual_or_loopback_input(cfg.monitor_device_name, cfg.monitor_device)
        ):
            return "译文耳返必须选择独立的本地耳机，不能使用虚拟线或主输出。"
    return ""


class MicControl:
    """One instance per start, shared by the input callback and the control thread."""

    def __init__(self, mode: str, *, healthy: Callable[[], bool] | None = None) -> None:
        self.mode = mode
        self._healthy = healthy
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._pressed_at: float | None = None
        self._sequence = 0

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def close(self) -> None:
        self._closed.set()

    def hold(self, pressed: bool) -> None:
        with self._lock:
            if self.closed or self.mode != "hold" or pressed == (self._pressed_at is not None):
                return
            if pressed:
                self._sequence += 1
            self._pressed_at = time.monotonic() if pressed else None

    def stamp(self, duration: float = 0.0) -> int:
        """Zero means discard. Never include a block spanning the key-down edge."""
        if self.closed:
            return 0
        if self.mode != "hold":
            return 1
        with self._lock:
            start = self._pressed_at
            if start is None or start > time.monotonic() - duration:
                return 0
            return self._sequence

    def failure(self) -> str:
        if self.closed or self.mode != "hold":
            return ""
        with self._lock:
            start = self._pressed_at
        if self._healthy is not None and not self._healthy():
            return "按键监听已断开，请重新开启麦克风。"
        if start is not None and time.monotonic() - start >= 30:
            return "按住翻译已达 30 秒安全上限，请松键并重新开启麦克风。"
        return ""
