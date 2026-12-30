"""Per-start microphone authorization. A stopped session can never be reopened."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from src.audio.device_guard import is_vb_cable_input, is_virtual_or_loopback_input
from src.audio.hold_input import UNSAFE_INPUT
from src.models.config import AppConfigModel
from src.utils.hold_key import combo_tokens

UNTIMED_INPUT = "该输入无法核对采集时间，请在麦克风列表中重新选择设备后使用按住翻译。"


class CaptureTimingError(OSError):
    def __init__(self) -> None:
        super().__init__("麦克风采集时间异常，按住翻译已停止。请重新开启或更换麦克风。")


def mic_problem(cfg: AppConfigModel) -> str:
    if cfg.mic_mode == "hold":
        if isinstance(cfg.input_device, str):
            return UNTIMED_INPUT
        if cfg.input_device is not None and is_virtual_or_loopback_input(cfg.input_device_name):
            return UNSAFE_INPUT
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
        return "原声直通或译文耳返需要开启语音输出，并明确选择面向对方的虚拟声卡。"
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

    def stamp(self, duration: float = 0.0, *, captured_at: float | None = None) -> int:
        """Zero means discard. Never include a block spanning the key-down edge."""
        if self.closed:
            return 0
        if self.mode != "hold":
            return 1
        with self._lock:
            start = self._pressed_at
            if start is None or start > time.monotonic() - duration:
                return 0
            if captured_at is not None and not start <= captured_at:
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


class HoldCaptureClock:
    """Map one PortAudio stream's ADC times onto the key's monotonic clock."""

    # Limit disagreement between the native clock and callback arrival. Small
    # advances are clamped, never added as grace to microphone permission.
    _MAX_CLOCK_LEAD = 0.010
    _MAX_CLOCK_LAG = 3.0
    _SYNC_INTERVAL = 1.0
    _DRIFT_ALLOWANCE = 100e-6  # 100 ppm between synchronizations

    def __init__(self, *, native_pulse: bool = False) -> None:
        self._native_pulse = native_pulse
        self._next_sample: float | None = None
        self._anchor: tuple[float, float] | None = None
        self._last_adc = self._last_current = 0.0
        self.failed = False

    def needs_sync(self) -> bool:
        anchor = self._anchor
        if anchor is None:
            # Native Pulse's stream clock may block until its first callback.
            return self._native_pulse
        return time.monotonic() - anchor[0] >= self._SYNC_INTERVAL

    def synchronize(self, read_clock: Callable[[], float]) -> None:
        # Never query PortAudio from its callback. Sampling monotonic *before*
        # the query biases the mapping towards earlier, not later, capture.
        before = time.monotonic()
        try:
            stream_time = read_clock()
        except (OSError, ValueError, RuntimeError) as exc:
            raise CaptureTimingError() from exc
        if not math.isfinite(stream_time) or stream_time <= 0:
            raise CaptureTimingError()
        previous = self._anchor
        if previous is not None and stream_time <= previous[1]:
            raise CaptureTimingError()
        # Publish both clocks in one assignment; only the worker refreshes them.
        self._anchor = before, stream_time

    def stamp(
        self,
        control: MicControl,
        timing: dict[str, float],
        duration: float,
        *,
        minimum: float = 0.0,
    ) -> int:
        anchor = self._anchor
        if self.failed or anchor is None:  # startup callback before synchronization
            return 0
        now = time.monotonic()
        sampled, stream_time = anchor
        offset = sampled - stream_time
        adc = timing.get("input_buffer_adc_time", 0.0)
        current = timing.get("current_time", 0.0)
        if not (
            now - sampled <= 2 * self._SYNC_INTERVAL
            and isinstance(adc, (float, int))
            and isinstance(current, (float, int))
            and self._last_adc < adc < current
            and current >= self._last_current
            and now - self._MAX_CLOCK_LAG <= adc + offset
            and current + offset <= now + self._MAX_CLOCK_LEAD
        ):
            # Do not finalize a partial utterance as if the key had been released.
            # Latch the fault even if this queue entry is evicted before delivery.
            self.failed = bool(control.stamp())
            return 0
        self._last_adc, self._last_current = adc, current
        # Do not rebase a delayed callback to Python arrival. Conversely, a
        # slightly faster device clock must never relax the arrival-time guard.
        # Native PortAudio Pulse reports a time near the block END, including
        # when it releases several buffered blocks in a burst. ALSA's Pulse
        # plugin is a different host API and reports the start instead.
        first = adc - duration if self._native_pulse else min(adc, current - duration)
        guard = max(duration, minimum)
        margin = abs(min(first, current - guard) - stream_time) * self._DRIFT_ALLOWANCE
        mapped_offset = min(offset - margin, now - current)
        captured_at = mapped_offset + first

        # PipeWire can retimestamp buffered samples after a callback stall,
        # without an overflow flag. Across key-down never advance faster than
        # the actual number of samples received since the last idle block.
        # Keep the short-block guard independent of this sample count.
        if not control.stamp():
            self._next_sample = captured_at + duration
            return 0
        if self._next_sample is not None:
            captured_at = min(captured_at, self._next_sample)
        self._next_sample = captured_at + duration
        return control.stamp(guard, captured_at=min(captured_at, mapped_offset + current - guard))
