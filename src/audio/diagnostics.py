"""Short opt-in device tests. No translation engine, recording file or network."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np

from src.core.audio_capture import AudioCapture
from src.core.audio_player import AudioPlayer
from src.core.quick_setup import Endpoint
from src.models.enums import Direction


def _verify(endpoint: Endpoint, devices: list[dict[str, Any]]) -> None:
    if (
        not endpoint.local
        or not endpoint.name
        or not any(d["index"] == endpoint.device and d["name"] == endpoint.name for d in devices)
    ):
        raise ValueError("设备已变化或不是独立的本地设备，请退出后刷新设备。")


def test_microphone(endpoint: Endpoint, cancel: threading.Event) -> str:
    _verify(endpoint, AudioCapture.list_input_devices())
    capture = AudioCapture(Direction.OUTBOUND, endpoint.device)
    capture.expected_device_name = endpoint.name
    peak: int | None = None
    errors: list[Exception] = []

    def measure(pcm: bytes) -> None:
        nonlocal peak
        if pcm and not cancel.is_set():
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
            peak = max(peak or 0, int(np.max(np.abs(samples))))

    capture.on_pcm = measure
    capture.on_error = errors.append
    try:
        if not cancel.is_set():
            capture.start()
            deadline = time.monotonic() + 3
            while not errors and time.monotonic() < deadline and not cancel.wait(0.05):
                pass
    finally:
        capture.stop()
    if cancel.is_set():
        return "已取消测试。"
    if errors:
        raise errors[0]
    if peak is None:
        return "没有收到音频，请检查设备权限或连接。"
    if peak == 0:
        return "收到静音，请检查麦克风开关和输入音量。"
    db = 20 * math.log10(peak / 32768)
    advice = "信号较弱，请靠近麦克风再试。" if db < -45 else "请确认说话时有信号。"
    return f"输入峰值 {db:.1f} dBFS · {advice}"


def test_headphones(endpoint: Endpoint, cancel: threading.Event) -> str:
    _verify(endpoint, AudioPlayer.list_devices())
    player = AudioPlayer(endpoint.device)
    player.expected_device_name = endpoint.name
    finished = threading.Event()
    errors: list[Exception] = []
    player.on_error = errors.append
    player.on_segment_finished = lambda _seconds: finished.set()
    samples = np.arange(8000) / 16000
    tone = 1800 * np.sin(2 * math.pi * 523 * samples) * np.hanning(len(samples))
    try:
        if not cancel.is_set():
            player.pin_output()
        if not cancel.is_set():
            player.start()
            started = time.monotonic()
            player.play(tone.astype("<i2").tobytes())
            deadline = started + 3
            while not errors and not finished.is_set() and not cancel.wait(0.04):
                if time.monotonic() >= deadline:
                    raise TimeoutError("试音写入超时，请检查耳机。")
            # A completed pipe write can precede playback by the whole clip.
            # Stopping a pinned stream aborts buffered samples rather than draining.
            if not errors:
                cancel.wait(max(0.25, started + len(tone) / 16000 + 0.45 - time.monotonic()))
    finally:
        player.stop()
    if errors:
        raise errors[0]
    return "已取消测试。" if cancel.is_set() else "已写入短音，请确认只有所选耳机出声。"
