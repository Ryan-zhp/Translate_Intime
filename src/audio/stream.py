"""
音频流工具 - 音频数据流处理、重采样、格式转换
"""

import contextlib
import platform
import subprocess
from typing import TYPE_CHECKING, Any

import numpy as np

from src.audio.portaudio import AudioUnavailableError, sounddevice
from src.audio.pulse_env import temporary_pulse_sink
from src.utils.audio_utils import StreamResampler
from src.utils.logger import logger

if TYPE_CHECKING:
    import sounddevice as sd

IS_WINDOWS = platform.system() == "Windows"
WASAPI_LOOPBACK_PREFIX = "wasapi_loopback:"
WASAPI_PROC_EXCLUDE_PREFIX = "wasapi_proc_exclude:"
PROC_EXCLUDE_DEVICE_ID = WASAPI_PROC_EXCLUDE_PREFIX
AudioDeviceInfo = dict[str, Any]
AudioDeviceMap = dict[str, list[AudioDeviceInfo]]


# 过滤掉的 ALSA 虚拟/子设备名（精确匹配或包含）
_JUNK_DEVICE_PATTERNS = (
    "front",
    "surround",
    "center",
    "side",
    "rear",
    "iec958",
    "spdif",
    "a52",
    "hdmi",
    "dmix",
    "dsnoop",
    "lavrate",
    "samplerate",
    "speexrate",
    "upmix",
    "vdownmix",
    "speex",
)


def _is_junk_device(name: str) -> bool:
    """判断是否为无用的 ALSA 虚拟/子设备"""
    name_lower = name.lower()
    for pattern in _JUNK_DEVICE_PATTERNS:
        # 精确匹配（如 "front"）或包含后接非字母字符（如 "front:"）
        idx = name_lower.find(pattern)
        if idx < 0:
            continue
        # 确保不是正常设备名的一部分（如 "wavefront" 不会误匹配）
        after = name_lower[idx + len(pattern) :]
        if not after or not after[0].isalpha():
            return True
    return False


def list_audio_devices() -> AudioDeviceMap:
    """List capture/playback endpoints visible in the active audio service.

    On Linux, PipeWire/PulseAudio is authoritative whenever ``pactl`` is
    reachable. PortAudio's ALSA graph is only a fallback because it contains
    implementation nodes (``dmix``, ``hw:``, ``default`` and stale cards) that
    are not selectable system devices.
    """
    result: AudioDeviceMap = {"input": [], "output": []}

    if not IS_WINDOWS:
        _add_pulse_devices(result, set())
        if result["input"] or result["output"] or _pulse_server_available():
            return result

    try:
        devices = sounddevice().query_devices()
    except AudioUnavailableError:
        devices = []  # Native loopbacks and named Pulse sources are independent.

    seen_names: set[str] = set()
    for idx, dev in enumerate(devices):
        name = dev["name"]
        if _is_junk_device(name):
            continue
        in_ch = dev["max_input_channels"]
        out_ch = dev["max_output_channels"]
        info = {
            "id": idx,
            "name": name,
            "input_channels": in_ch,
            "output_channels": out_ch,
            "sample_rate": int(dev["default_samplerate"]),
        }
        if in_ch > 0:
            result["input"].append(info)
            seen_names.add(name.lower())
        if out_ch > 0:
            result["output"].append(info)
            seen_names.add(name.lower())

    if IS_WINDOWS:
        _add_windows_proc_exclude_device(result, seen_names)
        _add_windows_loopback_devices(result, seen_names)
    return result


def _add_windows_proc_exclude_device(result: AudioDeviceMap, seen: set[str]) -> None:
    """Prefer driverless process-exclude capture when the OS supports it."""
    try:
        from src.audio.wasapi_process_loopback import (
            PROC_EXCLUDE_DEVICE_ID,
            is_process_exclude_available,
        )
    except Exception:
        return
    if not is_process_exclude_available():
        return
    key = PROC_EXCLUDE_DEVICE_ID.lower()
    if key in seen:
        return
    result["input"].insert(
        0,
        {
            "id": PROC_EXCLUDE_DEVICE_ID,
            "name": "[推荐] 系统声音（免驱动·排除本应用）",
            "input_channels": 2,
            "output_channels": 0,
            "sample_rate": 48000,
        },
    )
    seen.add(key)


def _add_windows_loopback_devices(result: AudioDeviceMap, seen: set[str]) -> None:
    """补充 Windows WASAPI loopback 捕获源。"""
    try:
        import soundcard as sc
    except Exception:
        logger.warning("soundcard 未安装，无法枚举 Windows WASAPI loopback 设备")
        return

    try:
        speakers = sc.all_speakers()
        default_speaker = sc.default_speaker()
    except Exception as e:
        logger.warning(f"枚举 Windows 扬声器失败: {e}")
        return

    for speaker in speakers:
        name = getattr(speaker, "name", "")
        if not name:
            continue
        key = f"loopback:{name.lower()}"
        if key in seen:
            continue
        label = f"[默认] {name}" if default_speaker and name == default_speaker.name else name
        result["input"].append(
            {
                "id": f"{WASAPI_LOOPBACK_PREFIX}{name}",
                "name": f"[Loopback] {label}",
                "input_channels": 2,
                "output_channels": 0,
                "sample_rate": 48000,
            }
        )
        seen.add(key)


def _pulse_friendly_name(pulse_name: str) -> str:
    """从 PulseAudio 设备名提取产品名"""
    import re

    text = pulse_name.replace("_", " ")
    # 匹配 USB 产品名如 VT NEXUS 65（大写+数字，但排除长序列号）
    m = re.search(r"\b([A-Z]{2,}(?:\s+[A-Z0-9]+){1,4})\b", text)
    if m:
        name = m.group(1).title()
        # 截掉序列号（长十六进制串）
        name = re.sub(r"\s+[A-F0-9]{8,}.*", "", name)
        return name
    return text.split(".")[-1].replace("alsa input ", "").replace("alsa output ", "").title()


def _pulse_server_available() -> bool:
    """Return whether pactl can reach an audio server."""
    try:
        completed = subprocess.run(["pactl", "info"], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return False
    return completed is not None and getattr(completed, "returncode", 0) in (0, None)


def _add_pulse_devices(result: AudioDeviceMap, seen: set[str]) -> None:
    """Add current PipeWire/PulseAudio endpoints, without ALSA implementation nodes."""
    from src.audio.device_listing import list_pulse_sinks, list_pulse_sources

    for source in list_pulse_sources(include_monitors=True):
        name = source["name"]
        if name.lower() in seen:
            continue
        is_monitor = source.get("monitor") == "true"
        result["input"].append(
            {
                "id": name,
                "name": source.get("description") or name,
                "description": source.get("description") or name,
                "input_channels": 2,
                "output_channels": 0,
                "sample_rate": 48000,
                "backend": "pipewire-pulse",
                "is_monitor": is_monitor,
            }
        )
        seen.add(name.lower())

    for sink in list_pulse_sinks():
        name = sink["name"]
        if name.lower() in seen:
            continue
        result["output"].append(
            {
                "id": name,
                "name": sink.get("description") or name,
                "description": sink.get("description") or name,
                "input_channels": 0,
                "output_channels": 2,
                "sample_rate": 48000,
                "backend": "pipewire-pulse",
                "is_monitor": False,
            }
        )
        seen.add(name.lower())


def find_device_by_name(name_pattern: str, kind: str = "output") -> int | str | None:
    """
    根据名称模糊匹配音频设备。
    先在 PortAudio 设备列表中查找，找不到则返回 PulseAudio 设备名。
    """
    devices = sounddevice().query_devices()
    for idx, dev in enumerate(devices):
        dev_name = dev["name"].lower()
        is_valid = (kind == "input" and dev["max_input_channels"] > 0) or (
            kind == "output" and dev["max_output_channels"] > 0
        )
        if is_valid and name_pattern.lower() in dev_name:
            return idx

    # PortAudio 未找到，尝试返回 PulseAudio/PipeWire 设备名
    logger.info(f"PortAudio 未找到 '{name_pattern}'，尝试 PulseAudio 设备名")
    return str(name_pattern)  # sounddevice 支持直接传 PulseAudio 设备名


class AudioStream:
    """音频流封装，支持输入/输出。device 可以是 PortAudio ID 或 PulseAudio 设备名"""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_size: int = 1024,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self._stream: sd.InputStream | None = None
        self._pulse_process: subprocess.Popen[bytes] | None = None
        self._loopback_resampler: StreamResampler | None = None
        self._loopback_recorder: Any | None = None
        self._proc_exclude: Any | None = None
        self._active = False

    def open_input(self) -> None:
        """打开音频输入流"""
        if isinstance(self.device, str):
            if (
                self.device.startswith(WASAPI_PROC_EXCLUDE_PREFIX)
                or self.device == PROC_EXCLUDE_DEVICE_ID
            ):
                self._open_windows_proc_exclude()
                return
            if self.device.startswith(WASAPI_LOOPBACK_PREFIX):
                self._open_windows_loopback(self.device.removeprefix(WASAPI_LOOPBACK_PREFIX))
                return
            if IS_WINDOWS:
                actual_device = self.device
                self._open_sounddevice_input(actual_device)
                return
            self._open_pulse_input(self.device)
            return
        if isinstance(self.device, int):
            try:
                dev_info = sounddevice().query_devices(self.device)
                dev_name = str(dev_info.get("name", ""))
                if ".monitor" in dev_name:
                    logger.info(
                        f"输入设备 ID {self.device} 是 monitor 源，改用 parec 捕获: {dev_name}"
                    )
                    self.device = dev_name
                    self._open_pulse_input(dev_name)
                    return
            except Exception:
                pass
        self._open_sounddevice_input(self.device)

    def _open_sounddevice_input(self, actual_device: int | str | None) -> None:
        """用 sounddevice 打开普通输入设备。"""
        self._stream = sounddevice().InputStream(
            device=actual_device,
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.chunk_size,
            dtype=np.float32,
        )
        self._stream.start()
        self._active = True
        logger.info(f"音频输入流已打开 (device={self.device}, sr={self.sample_rate})")

    def _open_windows_proc_exclude(self) -> None:
        """Driverless capture that excludes this process from the mix."""
        from src.audio.wasapi_process_loopback import ProcessExcludeLoopback

        try:
            cap = ProcessExcludeLoopback(sample_rate=self.sample_rate, channels=1)
            cap.start()
        except Exception as exc:
            raise RuntimeError(f"process-exclude 打开失败，请改用经典 Loopback: {exc}") from exc
        self._proc_exclude = cap
        self._active = True
        logger.info("WASAPI process-exclude 已打开（排除本应用）")

    def _open_windows_loopback(self, speaker_name: str) -> None:
        """用 soundcard 捕获 Windows WASAPI loopback。"""
        try:
            import soundcard as sc
        except Exception as e:
            raise RuntimeError("未安装 soundcard，无法使用 Windows WASAPI loopback") from e

        target = None
        for speaker in sc.all_speakers():
            if speaker.name == speaker_name:
                target = speaker
                break
        if target is None:
            target = sc.default_speaker()
            logger.warning(f"未找到指定扬声器 '{speaker_name}'，使用默认输出: {target.name}")

        self._loopback_recorder = sc.get_microphone(
            id=target.name,
            include_loopback=True,
        ).recorder(
            samplerate=48000,
            channels=2,
        )
        self._loopback_recorder.__enter__()
        self._active = True
        logger.info(f"WASAPI loopback 已打开 (speaker={target.name}, sr=48000)")

    @property
    def capture_pid(self) -> int | None:
        proc = self._pulse_process
        return proc.pid if proc is not None and proc.poll() is None else None

    def _open_pulse_input(self, source_name: str) -> None:
        """用 parec 直接捕获 PulseAudio/PipeWire source，适合 monitor 源。"""
        cmd = [
            "parec",
            f"--device={source_name}",
            # Without an explicit request parec can deliver 2 s bursts even
            # though the consumer reads only 40 ms per block.
            "--latency-msec=40",
            "--format=s16le",
            f"--rate={self.sample_rate}",
            f"--channels={self.channels}",
            "--raw",
        ]
        try:
            self._pulse_process = subprocess.Popen(
                cmd,
                bufsize=0,  # Keep short reads visible to the capture loop.
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except FileNotFoundError as e:
            raise RuntimeError("未找到 parec，请安装 pulseaudio-utils") from e

        self._active = True
        logger.info(f"PulseAudio输入流已打开 (source={source_name}, sr={self.sample_rate})")

    def open_output(self) -> None:
        """打开音频输出流"""
        if isinstance(self.device, str):
            actual_device = None
            logger.info(f"音频输出: PulseAudio 设备 {self.device}")
        else:
            actual_device = self.device

        pulse_sink = self.device if isinstance(self.device, str) else None
        with temporary_pulse_sink(pulse_sink):
            self._stream = sounddevice().OutputStream(
                device=actual_device,
                samplerate=self.sample_rate,
                channels=self.channels,
                blocksize=self.chunk_size,
                dtype=np.float32,
            )
            self._stream.start()
        self._active = True
        logger.info(f"音频输出流已打开 (device={self.device}, sr={self.sample_rate})")

    def read_chunk(self) -> np.ndarray | None:
        """读取一个音频块（float32 numpy array）"""
        if self._proc_exclude is not None:
            if not self._active:
                return None
            chunk = self._proc_exclude.read_float32(self.chunk_size)
            return None if chunk is None else np.asarray(chunk, dtype=np.float32)

        if self._loopback_recorder is not None:
            if not self._active:
                return None
            source_rate = 48000
            frames = max(1, int(self.chunk_size * source_rate / self.sample_rate))
            data = self._loopback_recorder.record(numframes=frames)
            if data.size == 0:
                return None
            mono = data.mean(axis=1).astype(np.float32)
            if self._loopback_resampler is None:
                self._loopback_resampler = StreamResampler(source_rate, self.sample_rate)
            return self._loopback_resampler.process(mono)

        proc = self._pulse_process
        if proc is not None:
            if not self._active or proc.stdout is None:
                return None
            byte_count = self.chunk_size * self.channels * 2
            raw = bytearray()
            while len(raw) < byte_count:
                part = proc.stdout.read(byte_count - len(raw))
                if not part:
                    raise OSError("PulseAudio 采集流已断开或数据不完整。")
                raw.extend(part)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            return audio.reshape(-1, self.channels).mean(axis=1)

        if self._stream is None or not self._active:
            return None
        data, _ = self._stream.read(self.chunk_size)
        return np.asarray(data, dtype=np.float32).flatten()

    def write_chunk(self, data: np.ndarray) -> None:
        """写入一个音频块"""
        if self._stream is not None and self._active:
            self._stream.write(data.reshape(-1, self.channels))

    def interrupt_capture(self) -> None:
        """Unblock a pending parec read before joining the capture worker."""
        proc = self._pulse_process
        if proc is not None and proc.poll() is None:
            proc.terminate()

    def close(self) -> None:
        """关闭音频流"""
        self._active = False
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        proc = self._pulse_process
        if proc is not None:
            self.interrupt_capture()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
            if proc.stdout is not None:
                proc.stdout.close()
            self._pulse_process = None
        if self._loopback_recorder is not None:
            with contextlib.suppress(Exception):
                self._loopback_recorder.__exit__(None, None, None)
            self._loopback_recorder = None
        if self._proc_exclude is not None:
            with contextlib.suppress(Exception):
                self._proc_exclude.stop()
            self._proc_exclude = None

    @staticmethod
    def resample(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """使用抗混叠多相滤波进行音频重采样。"""
        from src.utils.audio_utils import resample

        return resample(data.astype(np.float32), orig_sr, target_sr)

    @staticmethod
    def float32_to_int16(data: np.ndarray) -> np.ndarray:
        """float32 [-1,1] -> int16"""
        return np.asarray(np.clip(data * 32767, -32768, 32767), dtype=np.int16)

    @staticmethod
    def int16_to_float32(data: np.ndarray) -> np.ndarray:
        """int16 -> float32 [-1,1]"""
        return (data / 32768.0).astype(np.float32)
