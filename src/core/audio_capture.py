"""Microphone and loopback audio capture.

Supports:
- integer PortAudio / PyAudio device indices
- string PulseAudio monitor names / WASAPI loopback IDs via AudioStream
"""

from __future__ import annotations

import contextlib
import functools
import sys
import threading
import time
from collections.abc import Callable
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Any

import numpy as np

from src.audio.application_capture import ApplicationStream, ApplicationTarget
from src.audio.hold_input import HoldInputRoute, HoldRouteError
from src.core.exceptions import EngineRuntimeError
from src.core.mic_control import UNTIMED_INPUT, CaptureTimingError, HoldCaptureClock, MicControl
from src.models.enums import Direction
from src.models.internal import AudioChunk
from src.utils.audio_utils import StreamResampler
from src.utils.logger import logger

if TYPE_CHECKING:
    from src.audio.stream import AudioStream

CHUNK_DURATION_MS = 40  # smaller chunks → lower capture batching latency
# PortAudio keeps calling back (silence included) while a device is alive.
_STALL_SECONDS = 3.0
_RAW_QUEUE_MAX = 100  # ~4 s of 40 ms blocks


class AudioCapture:
    """Captures audio from a device and emits AudioChunk objects."""

    def __init__(
        self,
        direction: Direction,
        device: int | str | ApplicationTarget | None,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> None:
        self.direction = direction
        self.device = device
        self.expected_device_name = ""
        # Backward-compatible alias used by older call sites
        self.device_index = device if isinstance(device, int) else None
        self.sample_rate = sample_rate
        self.channels = channels
        self._queue: Queue[AudioChunk] = Queue()
        self._running = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pyaudio: Any | None = None
        self._stream: Any | None = None
        self._application: ApplicationStream | None = None
        self._audio_stream: AudioStream | None = None
        self.mic_control: MicControl | None = None
        self._hold_clock = HoldCaptureClock()
        self._raw: Queue[tuple[int, bytes]] = Queue(maxsize=_RAW_QUEUE_MAX)
        self._device_channels = channels
        self._resampler: StreamResampler | None = None
        self._resampler_stamp = 0
        # Optional low-latency sink (e.g. Volc). When set, PCM bypasses the Qt tick queue.
        self.on_pcm: Callable[[bytes], None] | None = None
        self.on_held_pcm: Callable[[bytes, int], None] | None = None
        self.on_error: Callable[[Exception], None] | None = None

    def list_devices(self) -> list[dict[str, Any]]:
        return self.list_input_devices()

    @staticmethod
    def list_input_devices() -> list[dict[str, Any]]:
        """Return deduplicated capture devices (integer indices).

        Only unambiguous Windows host-API variants share a list entry.
        Do not retry a failed PortAudio initialization through PyAudio.
        """
        from src.audio.device_listing import list_input_devices

        return list_input_devices()

    def start(self) -> None:
        """Start the capture stream."""
        with self._lock:
            if self._running:
                return
            try:
                # A stalled device can still own a stream after _fail().
                if self._thread is not None:
                    self._cleanup_backends()
                self._queue = Queue()
                # Must be True before spawning the Pulse/WASAPI poll thread,
                # otherwise _poll_stream_loop sees False and exits immediately.
                self._running = True
                if isinstance(self.device, ApplicationTarget):
                    if self.direction != Direction.INBOUND or (self.sample_rate, self.channels) != (
                        16000,
                        1,
                    ):
                        raise ValueError("应用采集仅支持 16 kHz 单声道游戏声音")
                    self._application = ApplicationStream(self.device)
                    self._application.open()
                    self._thread = threading.Thread(
                        target=self._application_pump,
                        args=(self._application,),
                        name="capture-application",
                        daemon=True,
                    )
                    self._thread.start()
                elif isinstance(self.device, str):
                    if self.mic_control is not None and self.mic_control.mode == "hold":
                        raise ValueError(UNTIMED_INPUT)
                    self._start_stream_backend()
                else:
                    self._start_pyaudio_backend()
                logger.info(
                    f"Audio capture started for {self.direction.value} (device={self.device!r})"
                )
            except Exception as exc:
                self._running = False
                self._cleanup_backends()
                raise EngineRuntimeError(
                    f"Failed to start audio capture for {self.direction.value}: {exc}"
                ) from exc

    def _input_info(self, index: int | None) -> dict[str, Any]:
        assert self._pyaudio is not None
        if index is None:
            return dict(self._pyaudio.get_default_input_device_info())
        return dict(self._pyaudio.get_device_info_by_index(index))

    def _start_pyaudio_backend(self) -> None:
        import pyaudio

        # Bind both the driver callback and the consumer to this open only.
        hold = self.mic_control is not None and self.mic_control.mode == "hold"
        self._pyaudio = pyaudio.PyAudio()
        index = self.device if isinstance(self.device, int) else None
        # The picker enumerates sounddevice; PyAudio can see a different
        # PortAudio snapshot. Check the actual capture backend before opening.
        verify_name = index is not None and bool(self.expected_device_name)
        info = self._input_info(index) if hold or verify_name else {}
        if verify_name and (
            info.get("name") != self.expected_device_name or not info.get("maxInputChannels")
        ):
            raise OSError("输入设备已变化，请刷新并重新选择。")
        api_type = 0
        if hold and "hostApi" in info:
            api = self._pyaudio.get_host_api_info_by_index(info["hostApi"])
            api_type = api["type"]
        route = HoldInputRoute.prepare(info.get("name", ""), api_type) if hold else None
        native_pulse = api_type == 16  # paPulseAudio, not exposed by PyAudio
        self._hold_clock = HoldCaptureClock(native_pulse=native_pulse)
        rate, channels = self.sample_rate, self.channels
        try:
            self._stream = self._open_pyaudio(rate, channels, index)
        except OSError as exc:
            # WASAPI shared mode only accepts the device mix format (often 48 kHz stereo).
            info = info or self._input_info(index)
            rate = int(info.get("defaultSampleRate") or 48000)
            channels = max(1, min(2, int(info.get("maxInputChannels") or 1)))
            if (rate, channels) == (self.sample_rate, self.channels):
                raise
            logger.info(
                f"设备不支持 {self.sample_rate} Hz（{exc}），改用 {rate} Hz/{channels} 声道并重采样"
            )
            self._stream = self._open_pyaudio(rate, channels, index)
        self._device_channels = channels
        self._resampler_stamp = 0
        self._resampler = (
            StreamResampler(rate, self.sample_rate) if rate != self.sample_rate else None
        )
        self._stream.start_stream()
        if hold and not native_pulse:
            self._hold_clock.synchronize(self._stream.get_time)
        self._thread = threading.Thread(
            target=self._pyaudio_pump,
            args=(self._raw, route),
            name=f"capture-{self.direction.value}",
            daemon=True,
        )
        self._thread.start()

    def _open_pyaudio(self, rate: int, channels: int, index: int | None) -> Any:
        import pyaudio

        assert self._pyaudio is not None
        return self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=index,
            frames_per_buffer=int(rate * CHUNK_DURATION_MS / 1000),
            stream_callback=functools.partial(
                self._callback, inbox=self._raw, device_rate=rate, clock=self._hold_clock
            ),
            start=False,
        )

    def _pyaudio_pump(
        self, inbox: Queue[tuple[int, bytes]], route: HoldInputRoute | None = None
    ) -> None:
        """Convert and deliver PyAudio blocks off the real-time callback thread."""
        try:
            self._consume_pyaudio(inbox, route)
        finally:
            if route is not None:
                route.close()

    def _consume_pyaudio(
        self, inbox: Queue[tuple[int, bytes]], route: HoldInputRoute | None
    ) -> None:
        last_data = time.monotonic()
        while self._running and self._raw is inbox:
            try:
                stamp, raw = inbox.get(timeout=0.1 if route is not None else 0.5)
            except Empty:
                if not self._running or self._raw is not inbox:
                    return
                if route is not None:
                    # An unlinked ALSA stream may never call back again. Check
                    # the subscription's latch, not a new snapshot or marker.
                    try:
                        route.check_active()
                    except HoldRouteError as exc:
                        self._fail(exc)
                        return
                if time.monotonic() - last_data > _STALL_SECONDS:
                    self._fail(OSError("音频设备无数据（可能已拔出或被系统禁用）"))
                    return
                continue
            if not self._running or self._raw is not inbox:
                return
            last_data = time.monotonic()
            if self._hold_clock.needs_sync():
                # stop() owns this lock while joining us. Never wait for it, and
                # never query a stream concurrently with close or after reopen.
                if not self._lock.acquire(blocking=False):
                    continue
                error: CaptureTimingError | None = None
                try:
                    if self._raw is not inbox or self._stream is None:
                        return
                    self._hold_clock.synchronize(self._stream.get_time)
                except CaptureTimingError as exc:
                    error = exc
                finally:
                    self._lock.release()
                if error is not None:
                    self._fail(error)
                    return
            if route is not None:
                assert self.mic_control is not None
                try:
                    # Use the discarded boundary block to start checking a new
                    # press. Delivery rechecks authorization after this I/O.
                    route.verify(stamp or self.mic_control.stamp())
                except HoldRouteError as exc:
                    if self._running and self._raw is inbox:
                        self._fail(exc)
                    return
                if not self._running or self._raw is not inbox:
                    return
            self._deliver_input(stamp, raw)

    def _deliver_input(self, stamp: int, raw: bytes) -> None:
        control = self.mic_control
        if control is not None:
            if control.closed:
                return
            if control.mode == "hold" and self._hold_clock.failed:
                self._fail(CaptureTimingError())
                return
            if problem := control.failure():
                self._fail(OSError(problem))
                return
            if stamp != control.stamp():
                stamp = 0
            if (
                control.mode == "hold"
                and self._resampler is not None
                and stamp != self._resampler_stamp
            ):
                # A full inbox can drop every release block between presses. Never
                # carry the previous utterance's filter history into the new one.
                if self._resampler_stamp:
                    self._resampler.reset()
                self._resampler_stamp = stamp
            if not stamp:
                self._emit_pcm(b"")  # release edge, not speech
                return
        pcm = self._to_target_format(raw)
        if control is None or stamp == control.stamp():
            self._emit_pcm(pcm, stamp)

    def _to_target_format(self, raw: bytes) -> bytes:
        if self._device_channels == self.channels and self._resampler is None:
            return raw
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if self._device_channels > 1:
            samples = samples.reshape(-1, self._device_channels).mean(axis=1)
        if self._resampler is not None:
            samples = self._resampler.process(samples)
        return bytes(np.clip(samples * 32767.0, -32768, 32767).astype(np.int16).tobytes())

    def _fail(self, exc: Exception) -> None:
        logger.warning(f"Audio capture failed ({self.direction.value}): {exc}")
        self._running = False
        if self.on_error is not None:
            with contextlib.suppress(Exception):
                self.on_error(exc)

    def _application_pump(self, stream: ApplicationStream) -> None:
        size = self.sample_rate * CHUNK_DURATION_MS // 1000 * 2
        while self._running and self._application is stream:
            try:
                pcm = stream.read(size)
            except Exception as exc:
                if self._running and self._application is stream:
                    self._fail(exc)
                return
            if self._running and self._application is stream:
                self._emit_pcm(pcm)

    def _start_stream_backend(self) -> None:
        from src.audio.stream import AudioStream

        chunk_size = max(256, int(self.sample_rate * CHUNK_DURATION_MS / 1000))
        assert isinstance(self.device, str)
        self._audio_stream = AudioStream(
            device=self.device,
            sample_rate=self.sample_rate,
            channels=self.channels,
            chunk_size=chunk_size,
        )
        self._audio_stream.open_input()
        self._thread = threading.Thread(
            target=self._poll_stream_loop,
            name=f"capture-{self.direction.value}",
            daemon=True,
        )
        self._thread.start()

    def _poll_stream_loop(self) -> None:
        stream = self._audio_stream
        if stream is None:
            return
        while self._running and self._audio_stream is stream:
            control = self.mic_control
            if control is not None and control.mode == "hold":
                # Even an empty pipe cannot rule out upstream buffering.
                self._fail(CaptureTimingError())
                return
            try:
                samples = stream.read_chunk()
            except Exception as exc:
                if self._running and self._audio_stream is stream:
                    self._fail(exc)
                return
            if not self._running or self._audio_stream is not stream:
                return
            if samples is None:
                import time as _time

                _time.sleep(0.005)
                continue
            pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            if control is not None:
                if problem := control.failure():
                    self._fail(OSError(problem))
                    return
                if control.closed:
                    return
            self._emit_pcm(pcm, 1)

    def _emit_pcm(self, pcm: bytes, stamp: int = 0) -> None:
        """Deliver PCM to low-latency sink and/or the tick queue."""
        if self.on_held_pcm is not None or self.on_pcm is not None:
            try:
                if self.on_held_pcm is not None:
                    self.on_held_pcm(pcm, stamp)
                elif self.on_pcm is not None:
                    self.on_pcm(pcm)
            except Exception as exc:
                logger.debug(f"on_pcm sink failed ({self.direction.value}): {exc}")
            return
        self._queue.put(
            AudioChunk(
                direction=self.direction,
                sample_rate=self.sample_rate,
                channels=self.channels,
                data=pcm,
            )
        )

    def stop(self) -> None:
        """Stop the capture stream."""
        with self._lock:
            self._running = False
            self._cleanup_backends()
            logger.info(f"Audio capture stopped for {self.direction.value}")

    def _cleanup_backends(self) -> None:
        if self._stream is not None:
            # Linux ALSA plugins can wait forever in Pa_StopStream after
            # unlink. This stream is input-only: Pa_CloseStream aborts active
            # I/O and there is no playback buffer to drain.
            if sys.platform != "linux":
                with contextlib.suppress(Exception):
                    self._stream.stop_stream()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None
        if self._pyaudio is not None:
            # Detach old callbacks and wake a consumer waiting on an empty queue.
            retired, self._raw = self._raw, Queue(maxsize=_RAW_QUEUE_MAX)
            with contextlib.suppress(Full):
                retired.put_nowait((0, b""))
            with contextlib.suppress(Exception):
                self._pyaudio.terminate()
            self._pyaudio = None
        if self._application is not None:
            self._application.interrupt()
        if self._audio_stream is not None:
            with contextlib.suppress(OSError):
                self._audio_stream.interrupt_capture()
        if self._thread is not None:
            if self._thread is not threading.current_thread():
                self._thread.join(timeout=2.0)
            self._thread = None
        if self._application is not None:
            self._application.close()
            self._application = None
        if self._audio_stream is not None:
            with contextlib.suppress(Exception):
                self._audio_stream.close()
            self._audio_stream = None

    def _callback(
        self,
        in_data: bytes,
        frame_count: int,
        time_info: dict[str, float],
        status_flags: int,
        *,
        inbox: Queue[tuple[int, bytes]] | None = None,
        device_rate: int | None = None,
        clock: HoldCaptureClock | None = None,
    ) -> tuple[bytes | None, int]:
        import pyaudio

        del status_flags
        if inbox is None:
            inbox = self._raw
        elif not self._running or self._raw is not inbox:
            return (None, pyaudio.paContinue)
        control = self.mic_control
        stamp = 1
        if control is not None:
            if control.mode == "hold":
                # Use native frames before downmixing/resampling, never less than
                # the requested guard even if the driver delivers a short block.
                duration = frame_count / (device_rate or self.sample_rate)
                stamp = (clock or self._hold_clock).stamp(
                    control, time_info, duration, minimum=CHUNK_DURATION_MS / 1000
                )
            else:
                stamp = control.stamp()
            if not stamp:
                in_data = bytes(len(in_data))
        # Real-time thread: VAD/AEC/engine work here would cause input overflows.
        try:
            inbox.put_nowait((stamp, in_data))
        except Full:
            with contextlib.suppress(Empty):
                inbox.get_nowait()
            with contextlib.suppress(Full):
                inbox.put_nowait((stamp, in_data))
        return (None, pyaudio.paContinue)

    def get_chunks(self) -> list[AudioChunk]:
        """Drain all currently queued chunks."""
        chunks: list[AudioChunk] = []
        while True:
            try:
                chunks.append(self._queue.get_nowait())
            except Empty:
                break
        return chunks

    @property
    def capture_pid(self) -> int | None:
        stream = self._audio_stream
        return stream.capture_pid if stream is not None else None

    def is_running(self) -> bool:
        with self._lock:
            return self._running
