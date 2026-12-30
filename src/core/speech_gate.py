"""Voice Activity Detection (VAD) gate for filtering audio chunks."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.core.audio_pre_roll import AudioPreRoll
from src.core.silero_vad import SileroVadEngine
from src.models.config import AppConfigModel
from src.utils.logger import logger


def _pcm16_rms(pcm: bytes) -> float:
    """RMS of little-endian int16 PCM normalised to 0..1."""
    if len(pcm) % 2:
        raise ValueError("PCM16 buffer length must be even")
    if not pcm:
        return 0.0
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(samples * samples))) / 32768.0


# 灵敏度档位对应的 RMS 阈值（归一化 0..1，对应 16bit RMS / 32768）
# 数值越小越灵敏（更容易判定为语音）
_SENS_THRESHOLDS = {
    "very_loose": 0.0015,  # -66 dBFS：几乎最灵敏，适用于安静环境 / 低音量麦克风
    "loose": 0.0025,  # -60 dBFS：宽松
    "low": 0.005,  # -56 dBFS
    "medium": 0.008,  # -58 dBFS
    "high": 0.014,  # -57 dBFS
    "strict": 0.025,  # -32 dBFS
}

_QUIET_CONFIRM_BLOCKS = 5

_SILERO_THRESHOLDS = {
    "very_loose": 0.25,
    "loose": 0.30,
    "low": 0.35,
    "medium": 0.50,
    "high": 0.70,
    "strict": 0.82,
}


@dataclass
class VADStats:
    rms: float = 0.0
    open: bool = False
    backend: str = "rms"
    speech_prob: float = 0.0


@dataclass
class GateResult:
    passed: bool
    opened_now: bool = False
    preroll: bytes = b""

    @property
    def pass_(self) -> bool:
        return self.passed

    def __getattr__(self, name: str) -> bool:
        if name == "pass":
            return self.passed
        raise AttributeError(name)


class SpeechGate:
    """VAD 门控：优先 Silero ONNX，可回退到 RMS 电平检测。"""

    def __init__(
        self,
        *,
        profile: str = "mic",
        sensitivity: str = "medium",
        sample_rate: int = 16000,
        open_ms: int = 80,
        hangover_ms: int = 600,
        backend: str = "auto",
        preroll_ms: int = 300,
        silero_engine: SileroVadEngine | None = None,
    ) -> None:
        self._profile = profile
        self._sample_rate = sample_rate
        self._sensitivity = sensitivity
        self._backend_requested = (backend or "auto").lower()
        self._backend = "rms"
        self._open_ms = open_ms
        self._hangover_ms = hangover_ms
        self._threshold = _SENS_THRESHOLDS.get(sensitivity, _SENS_THRESHOLDS["medium"])
        self._silero_threshold = _SILERO_THRESHOLDS.get(sensitivity, _SILERO_THRESHOLDS["medium"])
        self._silero = silero_engine
        self._silero_warned = False
        self._analysis = bytearray()
        self._silero_failed = False
        self._last_prob = 0.0
        self._game_peak = 0.0
        self._quiet_stream: SileroVadEngine | None = None
        self._quiet_run = 0
        self._quiet_onset_blocks = 0
        self._quiet_failed = False

        self._active_counter = 0
        self._hangover_counter = 0
        self._is_open = False
        self._last_rms = 0.0
        self._preroll_bytes = max(0, preroll_ms) * sample_rate // 1000 * 2
        # Confirmation audio belongs to the utterance even with pre-roll disabled.
        capacity = max(self._preroll_bytes // 2, math.ceil(open_ms * sample_rate / 1000) + 512)
        if profile == "game" and self._backend_requested != "rms":
            capacity = max(
                capacity, math.ceil(open_ms * sample_rate / 1000) + _QUIET_CONFIRM_BLOCKS * 512
            )
        self._pre_roll = AudioPreRoll(capacity_samples=capacity)
        self._set_block_size(max(1, sample_rate // 50))
        self._select_backend()

    @classmethod
    def from_config(
        cls, config: AppConfigModel, profile: str, *, silero_engine: SileroVadEngine | None = None
    ) -> SpeechGate:
        """Resolve per-input overrides once, before capture starts."""
        sensitivity, preroll = config.vad_policy(profile)
        return cls(
            profile=profile,
            sensitivity=sensitivity,
            open_ms=config.vad_open_ms,
            hangover_ms=config.vad_hangover_ms,
            backend=config.vad_backend,
            preroll_ms=preroll,
            silero_engine=silero_engine,
        )

    @property
    def sensitivity(self) -> str:
        return self._sensitivity

    @property
    def preroll_ms(self) -> int:
        return round(self._preroll_bytes * 500 / self._sample_rate)

    def _set_block_size(self, samples: int) -> None:
        self._block_samples = samples
        block_ms = samples * 1000 / self._sample_rate
        # Keep microphone onset immediate for barge-in. Game effects need confirmation.
        self._open_blocks = (
            max(1, math.ceil(self._open_ms / block_ms)) if self._profile == "game" else 1
        )
        self._hangover_blocks = max(1, math.ceil(self._hangover_ms / block_ms))
        self._active_counter = 0
        self._hangover_counter = self._hangover_blocks if self._is_open else 0

    def process(self, pcm: bytes) -> GateResult:
        """Account for actual samples, not capture callbacks (which vary in size)."""
        if not pcm:
            return GateResult(False)
        self._maybe_promote_silero()
        if self._backend == "silero":
            self._update_rms_stat(pcm)
        was_open = self._is_open
        passed = False
        onset_bytes = 0
        previous_bytes = len(self._analysis)
        self._analysis.extend(pcm)
        offset = 0
        while len(self._analysis) - offset >= self._block_samples * 2:
            size = self._block_samples * 2
            raw = bytes(self._analysis[offset : offset + size])
            rescued = False
            if self._backend == "silero":
                try:
                    assert self._silero is not None
                    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                    self._last_prob = self._silero.prob(samples)
                    if self._profile == "game" and not self._quiet_failed:
                        quiet = self._quiet_game_prob(samples)
                        rescued = self._last_prob < self._silero_threshold <= quiet
                        self._last_prob = max(self._last_prob, quiet)
                    triggered = self._last_prob >= self._silero_threshold
                except Exception as exc:
                    logger.warning(f"Silero VAD 推理失败，回退 RMS VAD: {exc}")
                    self._silero_failed = True
                    self._backend = "rms"
                    self._last_prob = 0.0
                    self._set_block_size(max(1, self._sample_rate // 50))
                    continue  # Reprocess only the yet-unconsumed samples.
            else:
                self._last_rms = _pcm16_rms(raw)
                triggered = self._last_rms >= self._threshold
            offset += size
            if not self._active_counter or not triggered:
                self._quiet_onset_blocks = 0
            if rescued and not self._is_open:
                # Keep the extra evidence even with user pre-roll set to zero.
                self._quiet_onset_blocks = max(
                    self._quiet_onset_blocks, _QUIET_CONFIRM_BLOCKS - 1 - self._active_counter
                )
            self._update_gate(triggered)
            if self._is_open and not passed:
                confirmed = self._open_blocks + self._quiet_onset_blocks
                onset_bytes = max(0, previous_bytes + confirmed * size - offset)
                passed = True
        if offset:
            del self._analysis[:offset]
        passed = passed or self._is_open
        opened_now = passed and not was_open
        preroll = b""
        if opened_now:
            history = self._pre_roll.drain()
            keep = max(self._preroll_bytes, onset_bytes)
            if keep:
                preroll = history[-keep:]
        elif not passed:
            # Never replay already forwarded speech or hangover on the next rise.
            self._pre_roll.push(pcm)
        return GateResult(passed=passed, opened_now=opened_now, preroll=preroll)

    def _quiet_game_prob(self, samples: np.ndarray) -> float:
        """A second opinion for quiet game speech; never change the primary VAD state."""
        # 32 ms blocks, immediate attack, ~0.54 s peak half-life. Keep silence
        # and normal-level effects out of this stream. Only analysis is scaled.
        self._game_peak = max(0.96 * self._game_peak, float(np.abs(samples).max()))
        if not 0.0005 < self._game_peak < 0.08:
            if self._quiet_stream is not None:
                self._quiet_stream.reset()
            self._quiet_run = 0
            return 0.0
        try:
            if self._quiet_stream is None:
                assert self._silero is not None
                self._quiet_stream = self._silero.new_stream()
            gain = 0.08 / max(0.01, self._game_peak)  # at most 8x
            prob = self._quiet_stream.prob(samples * gain)
            # Require 160 ms of strong evidence before counting toward the
            # regular onset rule. A transient or weak score must not open it.
            self._quiet_run = self._quiet_run + 1 if prob >= 0.90 else 0
            return prob if self._quiet_run >= _QUIET_CONFIRM_BLOCKS else 0.0
        except Exception as exc:
            self._quiet_failed = True
            logger.warning(f"低音量游戏声辅助检测已停用，保留原始 Silero 检测: {exc}")
            return 0.0

    def accept(self, pcm: bytes) -> bool:
        """Backward-compatible API: True means this chunk should pass."""
        return self.process(pcm).passed

    def take_preroll(self) -> bytes:
        history = self._pre_roll.drain()
        return history[-self._preroll_bytes :] if self._preroll_bytes else b""

    def clear_preroll(self) -> None:
        self._pre_roll.clear()

    def _select_backend(self) -> None:
        requested = self._backend_requested
        if requested == "rms":
            self._backend = "rms"
            return
        if self._silero is None:
            self._silero = SileroVadEngine(sample_rate=self._sample_rate)
        self._silero.start_loading()
        self._maybe_promote_silero()
        if self._backend == "silero":
            return
        self._backend = "rms"
        if requested in {"auto", "silero"} and not self._silero_warned:
            logger.info("Silero VAD 后台加载中，暂用 RMS SpeechGate")
            self._silero_warned = True

    def _maybe_promote_silero(self) -> None:
        if self._backend == "silero" or self._backend_requested == "rms" or self._silero_failed:
            return
        if self._silero is None or not self._silero.is_available():
            return
        self._backend = "silero"
        self._set_block_size(512)
        logger.info("Silero VAD 已就绪，切换到 ONNX 后端")

    def _update_rms_stat(self, pcm: bytes) -> None:
        try:
            self._last_rms = _pcm16_rms(pcm)
        except ValueError:
            self._last_rms = 0.0

    def _update_gate(self, triggered: bool) -> None:
        if triggered:
            self._active_counter += 1
            if self._is_open or self._active_counter >= self._open_blocks:
                self._is_open = True
                self._hangover_counter = self._hangover_blocks
            return
        self._active_counter = 0
        if self._hangover_counter:
            self._hangover_counter -= 1
        else:
            self._is_open = False

    def stats(self) -> VADStats:
        return VADStats(
            rms=self._last_rms,
            open=self._is_open,
            backend=self._backend,
            speech_prob=self._last_prob,
        )

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def profile(self) -> str:
        return self._profile
