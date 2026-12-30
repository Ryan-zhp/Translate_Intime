"""Opt-in wall-clock Zipformer experiment; only the preview worker owns the live stream."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from scripts.replay_jobs import TracedEngine
from src.core.latency import CaptionTrace
from src.core.latency import InferenceStage as Stage
from src.engines.pipeline.asr import AsrBackend
from src.engines.pipeline.engine import _AsrLane, _PreviewState
from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr, _recase_english
from src.models.enums import Direction


class LivePrefix:
    """Consume append-only snapshots. Never flush a partial or use future samples for gain."""

    def __init__(self, recognizer: Any, trace: CaptionTrace, overlap: bytes) -> None:
        self.recognizer = recognizer
        self.stream = recognizer.create_stream()
        self.trace = trace
        self.overlap = overlap
        self.length = 0
        self.previous = ""
        self.decodes = 0

    def append(self, audio: bytes) -> str | None:
        if len(audio) < self.length:
            raise ValueError("预览音频长度回退")
        if len(audio) == self.length:
            return None
        new = audio[self.length :] if self.length else self.overlap + audio
        self.stream.accept_waveform(16000, np.frombuffer(new, "<i2").astype(np.float32) / 32768.0)
        self.length = len(audio)
        before = self.decodes
        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)
            self.decodes += 1
        if self.decodes == before:
            return None
        result = self.recognizer.get_result(self.stream)
        text = _recase_english((result if isinstance(result, str) else result.text).strip())
        if text == self.previous:
            return None
        self.previous = text
        return text


class IncrementalGameEngine(TracedEngine):
    """Keep normal final ASR (including gain and padding), mic, MT and retry policy."""

    def __init__(self, *, hybrid: bool = False, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.hybrid = hybrid
        self._live: LivePrefix | None = None
        self._owner: _PreviewState | None = None
        self.stats = dict.fromkeys(("streams", "decodes", "changes", "errors"), 0)

        if hybrid:
            self.stats["full_prefixes"] = 0

    def _preview_loop(self, lane: _AsrLane) -> None:
        if Direction.INBOUND not in lane.directions:
            return super()._preview_loop(lane)
        try:
            self._run_previews(lane, 0.04)
        finally:
            self._live = self._owner = None

    def _decode_preview(
        self, direction: Direction, state: _PreviewState, asr: AsrBackend, now: float
    ) -> None:
        if direction != Direction.INBOUND:
            return super()._decode_preview(direction, state, asr, now)
        # The normal preview loop catches transient failures. Never report a
        # successful comparison if an experimental decoder failed silently.
        try:
            if self.hybrid:
                # Decode one gain-normalized, padded prefix using the normal path.
                # Even an empty first result counts, so we never loop on silence.
                if not state.audio_len:
                    super()._decode_preview(direction, state, asr, now)
                    if state.audio_len:
                        self.stats["full_prefixes"] += 1
                    return
                if state.shown and now - state.at < state.interval:
                    return
            self._append_game(state, asr)
        except Exception:
            self.stats["errors"] += 1
            self._live = None
            raise

    def _append_game(self, state: _PreviewState, asr: AsrBackend) -> None:
        d = Direction.INBOUND
        if self._owner is not state:
            self._live = None
            self._owner = state
        if not self.inference.allow_preview(d, repeat=bool(state.shown)):
            return
        if state.shown and any(other.has_priority_work() for other in self._lanes):
            return
        with self._capture_lock[d]:
            session = self._capture_session.get(d, self._session(d))
            audio, caption = self._buffers[d].preview()
        if caption is None or not audio or (self.hybrid and len(audio) <= state.audio_len):
            return
        lane = self._lane[d]
        if not lane.decode.acquire(blocking=False):
            return
        started = time.perf_counter()
        try:
            if (
                lane.has_priority_work()
                or self._stale_text(d, session)
                or state.generation != self._preview_gen[d]
                or state.chunk_seq != self._chunk_seq[d]
            ):
                return
            overlap = self._asr_audio_tail[d]
            live = self._live
            if live is None or live.trace is not caption or live.overlap != overlap:
                if not isinstance(asr, SherpaOnnxAsr):
                    raise RuntimeError("需要本地 Zipformer")
                live = self._live = LivePrefix(
                    asr._recognizers[asr._lang_key_for_language("en")], caption, overlap
                )
                self.stats["streams"] += 1
            if live.length == len(audio):
                return
            stage = Stage.REPEAT_PREVIEW if live.length or self.hybrid else Stage.FIRST_PREVIEW
            before = live.decodes
            with self.inference.measure(d, stage):
                text = live.append(audio)
            self.stats["decodes"] += live.decodes - before
        finally:
            lane.decode.release()
        if text is not None:
            self.stats["changes"] += 1
            self._present_preview(d, state, session, caption, text, overlap, started)
