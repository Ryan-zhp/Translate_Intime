"""Game capture gate to economy captions, with local fake inference and no devices."""

from unittest.mock import Mock, patch

import pytest

from src.core.pipeline import DirectionState, TranslationPipeline
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.models.config import AppConfigModel
from src.models.enums import Direction


def test_game_vad_routes_selected_detector_and_sends_confirmed_pcm_once(tmp_path, monkeypatch):
    d = Direction.INBOUND
    silero = Mock()
    silero.is_available.return_value = True
    silero.prob.side_effect = [0.01] * 6 + [0.91] * 3 + [0.01] * 5
    monkeypatch.setattr("src.core.speech_gate.SileroVadEngine", lambda **_: silero)
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        vad_backend="auto",
        vad_open_ms=80,
        vad_hangover_ms=32,
        vad_preroll_ms=0,
    )
    pipeline = TranslationPipeline(cfg)
    pipeline._directions[d] = DirectionState(d)
    pipeline._vad_inbound = pipeline._make_vad("game")
    assert pipeline._vad_inbound.backend == "silero"
    asr = Mock(configured=True, warming_up=False)
    asr.recognize.return_value = "Go!"
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "走！"
    engine = EconomyPipelineEngine(
        config=cfg, callbacks=pipeline._engine_callbacks(), asr=asr, mt=mt
    )
    pipeline._engine = engine
    engine._active.add(d)
    entries = []
    pipeline.subtitle_ready.connect(entries.append)
    loud = b"\x00\x20" * 512
    voice = b"\x00\x08" * 512
    try:
        with patch("src.engines.pipeline.utterance.time") as clock:
            clock.monotonic.return_value = 10
            for _ in range(6):
                pipeline._engine_direct_pcm(d, loud)
            assert not engine._buffers[d].has_audio
            for block in [voice] * 3 + [loud] * 5:
                pipeline._engine_direct_pcm(d, block)
            clock.monotonic.return_value = 10.6
            engine._poll_active_buffers()
        job = engine._lane[d].jobs.get_nowait()
        assert job.pcm == voice * 3 + loud
        engine._process_job(job)
        engine._flush_stable_text(force=True)
        assert [e.translated_text for e in entries if e.is_final] == ["走！"]
    finally:
        engine.close()


def test_game_vad_can_be_disabled_or_explicitly_level_only(tmp_path, monkeypatch):
    loader = Mock()
    monkeypatch.setattr("src.core.speech_gate.SileroVadEngine", loader)
    cfg = AppConfigModel(log_dir=str(tmp_path), vad_game_enabled=False)
    pipeline = TranslationPipeline(cfg)
    assert pipeline._make_vad("game") is None
    cfg.vad_game_enabled = True
    cfg.vad_backend = "rms"
    assert pipeline._make_vad("game").backend == "rms"
    loader.assert_not_called()


def test_gate_comparison_counts_delivery_and_rejects_fallback():
    import pytest

    from scripts.check_game_gate import compare, measure_gate

    model = Mock()
    model.is_available.return_value = True
    model.prob.return_value = 0.0
    clip = b"\x00\x10" * 3200
    result = compare([clip], model, clip)
    assert result["original"]["rms"]["opened"] == 1
    assert result["original"]["silero"]["opened"] == 0
    assert result["impulse"]["rms"]["opened"] == 0
    assert model.reset.call_count == 6
    model.prob.side_effect = RuntimeError("broken")
    with pytest.raises(RuntimeError, match="回退"):
        measure_gate(clip, model, AppConfigModel())


def test_game_overrides_do_not_change_mic_or_force_disabled_detector(tmp_path):
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        vad_backend="rms",
        vad_sensitivity="high",
        vad_preroll_ms=240,
        vad_game_sensitivity="low",
        vad_game_preroll_ms=0,
    )
    pipe = TranslationPipeline(cfg)
    game, mic = pipe._make_vad("game"), pipe._make_vad("mic")
    assert (game.sensitivity, game.preroll_ms) == ("low", 0)
    assert (mic.sensitivity, mic.preroll_ms) == ("high", 240)
    voice = (300).to_bytes(2, "little") * 320
    for _ in range(3):
        assert not game.process(voice).passed
        assert not mic.process(voice).passed
    assert game.process(voice).preroll == voice * 3
    cfg.vad_game_enabled = cfg.vad_enabled = False
    assert pipe._make_vad("game") is None and pipe._make_vad("mic") is None
    assert pipe._make_vad("mic", force=True).sensitivity == "high"


def test_legacy_vad_fields_inherit_without_replacing_zero(tmp_path):
    cfg = AppConfigModel(
        log_dir=str(tmp_path), vad_backend="rms", vad_sensitivity="low", vad_preroll_ms=0
    )
    pipe = TranslationPipeline(cfg)
    for profile in ("mic", "game"):
        gate = pipe._make_vad(profile)
        assert (gate.sensitivity, gate.preroll_ms) == ("low", 0)


def test_silero_game_and_mic_use_separate_state_and_preroll(monkeypatch):
    from src.core.speech_gate import SpeechGate

    models = [Mock(), Mock()]
    for model in models:
        model.is_available.return_value = True
        model.prob.return_value = 0.4
    monkeypatch.setattr("src.core.speech_gate.SileroVadEngine", Mock(side_effect=models))
    cfg = AppConfigModel(vad_game_sensitivity="low", vad_game_preroll_ms=600)
    game = SpeechGate.from_config(cfg, "game")
    mic = SpeechGate.from_config(cfg, "mic")
    frame = b"\x00\x01" * 512
    assert game.preroll_ms == 600 and mic.preroll_ms == cfg.vad_preroll_ms
    for _ in range(2):
        assert not game.process(frame).passed
        assert not mic.process(frame).passed
    assert game.process(frame).opened_now and not mic.process(frame).passed
    models[1].prob.return_value = 0.6
    assert mic.process(frame).opened_now
    assert models[0].prob.call_count == 3 and models[1].prob.call_count == 4


def test_next_draft_survives_earlier_translation_and_retries_without_new_pcm(tmp_path, qtbot):
    import threading

    from PyQt6.QtCore import Qt

    def wait_done(jobs):
        # Bounded Queue.join(), without pumping unrelated Qt timers while the
        # first translation is deliberately blocked or the retry is expiring.
        with jobs.all_tasks_done:
            assert jobs.all_tasks_done.wait_for(lambda: not jobs.unfinished_tasks, timeout=2)

    d = Direction.INBOUND
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
        economy_live_preview=False,
    )
    pipeline = TranslationPipeline(cfg)
    pipeline._directions[d] = DirectionState(d)
    pipeline._subtitle_logger = Mock()
    asr = Mock(configured=True, preview_supported=True, predecode_on_pause=False, warming_up=False)
    asr.recognize.side_effect = lambda pcm, **kw: "first" if len(pcm) < 30000 else "second"
    mt = Mock(configured=True, warming_up=False)
    started, release = threading.Event(), threading.Event()

    def translate(text, **kwargs):
        if text == "first":
            started.set()
            assert release.wait(5)
        return "t:" + text

    mt.translate.side_effect = translate
    engine = EconomyPipelineEngine(
        config=cfg, callbacks=pipeline._engine_callbacks(), asr=asr, mt=mt
    )
    # Drive the preview tick and both boundaries explicitly. Record emission
    # synchronously, then independently check delivery on the Qt thread.
    engine._poll_active_buffers = Mock()
    entries, delivered = [], []
    pipeline.subtitle_ready.connect(entries.append, Qt.ConnectionType.DirectConnection)
    pipeline.subtitle_ready.connect(delivered.append, Qt.ConnectionType.QueuedConnection)
    try:
        assert engine.start_direction(d)
        engine.send_pcm(d, b"\0\x10" * 3200)
        engine.finish_utterance(d)
        assert started.wait(2)
        wait_done(engine._lane[d].jobs)
        assert entries[-1].original_text == "first"
        engine.send_pcm(d, b"\0\x10" * 16000)
        engine._preview_once(d)
        assert entries[-1].original_text == "second"
        assert not any(e.is_final for e in entries)
        release.set()
        wait_done(engine._mt_jobs)
        assert not engine.pending_translations(d)
        assert entries[-1].original_text == "first"
        assert entries[-1].is_final and entries[-1].preserve_draft
        engine._preview_once(d)
        assert entries[-1].translated_text == "t:second"
        engine.finish_utterance(d)
        wait_done(engine._lane[d].jobs)
        wait_done(engine._mt_jobs)
        assert [(e.original_text, e.translated_text) for e in entries if e.is_final] == [
            ("first", "t:first"),
            ("second", "t:second"),
        ]
        assert pipeline._subtitle_logger.log.call_count == 2
        qtbot.waitUntil(lambda: delivered == entries)
    finally:
        release.set()
        engine.close()


def test_empty_final_asr_withdraws_only_the_visible_preview(tmp_path):
    from threading import Thread

    d = Direction.INBOUND
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="hymt",
    )
    pipe = TranslationPipeline(cfg)
    pipe._directions[d] = DirectionState(d)
    pipe._subtitle_logger = Mock()
    asr = Mock(configured=True, warming_up=False, preview_supported=True)
    asr.recognize.side_effect = ["Go!", None]
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "走！"
    engine = EconomyPipelineEngine(config=cfg, callbacks=pipe._engine_callbacks(), asr=asr, mt=mt)
    engine._active.add(d)
    engine._mt_worker = Thread()  # Select atomic captions without running a real worker.
    cancelled = []
    entries = []
    pipe.subtitle_cancelled.connect(cancelled.append)
    pipe.subtitle_ready.connect(entries.append)
    try:
        engine.send_pcm(d, b"\x00\x08" * 16000)
        engine._preview_once(d)
        assert entries[-1].translated_text == "走！"
        engine.send_pcm(d, bytes(6400))
        engine._poll_buffer(d, engine._buffers[d], end_turn=True)
        job = engine._lane[d].jobs.get_nowait()
        engine._process_job(job)
        assert cancelled == [d]
        assert pipe._directions[d].draft is None
        assert not any(e.is_final for e in entries)
        assert not engine._pending_text and not engine.pending_translations(d)
        pipe._subtitle_logger.log.assert_not_called()
    finally:
        engine._mt_worker = None
        engine.close()


@pytest.mark.parametrize("aec", [False, True])
def test_held_native_capture_starts_a_clean_job_even_without_a_release_block(
    tmp_path, monkeypatch, aec
):
    from types import SimpleNamespace

    from src.core.audio_capture import AudioCapture
    from src.core.echo_canceller import EchoCanceller, PlaybackReference
    from src.core.mic_control import MicControl
    from src.utils.audio_utils import StreamResampler

    now = 10.0
    monkeypatch.setattr("src.core.mic_control.time", SimpleNamespace(monotonic=lambda: now))
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        mic_mode="hold",
    )
    d = Direction.OUTBOUND
    pipe = TranslationPipeline(cfg)
    engine = EconomyPipelineEngine(config=cfg, callbacks=pipe._engine_callbacks(), asr=Mock())
    pipe._engine = engine
    engine._active.add(d)
    pipe._outbound_active = True
    if aec:
        pipe._aec = EchoCanceller(PlaybackReference())
    capture = AudioCapture(d, 3)
    capture._resampler = StreamResampler(48000, 16000)
    control = pipe._mic = capture.mic_control = MicControl("hold")
    capture._hold_clock.synchronize(lambda: now)
    capture.on_held_pcm = lambda pcm, stamp: pipe._mic_pcm(control, pcm, stamp)
    jobs = engine._lane[d].jobs

    def feed(value, ms):
        frames = ms * 48
        info = {"current_time": now, "input_buffer_adc_time": now - ms / 1000}
        capture._callback(value.to_bytes(2, "little") * frames, frames, info, 0, device_rate=48000)
        capture._deliver_input(*capture._raw.get_nowait())

    try:
        control.hold(True)
        now += 0.06
        feed(12000, 80)  # starts before key down
        now += 0.04
        feed(4000, 45 if aec else 40)  # leave half an AEC block pending
        control.hold(False)
        control.hold(True)  # no intervening callback
        # The first block after a gap might span this second press. Simulate
        # queue eviction: even its zeroed boundary never reaches the consumer.
        now += 0.05
        timing = {"current_time": now, "input_buffer_adc_time": now - 0.04}
        capture._callback(b"\x00\x20" * 1920, 1920, timing, 0, device_rate=48000)
        assert capture._raw.get_nowait() == (0, bytes(3840))
        now += 0.04
        feed(0, 40)
        control.hold(False)
        now += 0.04
        feed(12000, 40)
        first, second = jobs.get_nowait(), jobs.get_nowait()
        assert first.end_turn and second.end_turn and jobs.empty()
        assert len(first.pcm) == 1280 and any(first.pcm)
        assert second.pcm == bytes(1280)
        assert not engine._buffers[d].has_audio
    finally:
        engine.close()
