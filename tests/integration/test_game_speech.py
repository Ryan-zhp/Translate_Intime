"""Game capture gate to economy captions, with local fake inference and no devices."""

from unittest.mock import Mock, patch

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
