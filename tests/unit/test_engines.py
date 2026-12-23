"""Unit tests for dual-engine factory and stubs."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.core.pipeline import DirectionState, TranslationPipeline
from src.engines.base import EngineCallbacks
from src.engines.factory import create_engine
from src.engines.pipeline.engine import EconomyPipelineEngine
from src.engines.volc.engine import VolcTranslationEngine
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.models.subtitle import SubtitleEntry


def _callbacks() -> EngineCallbacks:
    return EngineCallbacks(
        on_source_text=lambda *_a: None,
        on_translated_text=lambda *_a: None,
        on_audio=lambda *_a: None,
        on_error=lambda *_a: None,
        on_status=lambda *_a: None,
        on_usage=lambda *_a: None,
        on_engine_status=lambda *_a: None,
        should_defer_rotate=lambda *_a: False,
    )


def test_factory_creates_volc(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        volc_api_key="00000000-0000-0000-0000-000000000000",
        translation_mode="volc",
    )
    engine = create_engine("volc", config, _callbacks())
    assert isinstance(engine, VolcTranslationEngine)
    assert engine.engine_id == "volc"


def test_factory_creates_economy(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
    )
    engine = create_engine("economy", config, _callbacks())
    assert isinstance(engine, EconomyPipelineEngine)
    assert engine.engine_id == "economy"


def test_economy_start_send_stop_close(tmp_path):
    """Without DashScope key, factory ASR is unconfigured and start fails."""
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_asr_backend="dashscope",
    )
    engine = create_engine("economy", config, _callbacks())
    assert engine.start_direction(Direction.OUTBOUND, play_voice=False) is False
    engine.close()
    assert engine.active_directions == frozenset()


def test_switch_volc_to_economy(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        volc_api_key="00000000-0000-0000-0000-000000000000",
        translation_mode="volc",
    )
    cb = _callbacks()
    volc = create_engine("volc", config, cb)
    with patch.object(volc, "start_direction", return_value=True) as start:
        assert volc.start_direction(Direction.OUTBOUND) is True
        start.assert_called_once()
    volc.close()

    economy = create_engine(
        "economy",
        config.model_copy(
            update={
                "translation_mode": "economy",
                "economy_dashscope_api_key": "sk-test",
            }
        ),
        cb,
    )
    assert economy.engine_id == "economy"
    # DashScope SDK may be absent in CI; e2e covered in test_economy_backends.
    economy.close()


def test_pipeline_mode_property(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_asr_backend="dashscope",
        volc_api_key="",
    )
    pipeline = TranslationPipeline(config)
    assert pipeline.mode == "economy"
    ok, msg = pipeline.can_start()
    assert ok is False
    assert "DashScope" in msg

    config2 = config.model_copy(update={"economy_dashscope_api_key": "sk-test"})
    pipeline2 = TranslationPipeline(config2)
    ok2, msg2 = pipeline2.can_start()
    assert ok2 is True
    assert "经济" in msg2


def test_pipeline_can_start_local_without_dashscope(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_dashscope_api_key="",
        volc_api_key="",
    )
    pipeline = TranslationPipeline(config)
    ok, msg = pipeline.can_start()
    assert ok is True
    assert "本地" in msg or "经济" in msg

    config_lc = config.model_copy(update={"economy_asr_backend": "live_captions"})
    pipeline_lc = TranslationPipeline(config_lc)
    ok_lc, msg_lc = pipeline_lc.can_start()
    assert ok_lc is True
    assert "经济" in msg_lc

    for alias in ("sherpa", "whisper"):
        cfg = config.model_copy(update={"economy_asr_backend": alias})
        ok_a, _ = TranslationPipeline(cfg).can_start()
        assert ok_a is True


def test_pipeline_can_start_economy_default_without_dashscope(tmp_path, monkeypatch):
    """Default economy backend must not require DashScope (local or Live Captions)."""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        economy_dashscope_api_key="",
    )
    from src.engines.pipeline.engine import resolve_economy_asr_backend

    # Model default may still say live_captions; resolve remaps on non-Windows.
    resolved = resolve_economy_asr_backend(config)
    assert resolved in ("live_captions", "local")
    ok, msg = TranslationPipeline(config).can_start()
    assert ok is True
    assert "DashScope" not in msg


def test_load_config_migrates_live_captions_off_windows(tmp_path, monkeypatch) -> None:
    import json

    from src.utils import config_manager

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "source_language": "zh",
                "target_language": "en",
                "economy_asr_backend": "live_captions",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config_manager, "_config_path", lambda: cfg_file)
    monkeypatch.setattr("sys.platform", "linux")
    loaded = config_manager.load_config()
    assert loaded.economy_asr_backend == "local"


def test_economy_asr_requires_dashscope_helper():
    from src.engines.pipeline.engine import (
        economy_asr_requires_dashscope,
        resolve_economy_asr_backend,
    )

    assert resolve_economy_asr_backend(AppConfigModel(economy_asr_backend="local")) == "local"
    assert economy_asr_requires_dashscope(AppConfigModel(economy_asr_backend="local")) is False
    assert (
        economy_asr_requires_dashscope(AppConfigModel(economy_asr_backend="live_captions")) is False
    )
    assert economy_asr_requires_dashscope(AppConfigModel(economy_asr_backend="dashscope")) is True
    assert (
        resolve_economy_asr_backend(AppConfigModel(economy_asr_backend="dashscope")) == "dashscope"
    )


def test_non_windows_live_captions_resolves_to_local(monkeypatch):
    """Live Captions is Windows-only; Linux/macOS must fall back to local ASR."""
    import sys
    from types import SimpleNamespace

    from src.engines.pipeline.engine import (
        build_economy_backends,
        default_economy_asr_backend,
        live_captions_supported,
        resolve_economy_asr_backend,
    )
    from src.engines.pipeline.live_captions_asr import LiveCaptionsAsr

    monkeypatch.setattr(sys, "platform", "linux")
    assert live_captions_supported() is False
    assert default_economy_asr_backend() == "local"
    cfg = AppConfigModel(economy_asr_backend="live_captions")
    assert resolve_economy_asr_backend(cfg) == "local"
    assert resolve_economy_asr_backend(SimpleNamespace(economy_asr_backend="")) == "local"
    assert resolve_economy_asr_backend(SimpleNamespace(economy_asr_backend=None)) == "local"

    asrs, _mt, _tts = build_economy_backends(cfg)
    assert not any(isinstance(a, LiveCaptionsAsr) for a in asrs.values())


def test_windows_live_captions_kept(monkeypatch):
    import sys

    from src.engines.pipeline.engine import (
        build_economy_backends,
        resolve_economy_asr_backend,
    )
    from src.engines.pipeline.live_captions_asr import LiveCaptionsAsr

    monkeypatch.setattr(sys, "platform", "win32")
    cfg = AppConfigModel(economy_asr_backend="live_captions")
    assert resolve_economy_asr_backend(cfg) == "live_captions"
    asrs, _mt, _tts = build_economy_backends(cfg)
    assert all(isinstance(a, LiveCaptionsAsr) for a in asrs.values())


def test_pipeline_wants_volc_false_in_economy(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        translation_mode="economy",
        volc_api_key="00000000-0000-0000-0000-000000000000",
    )
    pipeline = TranslationPipeline(config)
    assert pipeline.wants_volc() is False


def test_pipeline_set_translation_mode_closes_engine(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        volc_api_key="00000000-0000-0000-0000-000000000000",
        translation_mode="volc",
    )
    pipeline = TranslationPipeline(config)
    fake = MagicMock()
    fake.engine_id = "volc"
    fake.active_directions = frozenset()
    pipeline._engine = fake
    pipeline.set_translation_mode("economy")
    fake.close.assert_called()
    assert pipeline._engine is None
    assert pipeline.mode == "economy"
    assert pipeline._config.translation_mode == "economy"


def test_engine_subtitle_emit_streaming(tmp_path):
    config = AppConfigModel(
        log_dir=str(tmp_path / "logs"),
        volc_api_key="00000000-0000-0000-0000-000000000000",
    )
    pipeline = TranslationPipeline(config)
    pipeline._directions[Direction.OUTBOUND] = DirectionState(direction=Direction.OUTBOUND)

    received: list[SubtitleEntry] = []
    pipeline.subtitle_ready.connect(received.append)

    pipeline._on_engine_source(Direction.OUTBOUND, "hello", False)
    pipeline._on_engine_translated(Direction.OUTBOUND, "你好", False)
    assert received
    assert received[-1].is_final is False
    assert received[-1].original_text == "hello"
    assert received[-1].translated_text == "你好"

    pipeline._on_engine_translated(Direction.OUTBOUND, "你好呀", True)
    assert received[-1].is_final is True
    assert received[-1].translated_text == "你好呀"


def test_economy_source_shows_translation_pending_state(tmp_path):
    pipeline = TranslationPipeline(
        AppConfigModel(log_dir=str(tmp_path / "logs"), translation_mode="economy")
    )
    pipeline._directions[Direction.INBOUND] = DirectionState(direction=Direction.INBOUND)
    received: list[SubtitleEntry] = []
    pipeline.subtitle_ready.connect(received.append)

    pipeline._on_engine_source(Direction.INBOUND, "A complete sentence", False)

    assert received[-1].original_text == "A complete sentence"
    assert received[-1].translated_text == "正在翻译…"
    assert received[-1].is_final is False


def test_independent_callouts_keep_all_audio_chunks_in_both_directions(tmp_path):
    pipeline = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path)))
    pipeline._player = MagicMock()
    pipeline._play_outbound_voice = pipeline._play_inbound_voice = True
    out, inc = Direction.OUTBOUND, Direction.INBOUND
    pipeline._directions = {d: DirectionState(direction=d) for d in (out, inc)}
    received = []
    pipeline.subtitle_ready.connect(received.append)
    for d in (out, out, inc, out):
        pipeline._on_engine_source(d, "快撤", False)
        pipeline._on_engine_source(d, "快撤", True)
        pipeline._on_engine_translated(d, "Fall back!", True)
        pipeline._on_engine_audio(d, b"aa")
        pipeline._on_engine_audio(d, b"bb")
    pipeline._play_outbound_voice = False
    pipeline._on_engine_audio(out, b"muted")
    assert [c.args[0] for c in pipeline._player.play.call_args_list] == [b"aa", b"bb"] * 4
    finals = [entry for entry in received if entry.is_final]
    assert [entry.direction for entry in finals] == [out, out, inc, out]
    assert all(
        entry.original_text == "快撤" and entry.translated_text == "Fall back!" for entry in finals
    )


def test_subtitle_latency_only_measures_matched_translations(tmp_path):
    pipeline = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path)))
    out, inc = Direction.OUTBOUND, Direction.INBOUND
    pipeline._directions = {d: DirectionState(direction=d) for d in (out, inc)}
    samples = []
    pipeline.latency_reported.connect(samples.append)
    with patch("src.core.pipeline.time") as clock:
        clock.monotonic.return_value = 0.0
        pipeline._on_engine_source(out, "Go", False)
        clock.monotonic.return_value = 0.25
        pipeline._on_engine_source(inc, "撤", True)
        pipeline._on_engine_source(out, "Go B", True)
        pipeline._on_engine_translated(out, "去", False)
        assert samples == []
        clock.monotonic.return_value = 0.5
        pipeline._on_engine_translated(inc, "Retreat!", True)
        clock.monotonic.return_value = 10.5
        pipeline._on_engine_translated(out, "去 B 点", True)
        pipeline._on_engine_translated(out, "去 B 点", True)
        for cancel in (pipeline._on_engine_source, pipeline._on_engine_translated):
            pipeline._on_engine_source(out, "cancel", False)
            cancel(out, "", True)
            pipeline._on_engine_translated(out, "late", True)
    assert samples == [250, 10500]


def test_stop_channel_discards_inflight_subtitle_timer(tmp_path):
    pipeline = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path)))
    direction = Direction.OUTBOUND
    pipeline._directions[direction] = DirectionState(direction=direction)
    pipeline._outbound_active = True
    pipeline._on_engine_source(direction, "old session", False)
    pipeline.stop_channel(direction)
    assert pipeline._directions[direction].first_source_at is None
    assert not pipeline._directions[direction].last_source


def test_correction_invalidates_only_its_own_preview_and_cancel_is_not_a_final(tmp_path):
    p = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path)))
    p._directions = {d: DirectionState(direction=d) for d in Direction}
    p._subtitle_logger = MagicMock()
    entries, cancellations = [], []
    p.subtitle_ready.connect(entries.append)
    p.subtitle_cancelled.connect(cancellations.append)
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    p._on_engine_source(game, "Push mid", False)
    p._on_engine_translated(game, "进攻中路", False)
    p._on_engine_source(mic, "来帮忙", False)
    p._on_engine_translated(mic, "Help", False)
    p._on_engine_source(game, "Do not push mid", True)
    assert entries[-1].original_text == "Do not push mid"
    assert entries[-1].translated_text == "…"
    assert p._directions[mic].last_translated == "Help"
    for cancel in (p._on_engine_source, p._on_engine_translated):
        p._on_engine_source(game, "cancel this", False)
        cancel(game, "", True)
        p._on_engine_translated(game, "late", True)
    assert cancellations == [game, game]
    assert not any(e.is_final for e in entries)
    p._subtitle_logger.log.assert_not_called()
    p._on_engine_source(game, "Fall back", True)
    p._on_engine_translated(game, "撤退", True)
    assert entries[-1].translated_text == "撤退" and entries[-1].is_final
    p._subtitle_logger.log.assert_called_once_with(entries[-1])


def test_retired_volc_client_cannot_emit_text_into_restarted_session(tmp_path):
    p = TranslationPipeline(AppConfigModel(log_dir=str(tmp_path), volc_api_key="mock"))
    engine = VolcTranslationEngine(config=p._config, callbacks=p._engine_callbacks())
    d = Direction.INBOUND
    p._directions[d] = DirectionState(direction=d)
    events = []
    p.subtitle_ready.connect(events.append)
    with (
        patch("src.engines.volc.engine.VolcRuntime"),
        patch("src.engines.volc.engine.VolcASTClient") as client,
    ):
        assert engine.start_direction(d)
        old = client.call_args.kwargs
        p.write_metrics.reset(d)
        old["on_source_text"]("old source", True)
        old["on_translated_text"]("old translation", True)
        assert not events
