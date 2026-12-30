"""Callout rules in the economy engine; no model, account or devices required."""

from unittest.mock import Mock

import pytest

from src.core.pipeline import TranslationPipeline
from src.engines.pipeline.engine import EconomyPipelineEngine, _Job
from src.engines.pipeline.glossary import DamagedTermsError, Glossary
from src.models.config import AppConfigModel
from src.models.enums import Direction


def translate(terms, text, mt):
    return Glossary(terms).translate(mt, text, source_lang="en", target_lang="zh")


def echo():
    mt = Mock(configured=True, warming_up=False)
    mt.translate.side_effect = lambda text, **_: text
    return mt


def test_complete_callout_uses_literal_mapping_without_mt_or_recursion():
    mt = echo()
    terms = {"T": "T方", "CT": "CT方", "CT方": "CT Side", "CT Spawn": "警家"}
    assert translate(terms, "CT!", mt) == "CT方!"
    assert translate(terms, "CT Spawn?", mt) == "警家?"
    mt.translate.assert_not_called()


def test_mixed_text_uses_boundaries_and_never_rewrites_a_restored_term():
    mt = echo()
    terms = {"T": "T方", "CT": "CT方", "Mid": "中路", "Mid Doors": "中门", "中门": "Mid Doors"}
    assert (
        translate(terms, "They saw CT near Mid Doors, not Midnight.", mt)
        == "They saw CT方 near 中门, not Midnight."
    )
    assert translate(terms, "CT2 CT_id Midway mid", mt) == "CT2 CT_id Midway mid"
    assert translate(terms, "走Mid，等CT", mt) == "走中路，等CT方"
    assert translate({"A+B": r"\1"}, "watch A+B", mt) == r"watch \1"


def test_target_only_correction_is_single_pass():
    mt = Mock()
    mt.translate.return_value = "你好世界，Midnight"
    assert (
        translate({"世界": "WORLD", "WORLD": "地球", "Mid": "中路"}, "hello", mt)
        == "你好WORLD，Midnight"
    )


def test_restores_each_occurrence_in_translated_order_with_model_spacing():
    mt = Mock()
    mt.translate.return_value = "＿ ＿ ｇ １ ＿ ＿，__ G 0 __，__G2__"
    assert translate({"Mid": "中路", "CT": "CT方"}, "Mid, CT, Mid", mt) == "CT方，中路，中路"
    assert mt.translate.call_args.args[0] == "__G0__, __G1__, __G2__"


def test_marker_literal_does_not_collide_with_allocated_slots():
    mt = echo()
    assert translate({"Mid": "中路"}, "__G0__ Mid", mt) == "__G0__ 中路"
    assert mt.translate.call_args.args[0] == "__G0__ __G1__"


@pytest.mark.parametrize("bad", ["gone", "__G0__ __G0__", "__G9__", "__G0__ __G2__"])
def test_damaged_terms_do_not_trigger_a_second_translation(bad):
    mt = Mock()
    mt.translate.return_value = bad
    with pytest.raises(DamagedTermsError):
        translate({"Mid": "中路"}, "hold Mid", mt)
    mt.translate.assert_called_once()


def make_engine(text, mt):
    callbacks = Mock(write_metrics=None)
    asr = Mock(configured=True, warming_up=False)
    asr.recognize.return_value = text
    engine = EconomyPipelineEngine(
        config=AppConfigModel(translation_mode="economy", glossary={"Mid": "中路"}),
        callbacks=callbacks,
        asr=asr,
        mt=mt,
    )
    engine._enqueue_tts = Mock()
    return engine, callbacks


def test_missing_term_is_reported_without_speaking_the_broken_result():
    mt = Mock(warming_up=False)
    mt.translate.return_value = "__G3__"
    engine, callbacks = make_engine("hold Mid", mt)
    engine._process_job(_Job(Direction.OUTBOUND, bytes(3200), "en", "zh", True, end_turn=True))
    assert any("术语" in call.args[0] for call in callbacks.on_status.call_args_list)
    callbacks.on_translated_text.assert_not_called()
    engine._enqueue_tts.assert_not_called()
    engine.close()


@pytest.mark.parametrize("warming", [False, True])
def test_three_rapid_nonoverlap_jobs_reach_both_subtitles_and_speech(warming):
    mt = echo()
    mt.warming_up = warming
    engine, cb = make_engine("Go!", mt)
    for _ in range(3):
        engine._process_job(_Job(Direction.OUTBOUND, bytes(3200), "en", "zh", True))
    if warming:
        cb.on_translated_text.assert_not_called()
        mt.warming_up = False
    engine._flush_stable_text(force=True)
    assert [call.args[1] for call in cb.on_translated_text.call_args_list] == ["Go!"] * 3
    assert engine._enqueue_tts.call_count == 3
    engine.close()


def test_pcm_overlap_is_not_a_new_game_callout():
    engine, cb = make_engine("Go!", echo())
    for cut in (True, False):
        engine._process_job(_Job(Direction.OUTBOUND, bytes(3200), "en", "zh", True, mid_speech=cut))
    engine._flush_stable_text(force=True)
    cb.on_translated_text.assert_called_once_with(Direction.OUTBOUND, "Go!", True)
    engine._enqueue_tts.assert_called_once()
    engine.close()


@pytest.mark.parametrize(
    "change", [{"glossary": {"Mid": "中路"}}, {"hotwords": ["Mid"]}, {"target_language": "ja"}]
)
def test_changed_corpus_or_language_rebuilds_only_idle_engine(tmp_path, monkeypatch, change):
    pipeline = TranslationPipeline(
        AppConfigModel(log_dir=str(tmp_path), translation_mode="economy")
    )
    first = Mock(engine_id="economy", active_directions={Direction.OUTBOUND})
    second = Mock(engine_id="economy", active_directions=set())
    monkeypatch.setattr("src.core.pipeline.create_engine", Mock(side_effect=[first, second]))
    assert pipeline._ensure_engine() is first
    pipeline._config = pipeline._config.model_copy(update=change)
    assert pipeline._ensure_engine() is first
    first.close.assert_not_called()
    first.active_directions.clear()
    assert pipeline._ensure_engine() is second
    first.close.assert_called_once()
    pipeline.close_engine()


def test_game_vocabulary_selects_each_direction_without_changing_custom_terms():
    from src.utils.hotword_files import channel_corpus

    cfg = AppConfigModel(game_vocabulary="DOTA2", hotwords=["custom"], glossary={"Dire": "夜魇方"})
    words, terms = channel_corpus(cfg, "en", "zh")
    assert words[0] == "custom" and "Radiant" in words
    assert list(terms)[0] == "Dire" and terms["Dire"] == "夜魇方"
    assert terms["Radiant"] == "天辉" and "天辉" not in terms
    assert channel_corpus(cfg, "zh", "en")[1]["天辉"] == "Radiant"
    for game, source in [("DOTA2", "ja"), ("", "en"), ("../DOTA2", "en")]:
        other = cfg.model_copy(update={"game_vocabulary": game})
        assert channel_corpus(other, source, "zh") == (["custom"], {"Dire": "夜魇方"})
    assert cfg.hotwords == ["custom"] and cfg.glossary == {"Dire": "夜魇方"}


def test_game_callouts_use_directional_glossary_in_both_channels():
    mt = echo()
    engine = EconomyPipelineEngine(
        config=AppConfigModel(game_vocabulary="DOTA2"), callbacks=Mock(), asr=Mock(), mt=mt
    )
    try:
        assert engine._translate_sentence("Radiant!", source_lang="en", target_lang="zh") == "天辉!"
        assert engine._translate_sentence("天辉", source_lang="zh", target_lang="en") == "Radiant"
        mt.translate.assert_not_called()
    finally:
        engine.close()


def test_game_asr_shares_hint_budget_but_split_models_get_only_their_direction(monkeypatch):
    from src.engines.pipeline import engine

    monkeypatch.setattr(engine, "_build_local_asr", lambda words, *_: words)
    cfg = AppConfigModel(
        game_vocabulary="DOTA2",
        hotwords=["custom"],
        economy_asr_backend="local",
        economy_asr_mic_model="sensevoice",
        economy_asr_game_model="sensevoice",
    )
    shared = engine.build_channel_asr(cfg)
    assert shared[Direction.INBOUND] is shared[Direction.OUTBOUND]
    assert shared[Direction.INBOUND][0] == "custom"
    assert {"Radiant", "天辉"} <= set(shared[Direction.INBOUND][:50])
    cfg.economy_asr_game_model = "other"
    split = engine.build_channel_asr(cfg)
    assert "Radiant" in split[Direction.INBOUND] and "天辉" not in split[Direction.INBOUND]
    assert "天辉" in split[Direction.OUTBOUND] and "Radiant" not in split[Direction.OUTBOUND]
