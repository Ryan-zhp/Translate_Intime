"""No model loads: exercise the opt-in preview against the real job and MT paths."""

from argparse import Namespace
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import benchmark_realtime as rt
from scripts.incremental_preview import IncrementalGameEngine, LivePrefix
from src.core.latency import CaptionTrace
from src.engines.base import EngineCallbacks
from src.engines.pipeline.sherpa_asr import SherpaOnnxAsr
from src.models.config import AppConfigModel
from src.models.enums import Direction

GAME = Direction.INBOUND
MIC = Direction.OUTBOUND
FRAME = b"\0\x40" * 640


@pytest.fixture
def experiment(tmp_path, request):
    cfg = AppConfigModel(
        log_dir=str(tmp_path),
        translation_mode="economy",
        economy_asr_backend="local",
        economy_mt_backend="nllb",
    )
    asr = Mock(spec=SherpaOnnxAsr, configured=True, warming_up=False, preview_supported=True)
    asr._lang_key_for_language.return_value = "fixed"
    recognizer = Mock()
    recognizer.is_ready.side_effect = [True, False] * 20
    recognizer.get_result.return_value = "GO"
    asr._recognizers = {"fixed": recognizer}
    asr.recognize.return_value = "Go left."
    mt = Mock(configured=True, warming_up=False)
    mt.translate.return_value = "走！"
    cb = EngineCallbacks(*(Mock() for _ in range(8)))
    engine = IncrementalGameEngine(
        config=cfg,
        callbacks=cb,
        asr={GAME: asr, MIC: Mock(configured=True)},
        mt=mt,
        hybrid=getattr(request, "param", False),
    )
    engine._active.add(GAME)
    try:
        yield engine, recognizer, asr, mt
    finally:
        engine.close()


def test_prefix_uses_only_appended_pcm_and_never_pads_partial():
    rec = Mock()
    rec.is_ready.side_effect = [False, True, True, False, True, False]
    rec.get_result.side_effect = ["GO", Mock(text="go")]
    prefix = LivePrefix(rec, CaptionTrace(1.0), b"\x00\x80")
    assert prefix.append(FRAME) is None
    rec.get_result.assert_not_called()
    assert prefix.append(2 * FRAME) == "Go"
    assert prefix.append(2 * FRAME) is None
    assert prefix.append(3 * FRAME) is None
    stream = rec.create_stream.return_value
    stream.input_finished.assert_not_called()
    assert prefix.decodes == 3
    assert rec.get_result.call_count == 2
    calls = stream.accept_waveform.call_args_list
    assert [len(call.args[1]) for call in calls] == [641, 640, 640]
    assert calls[0].args[1][0] == -1 and np.all(calls[0].args[1][1:] == 0.5)
    with pytest.raises(ValueError):
        prefix.append(FRAME)


def test_new_hypotheses_only_and_final_still_uses_full_backend(experiment):
    engine, rec, asr, mt = experiment
    rec.get_result.side_effect = ["GO", "GO", "GO LEFT"]
    for _ in range(3):
        engine.send_pcm(GAME, FRAME)
        engine._preview_once(GAME)
    assert mt.translate.call_count == 2
    assert engine.stats == {"streams": 1, "decodes": 3, "changes": 2, "errors": 0}
    asr.recognize.assert_not_called()
    engine._poll_buffer(GAME, engine._buffers[GAME], end_turn=True)
    job = engine._lane[GAME].jobs.get_nowait()
    assert job.preview is None
    engine._process_job(job)
    asr.recognize.assert_called_once_with(3 * FRAME, language="en")
    assert engine._callbacks.on_translated_text.call_args.args[-1] is True


def test_stream_reset_and_stale_result_during_decode(experiment):
    engine, rec, _, mt = experiment
    engine.send_pcm(GAME, FRAME)
    rec.decode_stream.side_effect = lambda _: engine._reset_session(GAME)
    engine._preview_once(GAME)
    mt.translate.assert_not_called()
    rec.decode_stream.side_effect = None
    engine.send_pcm(GAME, FRAME)
    engine._preview_once(GAME)
    assert rec.create_stream.call_count == 2 and mt.translate.call_count == 1
    engine._asr_audio_tail[GAME] = FRAME
    engine.send_pcm(GAME, FRAME)
    engine._preview_once(GAME)
    assert rec.create_stream.call_count == 3
    assert mt.translate.call_count == 1
    engine._stop_event.set()
    engine._preview_loop(engine._lane[GAME])
    assert engine._live is None and engine._owner is None


def test_priority_and_decoder_failure_cannot_fall_back_silently(experiment):
    engine, rec, _, mt = experiment
    engine.send_pcm(GAME, FRAME)
    with engine._lane[GAME].decode:
        engine._preview_once(GAME)
    rec.create_stream.assert_not_called()
    rec.decode_stream.side_effect = RuntimeError("offline probe failed")
    with pytest.raises(RuntimeError):
        engine._preview_once(GAME)
    assert engine.stats["errors"] == 1 and engine._live is None
    mt.translate.assert_not_called()


@pytest.mark.parametrize(
    "lang,model,trace",
    [("zh", "sensevoice", True), ("en", "sensevoice", True), ("both", "zip-en", False)],
)
def test_invalid_incremental_route_fails_before_loading(lang, model, trace):
    args = Namespace(
        lang=lang,
        asr="sensevoice",
        game_asr=model if lang != "zh" else None,
        mic_asr=None,
        incremental_game_preview=True,
        trace_jobs=trace,
    )
    with pytest.raises(ValueError, match="incremental-game-preview"):
        rt.run(args)


@pytest.mark.parametrize("experiment", [True], indirect=True)
@pytest.mark.parametrize("first", ["Go", ""])
def test_hybrid_only_switches_on_growth_and_rechecks_final(experiment, first):
    engine, rec, asr, mt = experiment
    asr.reusable_preview = True
    asr.recognize.side_effect = [first, "Go left!"]
    engine.send_pcm(GAME, 19 * FRAME)
    engine._preview_once(GAME)
    asr.recognize.assert_not_called()
    engine.send_pcm(GAME, FRAME)
    engine._preview_once(GAME)
    asr.recognize.assert_called_once_with(20 * FRAME, language="en")
    state = engine._preview_state[GAME]
    engine._preview_once(GAME)
    rec.create_stream.assert_not_called()
    engine.send_pcm(GAME, FRAME)
    if first:
        engine._preview_once(GAME)
        rec.create_stream.assert_not_called()
        state.at = 0.0
    engine._preview_once(GAME)
    assert engine.stats["full_prefixes"] == engine.stats["streams"] == 1
    assert len(rec.create_stream.return_value.accept_waveform.call_args.args[1]) == 21 * 640
    assert mt.translate.call_count == 1
    engine._poll_buffer(GAME, engine._buffers[GAME], end_turn=True)
    job = engine._lane[GAME].jobs.get_nowait()
    engine._process_job(job)
    assert asr.recognize.call_count == 2
    asr.recognize.assert_called_with(21 * FRAME, language="en")
    assert mt.translate.call_count == 2


def test_hybrid_rejects_incompatible_modes_before_model_load():
    args = Namespace(
        lang="en",
        game_asr="zip-en",
        mic_asr=None,
        asr="sensevoice",
        hybrid_game_preview=True,
        trace_jobs=False,
    )
    with pytest.raises(ValueError, match="hybrid-game-preview"):
        rt.run(args)
    args.incremental_game_preview = True
    with pytest.raises(ValueError, match="互斥"):
        rt.run(args)
