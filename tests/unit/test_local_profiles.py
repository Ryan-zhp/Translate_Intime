"""Local presets resolve only the active input channels, without running any engine."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest

from src.core import local_profiles as lp
from src.engines.pipeline.model_catalog import SENSEVOICE, ZIPFORMER_EN
from src.engines.pipeline.model_sources import ModelSource
from src.engines.pipeline.nllb_mt import DEFAULT_NLLB_MODEL as NLLB
from src.utils.model_fetch import ModelFile, RepoManifest

FULL = lp.ProfileContext("en", "zh", offline=False, llama=True, ram_gib=16)


def test_profiles_follow_input_language_and_only_write_active_fields():
    daily, short, alternate = rows = lp.local_profiles(FULL)
    assert daily.game == daily.mic == SENSEVOICE
    assert "economy_hymt_model" not in short.fields
    assert "economy_nllb_model" not in alternate.fields
    assert all(not p.problem for p in rows)
    assert all(lp.profile_source(model).manifest for p in rows for model in p.models)
    for row, rev in zip(rows, lp.local_profiles(replace(FULL, game="zh", mic="en")), strict=True):
        assert (rev.game, rev.mic) == (row.mic, row.game)
    assert all(
        "economy_asr_mic_model" not in p.fields for p in lp.local_profiles(replace(FULL, mic=None))
    )
    assert all(
        "economy_asr_game_model" not in p.fields
        for p in lp.local_profiles(replace(FULL, game=None))
    )


@pytest.mark.parametrize("offline", [True, False])
@pytest.mark.parametrize("llama", [True, False])
def test_shortcuts_are_distinct_for_all_language_and_channel_pairs(offline, llama):
    from itertools import product

    from src.engines.pipeline.model_catalog import supports_asr_language
    from src.models.config import AppConfigModel

    for game, mic in product((None, "en", "zh", "ja", "ko"), repeat=2):
        rows = lp.local_profiles(replace(FULL, game=game, mic=mic, offline=offline, llama=llama))
        expected = 1 + ("en" in (game, mic)) + llama if game or mic else 0
        assert len(rows) == len({frozenset(row.fields.items()) for row in rows}) == expected
        for row in rows:
            assert not row.problem and (llama or row.translation == NLLB)
            assert AppConfigModel(**row.fields).model_dump().items() >= row.fields.items()
            for lang, model in ((game, row.game), (mic, row.mic)):
                assert (model is None) == (lang is None)
                if lang:
                    assert supports_asr_language(model, lang)


@pytest.mark.parametrize(
    "ram,recommendation_index,floor", [(1, 0, 3), (2, 1, 3), (5, 2, 6), (6, 2, 0)]
)
def test_profile_ram_is_advisory_not_a_silent_disable(ram, recommendation_index, floor):
    rows = lp.local_profiles(replace(FULL, ram_gib=ram))
    assert all(not row.problem for row in rows)
    if floor:
        assert f"至少 {floor} GiB" in rows[recommendation_index].recommendation
    else:
        assert not rows[recommendation_index].recommendation


def test_unavailable_runtime_is_scoped_to_models_that_need_it():
    for ctx in (
        replace(FULL, mic="fr"),
        replace(FULL, device_problem="GPU"),
    ):
        assert all(row.problem for row in lp.local_profiles(ctx))
    rows = lp.local_profiles(replace(FULL, missing_modules=frozenset({"ctranslate2"})))
    assert all("ctranslate2" in row.problem for row in rows[:2]) and not rows[2].problem
    rows = lp.local_profiles(replace(FULL, mic=None, missing_modules=frozenset({"sherpa_onnx"})))
    assert all("sherpa_onnx" in row.problem for row in rows)


def test_profile_inspection_deduplicates_and_verifies_offline_read_only(tmp_path, monkeypatch):
    calls = []

    def source(model):
        calls.append(model)
        item = ModelFile(model, 3, sha256(b"abc").hexdigest())
        return ModelSource(model, "", (), tmp_path, manifest=RepoManifest("", "", (item,)))

    monkeypatch.setattr(lp, "profile_source", source)
    rows = lp.local_profiles(replace(FULL, offline=True, llama=False))
    for model in (NLLB, SENSEVOICE, ZIPFORMER_EN):
        (tmp_path / model).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / model).write_bytes(b"abc")
    (tmp_path / ZIPFORMER_EN).write_bytes(b"bad")
    statuses = lp.inspect_profiles(rows, True)
    assert [s.blocked for s in statuses] == [False, True]
    assert len(calls) == len(set(calls)) == 3 and not list(tmp_path.rglob("*.sha256"))
    online = lp.inspect_profiles(rows, False)
    assert [s.blocked for s in online] == [False, False]
    assert online[0].label == "文件已校验"
    assert online[1].label.startswith("待修复") and online[1].state == "invalid"
    (tmp_path / SENSEVOICE).write_bytes(b"a")
    assert "待修复" in lp.inspect_profiles(rows, False)[0].label
    (tmp_path / SENSEVOICE).write_bytes(b"abc")
    (tmp_path / NLLB).unlink()
    assert all(s.blocked for s in lp.inspect_profiles(rows, True))


def test_qwen_preflight_rejects_old_transformers_without_importing_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from src.gui import main_window as mw

    monkeypatch.setattr(mw, "_module_available", lambda name: True)
    spec = SimpleNamespace(submodule_search_locations=[str(tmp_path)])
    monkeypatch.setattr(mw.importlib.util, "find_spec", lambda name: spec)
    assert "transformers" in mw._qwen_dependency_problem()
    (tmp_path / "models" / "qwen3_asr").mkdir(parents=True)
    assert not mw._qwen_dependency_problem()


@pytest.mark.parametrize("game,mic", [("en", None), (None, "en"), ("en", "en")])
def test_english_only_keeps_single_small_model_for_short_words(game, mic):
    daily, short, alternate = lp.local_profiles(replace(FULL, game=game, mic=mic, offline=True))
    assert daily.models == (SENSEVOICE, NLLB)
    assert short.models == (ZIPFORMER_EN, NLLB)
    assert not alternate.problem and alternate.models == (SENSEVOICE, lp.HY2)


def test_daily_duplex_builds_one_recognizer_and_does_not_change_auto():
    from src.engines.pipeline.engine import build_channel_asr
    from src.engines.pipeline.model_catalog import resolve_asr_model
    from src.models.config import AppConfigModel
    from src.models.enums import Direction

    daily = lp.local_profiles(FULL)[0]
    cfg = AppConfigModel(**daily.fields)
    backends = build_channel_asr(cfg)
    assert backends[Direction.INBOUND] is backends[Direction.OUTBOUND]
    assert resolve_asr_model("auto", "en") == ZIPFORMER_EN


@pytest.mark.parametrize("error", [ImportError, OSError, AttributeError, RuntimeError])
def test_native_failure_blocks_only_sherpa_profiles_once_per_inspection(monkeypatch, error):
    from unittest.mock import Mock

    probe = Mock(side_effect=error("libonnxruntime.so missing"))
    monkeypatch.setattr(lp.importlib, "import_module", probe)
    rows = lp.local_profiles(replace(FULL, mic=None))
    statuses = lp.inspect_profiles(rows, False)
    assert statuses == (lp.FileStatus("Sherpa 运行库加载失败", True),) * 3
    probe.assert_called_once_with("sherpa_onnx")

    probe.side_effect = None
    assert all(not status.blocked for status in lp.inspect_profiles(rows, False))
    assert probe.call_count == 3
    probe.assert_called_with("llama_cpp")


def test_no_enabled_channel_has_no_shortcuts():
    assert not lp.local_profiles(replace(FULL, game=None, mic=None))


def test_duplex_shortcut_separates_english_callouts_from_daily_subtitles():
    daily, short, alternate = lp.local_profiles(FULL)
    assert daily.title == "日常字幕" and daily.models == (SENSEVOICE, NLLB)
    assert short.title == "英语短词"
    assert (short.game, short.mic, short.translation) == (ZIPFORMER_EN, SENSEVOICE, NLLB)
    assert alternate.models == (SENSEVOICE, lp.HY2)


def test_missing_llama_does_not_rebrand_nllb_or_offer_unavailable_models():
    ctx = replace(FULL, game="ja", mic="ko", llama=False)
    (only,) = lp.local_profiles(ctx)
    assert only.models == (SENSEVOICE, NLLB) and not only.problem
    assert "llama" not in only.details()


@pytest.mark.parametrize(
    "failure",
    [
        ModuleNotFoundError("jinja2"),
        OSError("libllama"),
        RuntimeError("bad library"),
        AttributeError("Llama"),
    ],
)
def test_broken_llama_runtime_blocks_only_the_hymt_shortcut(monkeypatch, failure):
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    probe = Mock(side_effect=[SimpleNamespace(OfflineRecognizer=object), failure])
    monkeypatch.setattr(lp.importlib, "import_module", probe)
    rows = lp.local_profiles(FULL)
    statuses = lp.inspect_profiles(rows, False)
    assert [s.blocked for s in statuses] == [False, False, True]
    assert "llama.cpp" in statuses[-1].label
    assert probe.call_args_list == [call("sherpa_onnx"), call("llama_cpp")]
