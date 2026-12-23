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

FULL = lp.ProfileContext("en", "zh", offline=False, llama=True, qwen=True, ram_gib=16)


def test_profiles_follow_input_language_and_only_write_active_fields():
    light, balanced, quality = lp.local_profiles(FULL)
    assert light.models == (SENSEVOICE, NLLB)
    assert light.game == light.mic == SENSEVOICE
    assert balanced.models == (SENSEVOICE, lp.HY2)
    assert quality.models == (lp.QWEN, SENSEVOICE, lp.HY3)
    assert "economy_hymt_model" not in light.fields
    assert "economy_nllb_model" not in balanced.fields
    assert all(not p.problem for p in (light, balanced, quality))
    assert all(
        lp.profile_source(model).manifest for p in (light, balanced, quality) for model in p.models
    )
    for row, rev in zip(
        (light, balanced, quality),
        lp.local_profiles(replace(FULL, game="zh", mic="en")),
        strict=True,
    ):
        assert (rev.game, rev.mic) == (row.mic, row.game)
    assert "economy_asr_mic_model" not in lp.local_profiles(replace(FULL, mic=None))[0].fields
    assert "economy_asr_game_model" not in lp.local_profiles(replace(FULL, game=None))[0].fields


@pytest.mark.parametrize("offline,llama", [(True, True), (False, False)])
def test_fallback_deduplicates_only_identical_choices(offline, llama):
    ctx = replace(FULL, offline=offline, llama=llama, qwen=False)
    rows = lp.local_profiles(ctx)
    assert all(row.translation == NLLB for row in rows)
    assert rows[1].problem == "同「轻量」" and "Qwen" in rows[2].problem
    rows = lp.local_profiles(replace(ctx, game="ja", mic="ko"))
    assert rows[0].models == (SENSEVOICE, NLLB) and not rows[0].problem
    assert rows[1].problem == rows[2].problem == "同「轻量」"


@pytest.mark.parametrize("ram,enabled", [(None, 3), (2.9, 0), (3, 1), (6, 2), (12, 3)])
def test_profile_ram_floors(ram, enabled):
    assert sum(not row.problem for row in lp.local_profiles(replace(FULL, ram_gib=ram))) == enabled


def test_unavailable_runtime_is_scoped_to_models_that_need_it():
    for ctx in (
        replace(FULL, game=None, mic=None),
        replace(FULL, mic="fr"),
        replace(FULL, device_problem="GPU"),
    ):
        assert all(row.problem for row in lp.local_profiles(ctx))
    rows = lp.local_profiles(replace(FULL, missing_modules=frozenset({"ctranslate2"})))
    assert "ctranslate2" in rows[0].problem and not rows[1].problem
    rows = lp.local_profiles(replace(FULL, mic=None, missing_modules=frozenset({"sherpa_onnx"})))
    assert rows[1].problem and not rows[2].problem


def test_profile_inspection_deduplicates_and_verifies_offline_read_only(tmp_path, monkeypatch):
    calls = []

    def source(model):
        calls.append(model)
        item = ModelFile(model, 3, sha256(b"abc").hexdigest())
        return ModelSource(model, "", (), tmp_path, manifest=RepoManifest("", "", (item,)))

    monkeypatch.setattr(lp, "profile_source", source)
    rows = lp.local_profiles(replace(FULL, offline=True))
    for model in (NLLB, SENSEVOICE, lp.QWEN):
        (tmp_path / model).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / model).write_bytes(b"abc")
    (tmp_path / lp.QWEN).write_bytes(b"bad")
    statuses = lp.inspect_profiles(rows, True)
    assert [s.blocked for s in statuses] == [False, True, True]
    assert len(calls) == len(set(calls)) == 3 and not list(tmp_path.rglob("*.sha256"))
    online = lp.inspect_profiles(rows, False)
    assert [s.blocked for s in online] == [False, True, False]
    assert online[0].label == online[2].label == "文件已存在"
    (tmp_path / SENSEVOICE).write_bytes(b"a")
    assert "待下载" in lp.inspect_profiles(rows, False)[0].label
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
def test_light_english_only_keeps_single_small_model(game, mic):
    light, balanced, _ = lp.local_profiles(replace(FULL, game=game, mic=mic, offline=True))
    assert light.models == (ZIPFORMER_EN, NLLB)
    assert not balanced.problem and balanced.models == (SENSEVOICE, NLLB)


def test_light_duplex_builds_one_recognizer_and_does_not_change_auto():
    from src.engines.pipeline.engine import build_channel_asr
    from src.engines.pipeline.model_catalog import resolve_asr_model
    from src.models.config import AppConfigModel
    from src.models.enums import Direction

    light = lp.local_profiles(FULL)[0]
    cfg = AppConfigModel(**light.fields)
    backends = build_channel_asr(cfg)
    assert backends[Direction.INBOUND] is backends[Direction.OUTBOUND]
    assert resolve_asr_model("auto", "en") == ZIPFORMER_EN
