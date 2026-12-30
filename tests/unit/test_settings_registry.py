from __future__ import annotations

from src.core.settings import (
    SETTING_REGISTRY,
    SettingEffect,
    config_changes,
    fields_with_effect,
    secret_fields,
    setting_spec,
)
from src.models.config import AppConfigModel


def test_registry_covers_every_top_level_config_field() -> None:
    assert set(SETTING_REGISTRY) == set(AppConfigModel.model_fields)
    assert all(spec.name == name for name, spec in SETTING_REGISTRY.items())


def test_runtime_effect_groups_are_centralized() -> None:
    assert "translation_mode" in fields_with_effect(SettingEffect.SWITCH_TRANSLATION_MODE)
    assert "economy_hymt_model" in fields_with_effect(SettingEffect.RESTART_CHANNEL)
    assert "subtitle_font_size" in fields_with_effect(SettingEffect.APPLY_OVERLAY_LOOK)
    assert "theme_mode" in fields_with_effect(SettingEffect.APPLY_THEME)
    assert "hotkeys" in fields_with_effect(SettingEffect.RELOAD_HOTKEYS)
    assert "music_hold_delay_ms" in fields_with_effect(SettingEffect.RECONFIGURE_MUSIC)


def test_secret_fields_are_registered_once_for_keyring_and_json() -> None:
    assert set(secret_fields()) == {
        "volc_api_key",
        "volc_access_token",
        "volc_iam_ak",
        "volc_iam_sk",
        "economy_dashscope_api_key",
        "economy_llm_api_key",
        "economy_openai_tts_api_key",
    }
    assert all(setting_spec(name).secret for name in secret_fields())


def test_unregistered_runtime_behavior_is_persist_only() -> None:
    spec = setting_spec("debug_mode")
    assert spec.effects == frozenset({SettingEffect.PERSIST_ONLY})


def test_config_changes_are_shared_by_dirty_and_apply_paths() -> None:
    before = AppConfigModel()
    after = before.model_copy(update={"theme_mode": "nola_dark", "debug_mode": True})

    changes = config_changes(before, after)

    assert changes
    assert changes.fields == frozenset({"theme_mode", "debug_mode"})
    assert changes.has("theme_mode")
    assert not changes.has("missing_field")
    assert changes.with_effect(SettingEffect.APPLY_THEME) == frozenset({"theme_mode"})
    assert changes.effects() == frozenset({SettingEffect.APPLY_THEME, SettingEffect.PERSIST_ONLY})
