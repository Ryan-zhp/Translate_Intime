"""Central registry and change planning for application settings.

The Qt window owns editor widgets, while this module owns the meaning of a
configuration change.  New ``AppConfigModel`` fields are persist-only until
their runtime effect is explicitly registered here.  That makes adding a
setting safe by default and prevents apply logic from being duplicated across
widgets, dialogs, and startup code.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from src.models.config import AppConfigModel


class SettingEffect(StrEnum):
    """Runtime work that may be required after a saved setting changes."""

    PERSIST_ONLY = "persist_only"
    APPLY_LIVE = "apply_live"
    RESTART_CHANNEL = "restart_channel"
    SWITCH_TRANSLATION_MODE = "switch_translation_mode"
    RECONFIGURE_MIC = "reconfigure_mic"
    REOPEN_OVERLAY = "reopen_overlay"
    APPLY_OVERLAY_LOOK = "apply_overlay_look"
    APPLY_THEME = "apply_theme"
    RELOAD_HOTKEYS = "reload_hotkeys"
    RECONFIGURE_MUSIC = "reconfigure_music"
    REFRESH_MODEL_STORAGE = "refresh_model_storage"
    SYNC_PHRASES = "sync_phrases"


@dataclass(frozen=True)
class SettingSpec:
    """Metadata for one top-level ``AppConfigModel`` field."""

    name: str
    section: str = "general"
    effects: frozenset[SettingEffect] = frozenset({SettingEffect.PERSIST_ONLY})
    secret: bool = False

    def has_effect(self, effect: SettingEffect) -> bool:
        return effect in self.effects


@dataclass(frozen=True)
class SettingsChangeSet:
    """Validated before/after pair and the fields that changed between them."""

    before: AppConfigModel
    after: AppConfigModel
    fields: frozenset[str]

    @classmethod
    def between(cls, before: AppConfigModel, after: AppConfigModel) -> SettingsChangeSet:
        if type(before) is not type(after):
            raise TypeError("只能比较同一种配置模型")
        fields = frozenset(
            name
            for name in type(before).model_fields
            if getattr(before, name) != getattr(after, name)
        )
        return cls(before=before, after=after, fields=fields)

    def __bool__(self) -> bool:
        return bool(self.fields)

    def has(self, *names: str) -> bool:
        return bool(self.fields.intersection(names))

    def with_effect(self, effect: SettingEffect) -> frozenset[str]:
        return frozenset(name for name in self.fields if setting_spec(name).has_effect(effect))

    def effects(self) -> frozenset[SettingEffect]:
        return frozenset(effect for name in self.fields for effect in setting_spec(name).effects)


# These groups are deliberately kept in one place.  The UI may use the derived
# sets below, but should not repeat field lists in save/apply handlers.
_SECRET_FIELDS = frozenset(
    {
        "volc_api_key",
        "volc_access_token",
        "volc_iam_ak",
        "volc_iam_sk",
        "economy_dashscope_api_key",
        "economy_llm_api_key",
        "economy_openai_tts_api_key",
    }
)

_EFFECT_GROUPS: dict[SettingEffect, tuple[str, ...]] = {
    SettingEffect.APPLY_LIVE: ("transcript_logging_enabled",),
    SettingEffect.RECONFIGURE_MIC: (
        "input_device",
        "input_device_name",
        "output_device",
        "output_device_name",
        "monitor_device",
        "monitor_device_name",
        "mic_mode",
        "mic_hold_key",
        "play_mic_voice",
        "hotkeys",
        "music_hold_key",
        "music_play_mode",
    ),
    SettingEffect.SWITCH_TRANSLATION_MODE: ("translation_mode",),
    SettingEffect.RESTART_CHANNEL: (
        "game_vocabulary",
        "hotwords",
        "glossary",
        "economy_nllb_model",
        "economy_hymt_model",
        "economy_asr_backend",
        "economy_mt_backend",
        "economy_tts_backend",
        "economy_asr_device",
        "economy_mt_device",
        "economy_tts_device",
        "source_language",
        "target_language",
        "economy_asr_mic_model",
        "economy_asr_game_model",
        "device_preference",
        "model_dir",
    ),
    SettingEffect.APPLY_OVERLAY_LOOK: (
        "subtitle_font_size",
        "subtitle_opacity",
        "subtitle_text_color",
        "subtitle_bg_color",
        "subtitle_follow_theme",
        "subtitle_font_family",
        "subtitle_history_lines",
        "show_original_in_overlay",
        "subtitle_auto_hide",
    ),
    SettingEffect.REOPEN_OVERLAY: ("subtitle_merged",),
    SettingEffect.APPLY_THEME: ("theme_mode",),
    SettingEffect.RELOAD_HOTKEYS: ("hotkeys",),
    SettingEffect.RECONFIGURE_MUSIC: (
        "music_play_mode",
        "music_hold_key",
        "music_hold_delay_ms",
    ),
    SettingEffect.REFRESH_MODEL_STORAGE: (
        "model_dir",
        "model_mirror",
    ),
    SettingEffect.SYNC_PHRASES: (
        "quick_phrases",
        "source_language",
        "target_language",
    ),
}

_SECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "audio": (
        "enable_mic",
        "enable_game",
        "mic_mode",
        "mic_hold_key",
        "input_device",
        "input_device_name",
        "output_device",
        "output_device_name",
        "monitor_device",
        "monitor_device_name",
        "loopback_device",
        "loopback_device_name",
        "play_mic_voice",
        "play_game_voice",
        "capture_backend",
        "original_audio",
        "duck_gain",
        "aec_enabled",
    ),
    "translation": (
        "typed_preferences",
        "game_vocabulary",
        "hotwords",
        "glossary",
        "translation_mode",
        "source_language",
        "target_language",
        "volc_api_key",
        "volc_access_token",
        "volc_speaker_id",
        "volc_speech_rate",
        "economy_asr_backend",
        "economy_asr_mic_model",
        "economy_asr_game_model",
        "economy_mt_backend",
        "economy_nllb_model",
        "economy_hymt_model",
        "economy_tts_backend",
    ),
    "models": (
        "model_dir",
        "model_mirror",
        "device_preference",
        "economy_asr_device",
        "economy_mt_device",
        "economy_tts_device",
    ),
    "subtitle": (
        "subtitle_font_size",
        "subtitle_opacity",
        "subtitle_text_color",
        "subtitle_bg_color",
        "subtitle_font_family",
        "subtitle_follow_theme",
        "subtitle_history_lines",
        "show_original_in_overlay",
        "subtitle_merged",
        "subtitle_auto_hide",
        "theme_mode",
    ),
    "shortcuts": (
        "hotkeys",
        "quick_phrases",
    ),
    "music": (
        "music_folder",
        "music_auto_next",
        "music_play_mode",
        "music_hold_key",
        "music_hold_delay_ms",
    ),
    "diagnostics": (
        "debug_mode",
        "offline_on_start",
        "transcript_logging_enabled",
        "transcript_retention_days",
    ),
}


def _build_registry() -> dict[str, SettingSpec]:
    fields = frozenset(AppConfigModel.model_fields)
    grouped: dict[str, list[str]] = {name: [] for name in fields}
    for section, names in _SECTION_GROUPS.items():
        unknown = set(names) - fields
        if unknown:
            raise RuntimeError(f"设置分组包含不存在的字段: {', '.join(sorted(unknown))}")
        for name in names:
            if not grouped[name]:
                grouped[name].append(section)

    effects_by_field: dict[str, set[SettingEffect]] = {name: set() for name in fields}
    for effect, names in _EFFECT_GROUPS.items():
        unknown = set(names) - fields
        if unknown:
            raise RuntimeError(f"设置效果包含不存在的字段: {', '.join(sorted(unknown))}")
        for name in names:
            effects_by_field[name].add(effect)

    return {
        name: SettingSpec(
            name=name,
            section=grouped[name][0] if grouped[name] else "general",
            effects=frozenset(effects_by_field[name] or {SettingEffect.PERSIST_ONLY}),
            secret=name in _SECRET_FIELDS,
        )
        for name in fields
    }


SETTING_REGISTRY: dict[str, SettingSpec] = _build_registry()


def setting_spec(name: str) -> SettingSpec:
    """Return metadata for a field, with a safe persist-only fallback."""
    try:
        return SETTING_REGISTRY[name]
    except KeyError as exc:
        raise KeyError(f"未知配置字段: {name}") from exc


def secret_fields() -> tuple[str, ...]:
    """Return secret fields in stable order for keyring persistence."""
    return tuple(sorted(name for name, spec in SETTING_REGISTRY.items() if spec.secret))


def fields_with_effect(effect: SettingEffect) -> frozenset[str]:
    """Return all fields that require a given runtime effect."""
    return frozenset(name for name, spec in SETTING_REGISTRY.items() if spec.has_effect(effect))


def config_changes(before: AppConfigModel, after: AppConfigModel) -> SettingsChangeSet:
    """Build the canonical change set used by dirty checks and apply logic."""
    return SettingsChangeSet.between(before, after)


__all__ = [
    "SETTING_REGISTRY",
    "SettingEffect",
    "SettingSpec",
    "SettingsChangeSet",
    "config_changes",
    "fields_with_effect",
    "secret_fields",
    "setting_spec",
]
