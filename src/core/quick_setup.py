"""Build a validated quick-start configuration without touching the live session."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.audio.device_guard import (
    is_system_loopback_capture,
    is_vb_cable_input,
    is_virtual_or_loopback_input,
    shares_physical_output_path,
    validate_channel_devices,
)
from src.core.mic_control import mic_problem
from src.core.quality_presets import apply_quality_preset
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.config_manager import merge_config_updates


@dataclass(frozen=True)
class Endpoint:
    device: int | str
    name: str

    @property
    def cable(self) -> bool:
        return is_vb_cable_input(self.name, self.device)

    @property
    def local(self) -> bool:
        return not self.cable and not is_virtual_or_loopback_input(self.name, self.device)

    @property
    def loopback(self) -> bool:
        return is_system_loopback_capture(self.name, self.device)


@dataclass(frozen=True)
class SetupChoices:
    duplex: bool
    language: str
    game_language: str
    preset: str
    cloud: bool
    application: bool
    game: Endpoint | None
    mic: Endpoint | None
    output: Endpoint | None
    monitor: Endpoint | None

    def engine_config(self, base: AppConfigModel) -> AppConfigModel:
        """Use the same model choices for offline checks and final save."""
        if self.language == self.game_language:
            raise ValueError("我的语言和游戏语言不能相同。")
        if self.preset not in {"balanced", "turbo", "private"}:
            raise ValueError("请选择性能预设。")
        private = self.preset == "private"
        if self.cloud and (private or offline.enabled() or base.offline_on_start):
            raise ValueError("离线模式不能使用云端同传。")
        quality = "turbo" if self.preset == "turbo" else "balanced"
        defaults = AppConfigModel()
        changes: dict[str, Any] = {
            **asdict(apply_quality_preset(quality)),
            "quality_preset": quality,
            "source_language": self.language,
            "target_language": self.game_language,
            "enable_game": True,
            "enable_mic": self.duplex,
            "play_game_voice": False,
            "play_mic_voice": self.duplex,
            "show_game_subtitle": True,
            "show_mic_subtitle": True,
            "capture_backend": "application" if self.application else "loopback",
            "translation_mode": "volc" if self.cloud else "economy",
        }
        if not self.cloud:
            if self.duplex and self.game_language not in {"zh", "en"}:
                raise ValueError("本地语音只支持中文或英文报点。请改选「只看字幕」或更换游戏语言。")
            changes.update(
                economy_asr_backend="local",
                economy_mt_backend="nllb",
                economy_tts_backend="kokoro",
                economy_utterance_silence_ms=180
                if quality == "turbo"
                else defaults.economy_utterance_silence_ms,
                economy_sentence_pause_ms=450
                if quality == "turbo"
                else defaults.economy_sentence_pause_ms,
            )
        if private:
            changes.update(offline_on_start=True, transcript_logging_enabled=False)
        return merge_config_updates(base, **changes)

    def build(self, base: AppConfigModel) -> AppConfigModel:
        return self.route_config(self.engine_config(base))

    def route_config(self, base: AppConfigModel, *, diagnostic: bool = False) -> AppConfigModel:
        changes: dict[str, Any] = {}
        if not self.application:
            if not self.game or not self.game.loopback:
                raise ValueError("请选择扬声器或耳机的系统回采，或改用「指定应用」。")
            changes.update(loopback_device=self.game.device, loopback_device_name=self.game.name)
        if not self.duplex:
            changes.update(mic_mode="continuous", monitor_device=None, monitor_device_name="")
            return merge_config_updates(base, **changes)
        if not self.mic or not self.mic.local:
            raise ValueError("请明确选择真实麦克风，不要使用回采设备。")
        if not self.output or not self.output.cable:
            raise ValueError("未选虚拟声卡。请安装或配置虚拟线，或返回选择「只看字幕」。")
        changes.update(
            mic_mode="continuous" if diagnostic else "hold",
            play_mic_voice=True,
            input_device=self.mic.device,
            input_device_name=self.mic.name,
            output_device=self.output.device,
            output_device_name=self.output.name,
            monitor_device=self.monitor.device if self.monitor else None,
            monitor_device_name=self.monitor.name if self.monitor else "",
        )
        cfg = merge_config_updates(base, **changes)
        if problem := mic_problem(cfg):
            raise ValueError(problem)
        if self.game and not self.application:
            issues = validate_channel_devices(
                "mic",
                input_device=self.mic.device,
                input_name=self.mic.name,
                output_device=self.output.device,
                output_name=self.output.name,
                loopback_device=self.game.device,
                loopback_name=self.game.name,
                play_mic_voice=True,
                game_channel_active=True,
            )
            for issue in issues:
                if issue.level == "error":
                    raise ValueError(issue.message)
            if self.monitor and (
                self.game.device == f"{self.monitor.device}.monitor"
                or shares_physical_output_path(
                    output_device=self.monitor.device,
                    output_name=self.monitor.name,
                    loopback_device=self.game.device,
                    loopback_name=self.game.name,
                )
            ):
                raise ValueError("游戏声音会包含耳返。请关闭耳返，或改用「指定应用」。")
        return cfg
