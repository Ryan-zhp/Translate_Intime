"""No device, service, or credentials required for the quick setup rules."""

import threading
from dataclasses import replace
from unittest.mock import MagicMock

import pytest

from src.audio import diagnostics
from src.core.quick_setup import Endpoint, SetupChoices
from src.models.config import AppConfigModel
from src.utils import config_manager, offline

MIC = Endpoint(0, "USB Mic")
CABLE = Endpoint(3, "CABLE Input")
EAR = Endpoint("headphones", "USB Headphones")
GAME = Endpoint("speaker.monitor", "Monitor of Speaker")
CHOICES = SetupChoices(True, "zh", "en", "balanced", False, False, GAME, MIC, CABLE, EAR)


def test_legacy_config_is_not_first_launch(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config_manager, "_config_path", lambda: path)
    assert config_manager.is_first_launch()
    for text in ("{}", "{broken"):
        path.write_text(text)
        assert not config_manager.is_first_launch()
        assert path.read_text() == text


def test_turbo_has_real_tuning_and_balanced_restores_it():
    cfg = AppConfigModel(hotwords=["Roshan"], economy_mt_cache_size=42, mic_hold_key="<f11>")
    fast = replace(CHOICES, preset="turbo").build(cfg)
    assert fast.input_device == 0 and fast.monitor_device == EAR.device
    assert fast.enable_mic and fast.enable_game and fast.mic_mode == "hold"
    assert fast.play_mic_voice and not fast.play_game_voice
    assert fast.economy_utterance_silence_ms < cfg.economy_utterance_silence_ms
    assert fast.economy_sentence_pause_ms < cfg.economy_sentence_pause_ms
    assert fast.vad_open_ms < cfg.vad_open_ms and fast.quality_preset == "turbo"
    balanced = CHOICES.build(fast)
    for attr in (
        "vad_open_ms",
        "economy_utterance_silence_ms",
        "economy_sentence_pause_ms",
        "hotwords",
        "economy_mt_cache_size",
        "mic_hold_key",
    ):
        assert getattr(balanced, attr) == getattr(cfg, attr)
    assert cfg.mic_mode == "continuous"


def test_private_disables_logging_and_keeps_local_only():
    cfg = replace(CHOICES, preset="private").build(
        AppConfigModel(
            economy_asr_backend="dashscope", economy_mt_backend="llm", economy_tts_backend="edge"
        )
    )
    assert cfg.offline_on_start and not cfg.transcript_logging_enabled
    assert cfg.translation_mode == "economy" and cfg.economy_asr_backend == "local"
    assert cfg.economy_mt_backend == "nllb" and cfg.economy_tts_backend == "kokoro"
    with pytest.raises(ValueError, match="离线"):
        replace(CHOICES, cloud=True).build(cfg)
    assert CHOICES.build(cfg).offline_on_start


def test_cli_offline_cannot_select_cloud(monkeypatch):
    monkeypatch.setattr(offline, "enabled", lambda: True)
    with pytest.raises(ValueError, match="离线"):
        replace(CHOICES, cloud=True).build(AppConfigModel())


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"language": "en"}, "语言"),
        ({"mic": None}, "真实麦克风"),
        ({"mic": GAME}, "真实麦克风"),
        ({"output": EAR}, "虚拟声卡"),
        ({"game": None}, "回采"),
        ({"game": CABLE}, "回采"),
        ({"monitor": CABLE}, "独立"),
        ({"game": Endpoint("headphones.monitor", "Monitor of Headphones")}, "耳返"),
        ({"cloud": True, "preset": "private"}, "离线"),
    ],
)
def test_reject_unsafe_configuration(options, error):
    with pytest.raises(ValueError, match=error):
        replace(CHOICES, **options).build(AppConfigModel())


def test_subtitles_only_needs_no_cable_and_does_not_leave_direct_armed():
    cfg = replace(CHOICES, duplex=False, game=None, application=True, mic=None, output=None).build(
        AppConfigModel(mic_mode="direct", play_mic_voice=True)
    )
    assert not cfg.enable_mic and not cfg.play_mic_voice and not cfg.play_game_voice
    assert cfg.mic_mode != "direct" and cfg.monitor_device is None
    assert cfg.capture_backend == "application" and cfg.show_game_subtitle


@pytest.mark.parametrize("device", [CABLE, Endpoint(0, "Unknown")])
def test_diagnostics_cannot_write_virtual_or_reused_device(monkeypatch, device):
    player = MagicMock()
    player.list_devices.return_value = [
        {"index": 0, "name": "Speakers"},
        {"index": 3, "name": "CABLE Input"},
    ]
    monkeypatch.setattr(diagnostics, "AudioPlayer", player)
    with pytest.raises(ValueError):
        diagnostics.test_headphones(device, threading.Event())
    player.assert_not_called()


def test_mic_diagnostic_uses_only_a_peak_and_closes(monkeypatch):
    cap = MagicMock()
    cap.list_input_devices.return_value = [{"index": 0, "name": "USB Mic"}]
    cap.return_value.start.side_effect = lambda: cap.return_value.on_pcm(
        bytes.fromhex("00 c0") * 640
    )
    monkeypatch.setattr(diagnostics, "AudioCapture", cap)
    cancel = MagicMock()
    cancel.is_set.return_value = False
    cancel.wait.return_value = True
    assert "-6.0 dBFS" in diagnostics.test_microphone(MIC, cancel)
    cap.return_value.stop.assert_called_once()


def test_ear_output_failure_does_not_fall_back(monkeypatch):
    player = MagicMock()
    player.list_devices.return_value = [{"index": EAR.device, "name": EAR.name}]
    player.return_value.pin_output.side_effect = OSError("unplugged")
    monkeypatch.setattr(diagnostics, "AudioPlayer", player)
    with pytest.raises(OSError, match="unplugged"):
        diagnostics.test_headphones(EAR, threading.Event())
    player.return_value.stop.assert_called_once()
    player.return_value.play.assert_not_called()


@pytest.mark.parametrize("language", ["ja", "ko"])
def test_multilingual_asr_but_no_unsupported_kokoro_output(language):
    from src.engines.pipeline.model_catalog import SENSEVOICE, channel_asr_model
    from src.models.enums import Direction

    cfg = AppConfigModel(economy_asr_mic_model="auto")
    choices = replace(CHOICES, game_language=language)
    with pytest.raises(ValueError, match="只看字幕"):
        choices.build(cfg)
    listening = replace(choices, duplex=False)
    assert listening.engine_config(cfg).economy_asr_game_model == "auto"
    assert channel_asr_model(listening.build(cfg), Direction.INBOUND) == SENSEVOICE
    mic = replace(CHOICES, language=language).build(cfg)
    assert mic.economy_asr_mic_model == "auto"
    assert channel_asr_model(mic, Direction.OUTBOUND) == SENSEVOICE


def test_model_dir_probe_leaves_existing_file_alone(tmp_path):
    from src.core.model_settings import check_model_dir

    existing = tmp_path / ".soundferry-write-test"
    existing.write_bytes(b"user data")
    check_model_dir(str(tmp_path))
    assert list(tmp_path.iterdir()) == [existing] and existing.read_bytes() == b"user data"
    with pytest.raises(ValueError, match="完整路径"):
        check_model_dir("relative")
