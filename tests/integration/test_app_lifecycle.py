"""Exercise QApplication teardown, which a shared pytest-qt instance cannot test."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("mode", ["online", "saved", "cli"])
def test_window_exits_cleanly_in_own_process(mode, tmp_path):
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "QT_QPA_PLATFORM": "offscreen",
        "SOUNDFERRY_RESOURCE_DIR": str(tmp_path / "models"),
    }
    for key in (
        "DASHSCOPE_API_KEY",
        "VOLC_API_KEY",
        "VOLC_APP_KEY",
        "VOLC_APP_ID",
        "VOLC_APPID",
        "VOLC_ACCESS_TOKEN",
        "VOLC_TOKEN",
    ):
        env.pop(key, None)
    result = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _SMOKE, mode, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        timeout=60,
        capture_output=True,
        text=True,
        errors="replace",
    )
    assert result.returncode == 0, result.stderr[-3500:]
    assert "clean shutdown" in result.stdout


_SMOKE = """
import sys
import time
from pathlib import Path
from unittest.mock import patch
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from src import main
from src.audio import stream
from src.gui import main_window as mw
from src.models.config import AppConfigModel
from src.models.enums import Direction
from src.core.pipeline import TranslationPipeline
from src.core.latency import AudioTrace
from src.utils import offline, config_manager
from src.utils.hold_key import HoldKeyListener

mode, directory = sys.argv[1:]
sys.argv = ['SoundFerry'] + (['--offline'] if mode == 'cli' else [])
config = AppConfigModel(translation_mode='economy', economy_asr_backend='local', offline_on_start=mode=='saved', log_dir=directory)
expected = mode!='online'
checks = []
if mode == 'saved':
    (Path(directory)/'config.json').write_text('{}')

def build():
    window = mw.MainWindow()
    assert offline.enabled() == expected
    assert window._chk_offline.isChecked() == (mode=='saved')
    assert window._typed_panel.isEnabled()
    assert window._typed_panel._btn_speak.isEnabled() != expected
    assert ('离线模式' in window.windowTitle()) == expected
    window._pipeline=TranslationPipeline(config)
    now=time.monotonic()
    window._pipeline.write_metrics.record(AudioTrace(Direction.OUTBOUND,0,1,now-.7,now-.3,now-.1),25)
    window._on_resource_tick()
    assert 'P50/P95' in window._write_stats.text()
    assert not window._write_stats.isHidden()
    def check_setup():
        dialog = window._setup_dialog
        checks.append((dialog is not None and dialog.isVisible()) == (mode != 'saved'))
        QApplication.instance().quit()
    QTimer.singleShot(100, check_setup)
    return window

with (
    patch.object(main, 'MainWindow', build),
    patch.object(mw, 'load_config', return_value=config),
    patch.object(mw, 'save_config'),
    patch.object(config_manager, '_config_path', return_value=Path(directory)/'config.json'),
    patch.object(mw.GlobalHotkeys, 'start'),
    patch.object(HoldKeyListener, '_start_global'),
    patch.object(mw.AudioCapture, 'list_input_devices', return_value=[]),
    patch.object(mw.AudioPlayer, 'list_devices', return_value=[]),
    patch.object(stream, 'list_audio_devices', return_value={'input':[], 'output':[]}),
    patch.object(mw.MainWindow, '_start_resource_monitor'),
    patch.object(mw.MainWindow, '_ask_unsaved', return_value='discard'),
):
    assert main.main()==0 and checks == [True]
    print('clean shutdown')
"""
