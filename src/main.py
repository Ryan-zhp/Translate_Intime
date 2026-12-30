"""Application entry point for SoundFerry (声渡)."""

import sys
from pathlib import Path

from PyQt6.QtCore import QEvent, QLibraryInfo, QLocale, QTranslator
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from src.audio.session_ducker import tag_own_audio_streams

# Set the process identity before any audio backend can open a stream.
tag_own_audio_streams()

from src.gui.main_window import MainWindow  # noqa: E402


def _resolve_resource(rel: str) -> str:
    """返回资源的绝对路径：PyInstaller 打包后走 sys._MEIPASS，否则走项目根。"""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return str(base / rel)


def _install_qt_translations(app: QApplication) -> None:
    """Chinese labels for Qt's stock buttons (OK/Cancel, file and colour dialogs)."""
    translator = QTranslator(app)
    path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(
        QLocale(QLocale.Language.Chinese, QLocale.Country.China), "qtbase", "_", path
    ):
        app.installTranslator(translator)


def _probe_hymt(model_id: str) -> int:
    """Exercise the packaged native runtime with an existing model, without downloads."""
    import time

    from src.engines.pipeline.llm_mt import HyMtLocal, hymt_model
    from src.utils import offline

    model = hymt_model(model_id)
    if model.id != model_id:
        return 2
    offline.enable()
    mt = HyMtLocal(
        repo_id=model.repo_id, filename=model.filename, device_preference="cpu", auto_download=False
    )
    mt.start()
    try:
        deadline = time.monotonic() + 120
        while mt.warming_up and time.monotonic() < deadline:
            time.sleep(0.1)
        if not mt.configured:
            return 1
        text = mt.translate(
            "There are two enemies behind the door.", source_lang="en", target_lang="zh"
        )
        if not text:
            return 1
        print(f"{model.id}: {text}")
        return 0
    finally:
        mt.stop()


def main() -> int:
    if sys.argv[1:2] == ["--probe-hymt"]:
        return _probe_hymt(sys.argv[2]) if len(sys.argv) == 3 else 2
    if sys.argv[1:] == ["--probe-portaudio"]:
        import sounddevice  # noqa: F401

        return 0
    from src.utils import offline

    if "--offline" in sys.argv:
        offline.enable()
    app = QApplication(sys.argv)
    app.setApplicationName("声渡 SoundFerry")
    app.setOrganizationName("SoundFerry")
    _install_qt_translations(app)

    # 设置全局图标（任务栏 + 窗口标题栏 + 对话框）
    icon_path = _resolve_resource("assets/app_icon.ico")
    if Path(icon_path).exists():
        icon = QIcon(icon_path)
        app.setWindowIcon(icon)

    from src.utils.config_manager import is_first_launch

    first_launch = is_first_launch()
    window = MainWindow()
    window.show()
    try:
        if first_launch:
            window.open_quick_setup(first_run=True)
        return app.exec()
    except KeyboardInterrupt:
        # Ctrl+C from a development terminal can arrive while Qt is executing
        # any Python callback. Exit cleanly instead of blaming that callback.
        app.quit()
        return 130
    finally:
        # Tear down the window's QObject tree while QApplication still exists.
        # The event loop has stopped, so a bare deleteLater() would never run.
        window.deleteLater()
        app.sendPostedEvents(window, QEvent.Type.DeferredDelete)


if __name__ == "__main__":
    sys.exit(main())
