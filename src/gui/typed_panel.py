"""Embedded page: type text → translate → play TTS."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Callable

from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, QObject, QTimer, QUrl, pyqtSignal
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.core.chat_text import resolve_languages
from src.core.typed_translate import TypedSession, run_async, translate_and_synthesize
from src.gui.typed_preferences import TypedPreferencesDialog, direction_label
from src.models.config import AppConfigModel, SavedTranslation, TypedPreferences
from src.utils import offline

_LANGS = [
    ("中文 zh", "zh"),
    ("English en", "en"),
    ("日本語 ja", "ja"),
    ("한국어 ko", "ko"),
    ("Русский ru", "ru"),
]


class _WorkerBridge(QObject):
    succeeded = pyqtSignal(str, object)  # translated, bytes|None
    failed = pyqtSignal(str)


class TypedTranslatePanel(QWidget):
    translated = pyqtSignal(str, str)  # original, translated

    def __init__(
        self,
        *,
        source: str = "auto",
        target: str = "auto",
        config_provider: Callable[[], AppConfigModel] = AppConfigModel,
        save_preferences: Callable[[TypedPreferences], bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config_provider = config_provider
        self._save_preferences = save_preferences
        self._submitted_pair: tuple[str, str] | None = None
        self._result: SavedTranslation | None = None
        self._session: TypedSession | None = None
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.setInterval(180_000)
        self._idle.timeout.connect(self._release_session)
        self._submitted_direction = ""
        self._speak = False
        self._audio_bytes: QByteArray | None = None
        self._audio_buffer: QBuffer | None = None
        self._busy = False
        self._bridge = _WorkerBridge(self)
        self._bridge.succeeded.connect(self._on_ok)
        self._bridge.failed.connect(self._on_fail)
        # Opening the audio device can block even if the user never uses typed TTS.
        self._player: QMediaPlayer | None = None
        self._closed = False
        self._worker_stop = threading.Event()
        self._task: asyncio.Task[None] | None = None
        self._submitted_text = ""
        self._worker_thread: threading.Thread | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        lang_row = QHBoxLayout()
        self._cmb_src = QComboBox()
        self._cmb_tgt = QComboBox()
        self._cmb_src.addItem("自动检测", "auto")
        self._cmb_tgt.addItem("自动切换", "auto")
        for label, code in _LANGS:
            self._cmb_src.addItem(label, code)
            self._cmb_tgt.addItem(label, code)
        self.set_languages(source, target)
        lang_row.addWidget(QLabel("原文"))
        lang_row.addWidget(self._cmb_src, 1)
        lang_row.addWidget(QLabel("译文"))
        lang_row.addWidget(self._cmb_tgt, 1)
        self._btn_preferences = QPushButton("译法偏好")
        self._btn_preferences.setVisible(save_preferences is not None)
        self._btn_preferences.clicked.connect(self._edit_preferences)
        lang_row.addWidget(self._btn_preferences)
        root.addLayout(lang_row)

        self._input = QTextEdit()
        # Pasted rich text keeps its source colour (often black on a dark theme).
        self._input.setAcceptRichText(False)
        self._input.setPlaceholderText("输入或粘贴聊天内容…")
        self._input.setMinimumHeight(120)
        root.addWidget(self._input, 2)

        self._output = QTextEdit()
        self._output.setReadOnly(True)
        self._output.setPlaceholderText("译文将显示在这里")
        self._output.setMinimumHeight(80)
        root.addWidget(self._output, 1)

        btn_row = QHBoxLayout()
        self._status = QLabel("")
        self._status.setObjectName("fieldLabel")
        self._status.setWordWrap(True)
        btn_row.addWidget(self._status, 1)
        self._btn_stop = QPushButton("停止朗读")
        self._btn_stop.setEnabled(False)
        self._btn_stop.clicked.connect(self._release_audio)
        btn_row.addWidget(self._btn_stop)
        self._btn_speak = QPushButton("翻译并朗读")
        self._btn_speak.setToolTip("使用在线 Edge TTS 朗读译文")
        self._btn_speak.setEnabled(not offline.enabled())
        self._btn_speak.clicked.connect(lambda: self._on_run(speak=True))
        btn_row.addWidget(self._btn_speak)
        self._btn_run = QPushButton("翻译")
        self._btn_run.setObjectName("primaryButton")
        self._btn_run.clicked.connect(lambda: self._on_run())
        btn_row.addWidget(self._btn_run)
        root.addLayout(btn_row)
        self._input.textChanged.connect(self._preview_direction)
        self._cmb_src.currentIndexChanged.connect(self._preview_direction)
        self._cmb_tgt.currentIndexChanged.connect(self._preview_direction)

    def set_languages(self, source: str, target: str) -> None:
        self._select(self._cmb_src, source)
        self._select(self._cmb_tgt, target)

    @staticmethod
    def _select(combo: QComboBox, code: str) -> None:
        index = combo.findData(code)
        if index >= 0:
            combo.setCurrentIndex(index)

    def _direction(self, text: str, config: AppConfigModel) -> tuple[str, str]:
        return resolve_languages(
            text,
            self._cmb_src.currentData(),
            self._cmb_tgt.currentData(),
            home=config.source_language,
            game=config.target_language,
        )

    def _preview_direction(self) -> None:
        if self._busy or self._closed:
            return
        text = self._input.toPlainText().strip()
        self._status.clear()
        if text:
            with contextlib.suppress(ValueError):
                src, tgt = self._direction(text, self._config_provider())
                self._status.setText(direction_label(src, tgt))

    def _current_result(self) -> SavedTranslation | None:
        result = self._result
        if (
            result is None
            or result.source == result.target
            or self._input.toPlainText().strip() != result.original
        ):
            return None
        with contextlib.suppress(ValueError):
            if self._direction(result.original, self._config_provider()) == (
                result.source,
                result.target,
            ):
                return result
        return None

    def _edit_preferences(self) -> None:
        if self._save_preferences is None or self._busy or self._closed:
            return
        before = self._config_provider().typed_preferences
        current = self._current_result()
        dialog = TypedPreferencesDialog(before, current, self)
        try:
            while dialog.exec() == dialog.DialogCode.Accepted:
                updated = dialog.preferences()
                if updated == before:
                    return
                if not self._save_preferences(updated):
                    continue
                # Corrections are resolved before MT. Keep the loaded model unless the
                # translation style changed, in which case its cache is no longer valid.
                if self._session:
                    if self._session.config.typed_preferences.style != updated.style:
                        self._release_session()
                    else:
                        self._session.config.typed_preferences = updated.model_copy(deep=True)
                if current is not None:
                    self._release_audio()
                    value = updated.lookup(current.source, current.target, current.original)
                    if value is not None:
                        self._output.setPlainText(value)
                        self._result = current.model_copy(update={"translation": value})
                    elif before.style != updated.style or before.lookup(
                        current.source, current.target, current.original
                    ):
                        self._output.clear()
                        self._result = None
                    self._preview_direction()
                return
        finally:
            dialog.deleteLater()

    def _release_session(self) -> None:
        self._idle.stop()
        session, self._session = self._session, None
        worker = self._worker_thread
        if session is None:
            return

        def release() -> None:
            if worker is not None:
                worker.join()
            session.close()

        threading.Thread(target=release, daemon=True, name="typed-release").start()

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        self._btn_run.setEnabled(not busy)
        self._btn_preferences.setEnabled(not busy)
        self._btn_speak.setEnabled(not busy and not offline.enabled())
        if not busy:
            self._idle.start()

    def _on_run(self, *, speak: bool = False) -> None:
        if self._closed or self._busy:
            return
        text = self._input.toPlainText().strip()
        if not text:
            self._status.setText("请先输入文字。")
            self._input.setFocus()
            return
        config = self._config_provider()
        try:
            src, tgt = self._direction(text, config)
        except ValueError as exc:
            self._status.setText(str(exc))
            return
        self._idle.stop()
        if self._session is None or self._session.config != config:
            self._release_session()
            self._session = TypedSession(config)
        session = self._session
        self._release_audio()
        self._speak = speak
        self._output.clear()
        self._result = None
        self._submitted_pair = (src, tgt)
        self._submitted_direction = direction_label(src, tgt)
        self._set_busy(True)
        self._status.setText(self._submitted_direction + " · 翻译中…")

        self._submitted_text = text
        bridge = self._bridge
        stop = self._worker_stop

        async def translate() -> None:
            # Publish before checking stop so shutdown also covers thread startup.
            self._task = asyncio.current_task()
            try:
                if stop.is_set():
                    return
                translated, audio = await translate_and_synthesize(
                    text, source=src, target=tgt, session=session, speak=speak
                )
            finally:
                self._task = None
            if not stop.is_set():
                bridge.succeeded.emit(translated, audio)

        def worker() -> None:
            try:
                run_async(translate())
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if not stop.is_set():
                    with contextlib.suppress(RuntimeError):  # Qt bridge already destroyed
                        bridge.failed.emit(
                            "请求超时" if isinstance(exc, TimeoutError) else str(exc)
                        )

        self._worker_thread = threading.Thread(target=worker, daemon=True, name="typed-translate")
        self._worker_thread.start()

    def _on_ok(self, translated: str, audio: object) -> None:
        if self._closed:
            return
        self._set_busy(False)
        self._release_audio()
        self._output.setPlainText(translated)
        if self._submitted_pair and self._submitted_text and translated.strip():
            src, tgt = self._submitted_pair
            self._result = SavedTranslation(
                source=src, target=tgt, original=self._submitted_text, translation=translated
            )
        note = " · 朗读失败" if self._speak and not audio else ""
        self._status.setText(self._submitted_direction + note)
        self.translated.emit(self._submitted_text, translated or "")
        self._submitted_text = ""
        if isinstance(audio, bytes) and audio:
            if self._player is None:
                player = QMediaPlayer(self)
                output = QAudioOutput(player)
                output.setVolume(1.0)
                player.setAudioOutput(output)
                player.mediaStatusChanged.connect(self._on_media_status)
                self._player = player
            self._audio_bytes = QByteArray(audio)
            self._audio_buffer = QBuffer(self)
            self._audio_buffer.setData(self._audio_bytes)
            self._audio_buffer.open(QIODevice.OpenModeFlag.ReadOnly)
            self._player.setSourceDevice(self._audio_buffer, QUrl("memory://typed-tts.mp3"))
            self._player.play()
            self._btn_stop.setEnabled(True)

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status in {
            QMediaPlayer.MediaStatus.EndOfMedia,
            QMediaPlayer.MediaStatus.InvalidMedia,
        }:
            self._release_audio()

    def _release_audio(self) -> None:
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        if self._audio_buffer is not None:
            self._audio_buffer.close()
            self._audio_buffer.deleteLater()
        self._audio_buffer = None
        self._audio_bytes = None
        self._btn_stop.setEnabled(False)

    def shutdown(self) -> None:
        """Stop playback and prevent a late worker result from touching the window."""
        if self._closed:
            return
        self._closed = True
        self._worker_stop.set()
        self._release_session()
        task = self._task
        if task is not None:
            with contextlib.suppress(RuntimeError):  # Loop finished concurrently.
                task.get_loop().call_soon_threadsafe(task.cancel)
        self._submitted_text = ""
        self._busy = False
        self._release_audio()

    def _on_fail(self, message: str) -> None:
        if self._closed:
            return
        self._set_busy(False)
        self._submitted_text = ""
        self._status.setText(f"失败：{message}")
