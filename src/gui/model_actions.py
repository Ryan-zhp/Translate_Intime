"""One explicit preparation job at a time, independent of the live audio workers."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from src.core.model_management import download_models
from src.engines.pipeline.model_sources import ModelSource
from src.utils import offline
from src.utils.http_download import DownloadCancelledError


class ModelActions(QWidget):
    changed = pyqtSignal()
    prepare = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-download")
        self._pending: Future[None] | None = None
        self._cancel = threading.Event()
        self._stale = False
        self.selectable = False
        self.retry: tuple[ModelSource, ...] = ()
        self._sources: tuple[ModelSource, ...] = ()
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        line = QHBoxLayout()
        layout.addLayout(line)
        self.download = QPushButton("下载所选")
        self.download.setToolTip("下载当前选择的识别和翻译文件，不改变保存的设置")
        self.download.clicked.connect(self._click)
        self.warm = QPushButton("预加载")
        self.warm.setToolTip("加载已保存的识别和翻译模型，不启动录音")
        self.release = QPushButton("释放内存")
        self.release.hide()
        for button in (self.download, self.warm, self.release):
            button.setObjectName("ghostButton")
            line.addWidget(button)
        self.status = QLabel()
        self.stats = QLabel()
        for label in (self.status, self.stats):
            label.setObjectName("fieldLabel")
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        line.addWidget(self.status, 1)
        layout.addWidget(self.stats)
        self.stats.hide()
        self.stats.setToolTip(
            "当前引擎最近 30 次成功调用的均值。RTF 是分段识别耗时与输入音频时长之比。翻译含缓存和术语命中，不含分句等待和播放。"
        )
        self.download.setEnabled(not offline.enabled())

    @property
    def busy(self) -> bool:
        return self._pending is not None

    def _click(self) -> None:
        if self.busy:
            self._cancel.set()
            self.download.setEnabled(False)
            self.status.setText("正在取消…")
        else:
            self.prepare.emit()

    def reset_selection(self) -> None:
        self.retry = ()
        if self.busy:
            self._stale = True
        else:
            self.status.setToolTip("")
            self.download.setText("下载所选")
            self.status.clear()

    def start(self, sources: tuple[ModelSource, ...]) -> None:
        if self.busy or not sources or offline.enabled():
            return
        self._stale = False
        self.status.setToolTip("")
        self._sources = sources
        self._cancel = threading.Event()
        self._pending = self._executor.submit(download_models, sources, self._cancel)
        self.download.setText("取消下载")
        self.download.setEnabled(True)
        self.status.setText("正在准备模型…")
        self._timer.start()

    def _poll(self) -> None:
        if self._pending is None or not self._pending.done():
            return
        self._timer.stop()
        self.retry = ()
        try:
            self._pending.result()
            self.status.setText("模型文件已就绪")
        except DownloadCancelledError:
            self.status.setText("已取消")
            self.retry = self._sources
        except Exception as exc:
            self.status.setText("下载失败")
            self.status.setToolTip(str(exc))
            self.retry = self._sources
        self._pending = None
        if self._stale:
            self.reset_selection()
        self.download.setText("重试下载" if self.retry else "下载所选")
        self.download.setEnabled(not offline.enabled())
        self.changed.emit()

    def shutdown(self) -> None:
        self._timer.stop()
        self._cancel.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
