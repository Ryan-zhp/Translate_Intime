"""Compact local model details and an explicit, non-blocking file check."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from PyQt6.QtCore import QTimer, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QMenu, QPushButton, QWidget

from src.engines.pipeline.model_sources import ModelSource, check_model_files, source_tooltip


class ModelSourceRow(QWidget):
    requested = pyqtSignal(object, bool)

    def __init__(self, executor: ThreadPoolExecutor, open_folder: Callable[[Path], None]) -> None:
        super().__init__()
        self._executor = executor
        self._open_folder = open_folder
        self.source: ModelSource | None = None
        self._active = True
        self._pending: Future[str] | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._poll)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.details = QLabel()
        self.details.setObjectName("sourceLabel")
        self.details.setWordWrap(True)
        row.addWidget(self.details, 1)
        self.check = QPushButton("校验文件")
        self.check.setObjectName("ghostButton")
        self.check.setToolTip("仅校验本地模型文件，不下载、不运行推理")
        self.check.clicked.connect(self._start)
        row.addWidget(self.check)
        self.folder = QPushButton("打开目录")
        self.folder.setObjectName("ghostButton")
        self.folder.clicked.connect(self._open)
        row.addWidget(self.folder)
        self.manage = QPushButton("管理")
        self.manage.setObjectName("ghostButton")
        menu = QMenu(self.manage)
        self.fetch = menu.addAction("下载或修复")
        self.remove = menu.addAction("删除模型文件…")
        if self.fetch and self.remove:
            self.fetch.triggered.connect(lambda: self.requested.emit(self.source, False))
            self.remove.triggered.connect(lambda: self.requested.emit(self.source, True))
        self.manage.setMenu(menu)
        row.addWidget(self.manage)

    def set_active(self, active: bool) -> None:
        self._active = active
        self.setVisible(active and self.source is not None)

    def update_source(self, source: ModelSource | None, *, storage_pending: bool) -> None:
        if storage_pending:
            source = None
        if source != self.source:
            self.invalidate()
        self.source = source
        self.setVisible(self._active and source is not None)
        if source is None:
            return
        self.manage.setVisible(source.manifest is not None)
        self.check.setVisible(source.manifest is not None)
        self.details.setToolTip(source_tooltip(source))
        size = "" if source.manifest else f" · 约 {source.size_mb} MB"
        self.details.setText(f"{' → '.join(source.hosts)}{size}")
        self.folder.setToolTip(str(source.path))
        self.check.setAccessibleName(f"校验 {source.title} 文件")

    def invalidate(self) -> None:
        self._timer.stop()
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self.check.setText("校验文件")
        self.check.setEnabled(True)

    def _open(self) -> None:
        if self.source is not None:
            self._open_folder(self.source.path)

    def _start(self) -> None:
        if self.source is None or self._pending is not None:
            return
        self.check.setEnabled(False)
        self.check.setText("校验中…")
        self._pending = self._executor.submit(check_model_files, self.source)
        self._timer.start()

    def _poll(self) -> None:
        if self._pending is None or not self._pending.done():
            return
        self._timer.stop()
        try:
            self.check.setText(self._pending.result())
        except Exception:
            self.check.setText("校验失败")
        self._pending = None
        self.check.setEnabled(True)
