"""A one-click model picker backed by the existing editable settings draft."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from typing import override

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from src.core.local_profiles import (
    FileStatus,
    LocalProfile,
    ProfileContext,
    inspect_profiles,
    local_profiles,
)


class ProfilePicker(QWidget):
    selected = pyqtSignal(object)

    def __init__(self, executor: ThreadPoolExecutor) -> None:
        super().__init__()
        self._executor = executor
        self._pending: Future[tuple[FileStatus, ...]] | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(80)
        self._timer.timeout.connect(self._poll)
        self._context: ProfileContext | None = None
        self._profiles: tuple[LocalProfile, ...] = ()
        self._paused = False
        self._controls: list[tuple[QPushButton, QLabel, QLabel]] = []
        self._rows: list[QWidget] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        top = QHBoxLayout()
        title = QLabel("本地识别与翻译")
        title.setObjectName("sectionTitle")
        top.addWidget(title)
        top.addStretch()
        self.current = QLabel()
        self.current.setObjectName("fieldLabel")
        top.addWidget(self.current)
        layout.addLayout(top)
        self._layout = layout

    def _add_row(self) -> None:
        i = len(self._rows)
        row = QWidget(self)
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(12)
        button = QPushButton()
        button.setObjectName("modelPreset")
        button.setMinimumWidth(106)
        button.setCheckable(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda _, idx=i: self._choose(idx))
        summary = QLabel()
        summary.setWordWrap(True)
        status = QLabel()
        status.setObjectName("fieldLabel")
        line.addWidget(button)
        line.addWidget(summary, 1)
        line.addWidget(status)
        self._layout.addWidget(row)
        self._controls.append((button, summary, status))
        self._rows.append(row)

    def sync(self, ctx: ProfileContext, draft: dict[str, str], paused: bool) -> None:
        changed = ctx != self._context or paused != self._paused
        if changed:
            self._context = ctx
            self._paused = paused
            self._profiles = local_profiles(ctx)
            while len(self._rows) < len(self._profiles):
                self._add_row()
            for index, row in enumerate(self._rows):
                row.setVisible(index < len(self._profiles))
                if index >= len(self._profiles):
                    button = self._controls[index][0]
                    button.setEnabled(False)
                    button.setChecked(False)
        active = (
            "自定义"
            if draft["translation_mode"] == "economy" and draft["economy_asr_backend"] == "local"
            else "选择后切换至经济模式 · 本地识别"
        )
        matched = False
        if not self._profiles:
            active = "未启用翻译通道"
        for index, profile in enumerate(self._profiles):
            button, summary, _status = self._controls[index]
            checked = (
                not matched
                and (profile.game is not None or profile.mic is not None)
                and all(draft[k] == v for k, v in profile.fields.items())
            )
            button.setChecked(checked)
            if checked:
                matched = True
            if changed:
                button.setText(profile.title)
                summary.setText(profile.summary)
                button.setToolTip(profile.details())
                summary.setToolTip(button.toolTip())
                button.setAccessibleName(f"{profile.title}，{profile.summary}")
        self.current.setText("" if matched else active)
        if changed:
            self.refresh()

    @override
    def showEvent(self, event: QShowEvent | None) -> None:
        super().showEvent(event)
        self.refresh()

    def cancel(self) -> None:
        self._timer.stop()
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def refresh(self) -> None:
        self.cancel()
        if self._context is None:
            return
        for index, profile in enumerate(self._profiles):
            button, _, label = self._controls[index]
            label.setText(profile.problem or ("待保存目录" if self._paused else "检查中…"))
            button.setEnabled(False)
        if self._paused or not self.isVisible() or not self._profiles:
            return
        self._pending = self._executor.submit(
            inspect_profiles, self._profiles, self._context.offline
        )
        self._timer.start()

    def _poll(self) -> None:
        if self._pending is None or not self._pending.done():
            return
        self._timer.stop()
        try:
            statuses = self._pending.result()
        except Exception:
            statuses = tuple(FileStatus("检查失败", True) for _ in self._profiles)
        self._pending = None
        for index, status in enumerate(statuses):
            button, _, label = self._controls[index]
            label.setText(status.label)
            button.setEnabled(not status.blocked)
            button.setAccessibleDescription(status.label)

    def _choose(self, index: int) -> None:
        if index >= len(self._profiles):
            return
        button = self._controls[index][0]
        if button.isVisible() and button.isEnabled() and self._pending is None:
            self.selected.emit(self._profiles[index])
