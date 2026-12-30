"""Local translation preferences, edited as a draft until explicitly saved."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from src.models.config import SavedTranslation, TypedPreferences

LANGUAGE_LABELS = {"zh": "中文", "en": "英语", "ja": "日语", "ko": "韩语", "ru": "俄语"}


def direction_label(source: str, target: str) -> str:
    return f"{LANGUAGE_LABELS.get(source, source)} → {LANGUAGE_LABELS.get(target, target)}"


class TypedPreferencesDialog(QDialog):
    def __init__(
        self, preferences: TypedPreferences, current: SavedTranslation | None, parent: QWidget
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("译法偏好")
        self.resize(640, 390)
        self._current = current
        self._entries = list(preferences.saved)
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(QLabel("翻译风格"))
        self.style_box = QComboBox()
        self.style_box.addItem("自然口语", "natural")
        self.style_box.addItem("标准翻译", "standard")
        self.style_box.setCurrentIndex(self.style_box.findData(preferences.style))
        top.addWidget(self.style_box)
        top.addStretch()
        self.remember = QPushButton("修改本句译法")
        self.remember.setAutoDefault(False)
        self.remember.setEnabled(current is not None)
        self.remember.clicked.connect(self._edit_current)
        top.addWidget(self.remember)
        self.remove = QPushButton("删除")
        self.remove.setAutoDefault(False)
        self.remove.setEnabled(False)
        self.remove.clicked.connect(self._delete)
        top.addWidget(self.remove)
        layout.addLayout(top)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["方向", "原文", "我的译法"])
        vertical, header = self.table.verticalHeader(), self.table.horizontalHeader()
        assert vertical is not None and header is not None
        vertical.hide()
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.currentCellChanged.connect(lambda row, *_: self.remove.setEnabled(row >= 0))
        layout.addWidget(self.table)
        for entry in self._entries:
            self._append(entry)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        save = buttons.button(QDialogButtonBox.StandardButton.Save)
        cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        assert save is not None and cancel is not None
        save.setText("保存")
        save.setDefault(True)
        cancel.setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _append(self, entry: SavedTranslation) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for col, text in enumerate(
            (direction_label(entry.source, entry.target), entry.original, entry.translation)
        ):
            cell = QTableWidgetItem(text)
            if col != 2:
                cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(row, col, cell)

    def _translation_cell(self, row: int) -> QTableWidgetItem:
        cell = self.table.item(row, 2)
        assert cell is not None
        return cell

    def _edit_current(self) -> None:
        if self._current is None:
            return
        row = next((i for i, item in enumerate(self._entries) if item.key == self._current.key), -1)
        if row == -1:
            row = len(self._entries)
            self._entries.append(self._current)
            self._append(self._current)
        self.table.setCurrentCell(row, 2)
        self.table.editItem(self._translation_cell(row))

    def _delete(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self._entries.pop(row)
            self.table.removeRow(row)

    def accept(self) -> None:
        for row in range(self.table.rowCount()):
            if not self._translation_cell(row).text().strip():
                self.table.setCurrentCell(row, 2)
                cell = self._translation_cell(row)
                self.table.editItem(cell)
                center = self.table.visualItemRect(cell).center()
                viewport = self.table.viewport()
                assert viewport is not None
                QToolTip.showText(viewport.mapToGlobal(center), "请填写译文或删除该行")
                return
        super().accept()

    def preferences(self) -> TypedPreferences:
        return TypedPreferences(
            style=self.style_box.currentData(),
            saved=[
                SavedTranslation(
                    source=item.source,
                    target=item.target,
                    original=item.original,
                    translation=self._translation_cell(row).text(),
                )
                for row, item in enumerate(self._entries)
            ],
        )
