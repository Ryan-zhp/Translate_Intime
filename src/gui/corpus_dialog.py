"""Edit hotwords + glossary; optionally import from hotwords/*.txt."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.utils.hotword_files import list_hotword_files, parse_hotword_file


class CorpusDialog(QDialog):
    """Hotwords (recognition boost) + glossary (forced translation pairs)."""

    def __init__(
        self,
        *,
        hotwords: list[str] | None = None,
        glossary: dict[str, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("自定义词条")
        self.setMinimumSize(520, 460)

        root = QVBoxLayout(self)
        import_row = QHBoxLayout()
        self._cmb_file = QComboBox()
        self._cmb_file.addItem("从内置词表复制…", None)
        for path in list_hotword_files():
            name, _, pair = path.stem.rpartition("_")
            languages = {"中": "中文", "英": "英语", "俄": "俄语"}
            label = " → ".join(languages.get(c, c) for c in pair)
            self._cmb_file.addItem(f"{name.replace('_', ' ')} · {label}", str(path))
        btn_import = QPushButton("追加到自定义")
        btn_import.setEnabled(False)
        self._cmb_file.currentIndexChanged.connect(lambda i: btn_import.setEnabled(i > 0))
        btn_import.clicked.connect(self._on_import)
        import_row.addWidget(self._cmb_file, 1)
        import_row.addWidget(btn_import)
        root.addLayout(import_row)

        root.addWidget(QLabel("识别热词 · 每行一个"))
        self._txt_hot = QTextEdit()
        self._txt_hot.setAcceptRichText(False)
        self._txt_hot.setPlaceholderText("每行一个热词，例如：\n回防\nA点\nSmoke")
        self._txt_hot.setPlainText("\n".join(hotwords or []))
        root.addWidget(self._txt_hot, 1)

        root.addWidget(QLabel("指定译法 · 原文=译文"))
        self._txt_gloss = QTextEdit()
        self._txt_gloss.setAcceptRichText(False)
        self._txt_gloss.setPlaceholderText("原文=译文\n回防=rotate\n中路=mid")
        lines = [f"{k}={v}" for k, v in (glossary or {}).items()]
        self._txt_gloss.setPlainText("\n".join(lines))
        root.addWidget(self._txt_gloss, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _on_import(self) -> None:
        path = self._cmb_file.currentData()
        if not path:
            QMessageBox.information(self, "导入", "请先选择词表文件。")
            return
        try:
            hw, gl = parse_hotword_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return

        words, terms = self.result_corpus()
        self._txt_hot.setPlainText("\n".join(dict.fromkeys([*words, *hw])))
        for key, value in gl.items():
            terms.setdefault(key, value)
        self._txt_gloss.setPlainText("\n".join(f"{k}={v}" for k, v in terms.items()))
        self._cmb_file.setCurrentIndex(0)

    @staticmethod
    def _parse_glossary_text(text: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            src, tgt = line.split("=", 1)
            src, tgt = src.strip(), tgt.strip()
            if src:
                out[src] = tgt
        return out

    def result_corpus(self) -> tuple[list[str], dict[str, str]]:
        hotwords = [
            line.strip()
            for line in self._txt_hot.toPlainText().splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        # de-dupe preserve order
        seen: set[str] = set()
        uniq: list[str] = []
        for w in hotwords:
            if w not in seen:
                seen.add(w)
                uniq.append(w)
        glossary = self._parse_glossary_text(self._txt_gloss.toPlainText())
        return uniq, glossary
