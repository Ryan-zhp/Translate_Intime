"""Geometry and text fitting in Qt logical pixels, independent of caption timing."""

from __future__ import annotations

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QFont, QFontMetricsF, QTextLayout, QTextOption


def fit_to_screen(rect: QRect, areas: list[QRect]) -> QRect:
    """Keep the largest overlap, falling back to the primary (first) work area."""

    def overlap(area: QRect) -> int:
        part = rect.intersected(area)
        return part.width() * part.height()

    if not areas:
        return QRect(rect)
    area = max(areas, key=overlap)
    w = min(rect.width(), area.width())
    h = min(rect.height(), area.height())
    x = min(max(rect.x(), area.left()), area.right() - w + 1)
    y = min(max(rect.y(), area.top()), area.bottom() - h + 1)
    return QRect(x, y, w, h)


def caption_page(text: str, font: QFont, width: int, rows: int, prefix: int = 0) -> tuple[str, int]:
    """Return explicit lines and the number of Python characters consumed.

    Let Qt shape clusters and prefer word boundaries. QTextLine offsets count UTF-16
    units, not Python characters. Never split a surrogate pair on a page boundary.
    """
    text = text.replace("\n", "\u2028")
    layout = QTextLayout(text, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    data = text.encode("utf-16-le")
    lines: list[str] = []
    used = 0
    layout.beginLayout()
    for i in range(rows):
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(1, width - (prefix if i == 0 else 0)))
        start = line.textStart() * 2
        part = data[start : start + 2 * line.textLength()].decode("utf-16-le")
        used += len(part)
        lines.append(part)
    layout.endLayout()
    # Prefer a sentence break to carrying a few words onto the next page.
    if used < len(text):
        for end in range(used, used // 2, -1):
            if text[end - 1] in "。！？；!?" or (text[end - 1] == "." and text[end].isspace()):
                while lines and used - len(lines[-1]) >= end:
                    used -= len(lines.pop())
                if lines:
                    lines[-1] = lines[-1][: len(lines[-1]) - (used - end)]
                used = end
                break
    if len(lines) == 2 and len(lines[1].strip()) < len(lines[0]) // 2:
        # Avoid a dangling word after a wide CJK line when a clause fits intact.
        for pos in range(len(lines[0]) - 1, len(lines[0]) // 2, -1):
            if lines[0][pos - 1] in "，、；。！？" and "\u2028" not in lines[0]:
                tail = lines[0][pos:] + lines[1]
                if QFontMetricsF(font).horizontalAdvance(tail.strip()) <= width:
                    lines = [lines[0][:pos], tail]
                break
    return "\n".join(line.strip() for line in lines), used
