"""Click-through subtitles with a separate interactive positioning mode."""

from __future__ import annotations

import html
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from typing import NamedTuple, override

from PyQt6.QtCore import QPoint, QRect, QSize, Qt, QTimer, QVariantAnimation
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QCursor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QResizeEvent,
    QScreen,
)
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsDropShadowEffect,
    QLabel,
    QMenu,
    QWidget,
)

from src.gui.subtitle_layout import caption_page, fit_to_screen
from src.models.enums import Direction

_MAX_HISTORY = 40
_PAD_X = 16
_PAD_Y = 7
_SPACING = 3
OPACITY_PRESETS = (1.0, 0.85, 0.7, 0.5, 0.3, 0.15, 0.0)
# Reading time for a finished caption before the next one may replace it.
_DWELL_MIN_S = 1.2
_DWELL_MAX_S = 4.0
_CJK_CHARS_PER_S = 8.0
_LATIN_CHARS_PER_S = 17.0
# Captions waiting for their turn; older ones go straight to history beyond this.
_MAX_QUEUED = 3
# Engine placeholders that carry no text of their own.
_PLACEHOLDERS = frozenset({"…", "正在翻译…"})
# Locked (click-through) overlays fade out after this long without speech.
_IDLE_HIDE_S = 10.0
_FADE_MS = 400
MERGED_KEY = "merged"
_SPEAKER_TAGS = {Direction.OUTBOUND: "我", Direction.INBOUND: "对方"}
# (on dark text, on light text)
_SPEAKER_COLORS = {
    Direction.OUTBOUND: ("#1F6FB2", "#7CC8FF"),
    Direction.INBOUND: ("#A8610A", "#FFBE5C"),
}

DEFAULT_TEXT_COLOR = "#FFFFFF"
DEFAULT_BG_COLOR = "#141418"
_DEFAULT_FAMILIES = ("SF Pro Display", "PingFang SC", "Helvetica Neue", "Microsoft YaHei UI")


def reading_time_s(text: str) -> float:
    """Seconds a viewer needs to read ``text`` (Chinese reads slower per character)."""
    cjk = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    other = sum(1 for ch in text if ch.isalnum()) - cjk
    seconds = 0.4 + cjk / _CJK_CHARS_PER_S + max(0, other) / _LATIN_CHARS_PER_S
    return max(_DWELL_MIN_S, min(_DWELL_MAX_S, seconds))


class Caption(NamedTuple):
    original: str
    translated: str
    speaker: Direction | None = None


@dataclass
class _Lane:
    """A speaker owns its draft and reading time, even in a shared window."""

    dwell: QTimer
    expiry: QTimer
    current: Caption | None = None
    draft: Caption | None = None
    # Keep the original whole for history; resize only reflows the unread suffix.
    offset: int = 0
    page_end: int = 0
    queue: deque[Caption] = field(default_factory=deque)


def _rich(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


def _parse_rgb(value: str, fallback: str) -> tuple[int, int, int]:
    """'#RRGGBB' → (r, g, b); invalid input uses ``fallback``."""
    for candidate in (value, fallback):
        raw = (candidate or "").strip().lstrip("#")
        if len(raw) == 6:
            try:
                return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
            except ValueError:
                continue
    return 255, 255, 255


class SubtitleOverlay(QWidget):
    """The saved window bounds constrain captions, not the size of their plate."""

    _CORNER_SIZE = 18

    def __init__(
        self,
        direction: Direction | None,
        *,
        font_size: int = 22,
        opacity: float = 0.88,
        history_lines: int = 0,
        show_original: bool = False,
        text_color: str = DEFAULT_TEXT_COLOR,
        background_color: str = DEFAULT_BG_COLOR,
        font_family: str = "",
        auto_hide: bool = True,
        on_geometry_changed: Callable[[str, tuple[int, int, int, int]], None] | None = None,
        on_adjustment_changed: Callable[[], None] | None = None,
        on_font_size_requested: Callable[[int], None] | None = None,
        on_opacity_requested: Callable[[float], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._direction = direction
        self._key = direction.value if direction is not None else MERGED_KEY
        self._auto_hide = auto_hide
        self._text_rgb = _parse_rgb(text_color, DEFAULT_TEXT_COLOR)
        self._bg_rgb = _parse_rgb(background_color, DEFAULT_BG_COLOR)
        self._font_family = (font_family or "").strip()
        self._font_size = max(12, min(72, int(font_size)))
        self._plate = QRect()
        self._tagged = False
        self._opacity = max(0.0, min(1.0, opacity))
        self._menu_style = ""
        self._history_cap = max(0, min(_MAX_HISTORY, history_lines))
        self._show_original = show_original
        self._history: deque[Caption] = deque(
            maxlen=max(1, self._history_cap) if self._history_cap else 1
        )
        self._lanes: dict[Direction | None, _Lane] = {}
        self._sample: Caption | None = None
        self._adjusting = False
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(int(_IDLE_HIDE_S * 1000))
        self._idle_timer.timeout.connect(self._fade_out_if_idle)
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(_FADE_MS)
        self._fade.finished.connect(self._clear_after_fade)
        self._fade.valueChanged.connect(self._on_fade_value)
        self._dragging = False
        self._resizing = False
        self._drag_offset = QPoint()
        self._resize_start = QPoint()
        self._start_geometry = QRect()
        self._on_geometry_changed = on_geometry_changed
        self._on_adjustment_changed = on_adjustment_changed
        self._on_font_size_requested = on_font_size_requested
        self._on_opacity_requested = on_opacity_requested
        self._setup_window()
        self._setup_labels()
        self._apply_style()

    def _history_px(self) -> int:
        return max(10, int(round(self._font_size * 0.65)))

    def _original_px(self) -> int:
        return max(11, int(round(self._font_size * 0.75)))

    def _setup_window(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMouseTracking(True)
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        screen = self.screen()
        area = screen.availableGeometry() if screen else QRect(0, 0, 640, 180)
        w, h = 640, 180
        x = area.x() + (area.width() - w) // 2
        gap = area.height() // 12
        y = area.y() + gap if self._direction == Direction.OUTBOUND else area.bottom() + 1 - gap - h
        self.setGeometry(fit_to_screen(QRect(x, y, w, h), [area]))
        app = QApplication.instance()
        if isinstance(app, QApplication):
            app.screenRemoved.connect(self._fit_window)
            app.screenAdded.connect(self._watch_screen)
            for screen in app.screens():
                self._watch_screen(screen)

    def _watch_screen(self, screen: QScreen) -> None:
        screen.availableGeometryChanged.connect(self._fit_window)

    def _fit_window(self) -> None:
        areas = [s.availableGeometry() for s in QGuiApplication.screens()]
        self.setGeometry(fit_to_screen(self.geometry(), areas))

    def _setup_labels(self) -> None:
        self._history_label = QLabel(self)
        self._original = QLabel(self)
        self._translated = QLabel(self)
        self._live = QLabel(self)
        labels = (self._history_label, self._original, self._translated, self._live)
        for lab in labels:
            lab.setTextFormat(Qt.TextFormat.RichText)
            lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            lab.hide()

        # Per-label shadows keep text legible on a clear plate (Qt can't nest effects)
        self._shadows: list[QGraphicsDropShadowEffect] = []
        for lab in labels:
            shadow = QGraphicsDropShadowEffect(lab)
            shadow.setOffset(0, 1)
            lab.setGraphicsEffect(shadow)
            self._shadows.append(shadow)

    def _content_width(self) -> int:
        return max(1, self.width() - 2 * _PAD_X)

    @property
    def merged(self) -> bool:
        return self._direction is None

    def _prefix_width(self, speaker: Direction | None, font: QFont) -> int:
        if not self._tagged or speaker is None:
            return 0
        bold = QFont(font)
        bold.setBold(True)
        return QFontMetrics(bold).horizontalAdvance(_SPEAKER_TAGS[speaker] + "  ") + 4

    def _tag_html(self, speaker: Direction | None) -> str:
        if not self._tagged or speaker is None:
            return ""
        r, g, b = self._text_rgb
        dark_text = 0.299 * r + 0.587 * g + 0.114 * b < 128
        color = _SPEAKER_COLORS[speaker][0 if dark_text else 1]
        return (
            f'<span style="color:{color}; font-weight:700">{_SPEAKER_TAGS[speaker]}</span>&nbsp; '
        )

    def _lane(self, speaker: Direction | None) -> _Lane:
        if speaker not in self._lanes:
            lane = _Lane(QTimer(self), QTimer(self))
            lane.dwell.setSingleShot(True)
            lane.dwell.timeout.connect(partial(self._advance_queue, speaker))
            lane.expiry.setSingleShot(True)
            lane.expiry.setInterval(int(_IDLE_HIDE_S * 1000))
            lane.expiry.timeout.connect(partial(self._expire_lane, speaker))
            self._lanes[speaker] = lane
        return self._lanes[speaker]

    def _current_lines(self) -> list[Caption]:
        if self._sample is not None:
            return [self._sample]
        return [lane.current for lane in self._ordered_lanes() if lane.current is not None]

    def _ordered_lanes(self) -> list[_Lane]:
        # Stable order regardless of which engine produces its first result first.
        order = (Direction.INBOUND, Direction.OUTBOUND, None)
        return [self._lanes[d] for d in order if d in self._lanes]

    def _live_lines(self) -> list[tuple[Direction | None, str]]:
        lines = []
        for lane in self._ordered_lanes():
            if lane.draft is not None:
                text = lane.draft.translated or (lane.draft.original if self._show_original else "")
                if text:
                    lines.append((lane.draft.speaker, text))
        return lines

    def _apply_style(self) -> None:
        # Text stays opaque; the opacity setting only affects the background plate
        self._history_label.setStyleSheet(
            f"color: {self._text_rgba(150)}; "
            f"font-size: {self._history_px()}px; background: transparent;"
        )
        self._original.setStyleSheet(
            f"color: {self._text_rgba(200)}; "
            f"font-size: {self._original_px()}px; background: transparent;"
        )
        self._translated.setStyleSheet(
            f"color: {self._text_rgba(255)}; "
            f"font-size: {self._font_size}px; font-weight: 600; background: transparent;"
        )
        r, g, b = self._text_rgb
        dark_text = 0.299 * r + 0.587 * g + 0.114 * b < 128
        color = QColor(255, 255, 255, 170) if dark_text else QColor(0, 0, 0, 200)
        for shadow in self._shadows:
            shadow.setColor(color)
            shadow.setBlurRadius(6.0)
        font = QFont()
        font.setFamilies(self._font_families())
        font.setPixelSize(self._font_size)
        font.setWeight(QFont.Weight.DemiBold)
        self._translated.setFont(font)
        font.setWeight(QFont.Weight.Normal)
        for label, size in (
            (self._history_label, self._history_px()),
            (self._original, self._original_px()),
            (self._live, self._original_px()),
        ):
            font.setPixelSize(size)
            label.setFont(font)
        # Leave room for one line per speaker even at the largest font size.
        line = QFontMetrics(self._translated.font()).height() + self._font_size // 3
        self.setMinimumSize(
            max(280, 5 * self._font_size + 2 * _PAD_X),
            max(80, 2 * _PAD_Y + line * (2 if self.merged else 1)),
        )
        self._fit_window()

    def set_history_lines(self, n: int) -> None:
        self._history_cap = max(0, min(_MAX_HISTORY, int(n)))
        kept = list(self._history)
        self._history = deque(
            kept[-self._history_cap :] if self._history_cap else [],
            maxlen=max(1, self._history_cap) if self._history_cap else 1,
        )
        if self._history_cap == 0:
            self._history.clear()
        self._render()

    def set_show_original(self, show: bool) -> None:
        self._show_original = bool(show)
        self._render()

    def set_text(
        self,
        original: str,
        translated: str,
        *,
        is_final: bool = True,
        speaker: Direction | None = None,
        preserve_draft: bool = False,
    ) -> None:
        """A correction replaces a draft; only finals compete for this speaker's time."""
        speaker = speaker if speaker is not None else self._direction
        orig = (original or "").strip()
        trans = (translated or "").strip()
        if orig in _PLACEHOLDERS:
            orig = ""
        if trans in _PLACEHOLDERS:
            trans = ""
        self._sample = None
        lane = self._lane(speaker)
        caption = Caption(orig, trans, speaker)
        if not is_final:
            lane.draft = caption if orig or trans else None
        else:
            if not preserve_draft:
                lane.draft = None
            if trans:
                if not lane.dwell.isActive():
                    self._show_caption(lane, caption)
                else:
                    lane.queue.append(caption)
                    if len(lane.queue) > _MAX_QUEUED:
                        self._archive(lane.queue.popleft())
        if trans or lane.draft:
            lane.expiry.start()
        if trans or (lane.draft and self._show_original):
            self._wake()
        self._render()

    def clear_draft(self, speaker: Direction) -> None:
        lane = self._lanes.get(speaker)
        if lane is not None:
            lane.draft = None
            self._render()

    def clear_speaker(self, speaker: Direction) -> None:
        """Stopping one direction must not cancel another speaker's reading time."""
        lane = self._lanes.get(speaker)
        if lane is not None:
            lane.dwell.stop()
            lane.expiry.stop()
            lane.queue.clear()
            lane.current = lane.draft = None
        self._history = deque(
            (c for c in self._history if c.speaker != speaker), maxlen=self._history.maxlen
        )
        self._render()

    def _expire_lane(self, speaker: Direction | None) -> None:
        lane = self._lanes[speaker]
        # A lost final must not keep a draft on screen indefinitely.
        lane.draft = None
        if lane.dwell.isActive() or lane.queue:
            lane.expiry.start()
        elif (
            speaker is not None
            and self._auto_hide
            and not self._adjusting
            and any(
                other is not lane and (other.current or other.draft)
                for other in self._lanes.values()
            )
        ):
            self.clear_speaker(speaker)
            return
        self._render()

    def adjust(self, sample: Caption | None) -> None:
        """A positioning sample is display-only, never a caption or a queue item."""
        self._sample = sample
        self._set_adjusting(True)

    def end_adjustment(self) -> None:
        if self._adjusting:
            self._sample = None
            self._set_adjusting(False)

    def _set_adjusting(self, active: bool) -> None:
        self._adjusting = active
        self._dragging = self._resizing = False
        self.unsetCursor()
        # Qt derives the native input flag from this attribute during recreation.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, not active)
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, not active)
        self._fit_window()
        self._wake()
        self._render()  # changing window flags hides the native window
        if self._on_adjustment_changed:
            self._on_adjustment_changed()

    def _render(self) -> None:
        self._layout_content()
        visible = self._adjusting or not self._plate.isEmpty()
        if not visible:
            self._idle_timer.stop()
        if visible != self.isVisible():
            self.setVisible(visible)

    def _compact(self, label: QLabel, text: str, speaker: Direction | None = None) -> str:
        font = label.font()
        width = self._content_width() - self._prefix_width(speaker, font) - 4
        line = QFontMetrics(font).elidedText(
            " ".join(text.split()), Qt.TextElideMode.ElideRight, width
        )
        return self._tag_html(speaker) + _rich(line)

    def _fit_finals(self, entries: list[Caption], budget: int) -> list[str]:
        # Measure the actual rich text including tags, fallback fonts and leading.
        # Only commit the page offsets and timers once the layout is settled.
        font = self._translated.font()
        for rows in (2, 1):
            blocks: list[str] = []
            pages: list[tuple[_Lane, str, int]] = []
            for entry in entries:
                lane = self._lanes.get(entry.speaker) if self._sample is None else None
                offset = lane.offset if lane else 0
                page, used = caption_page(
                    entry.translated[offset:],
                    font,
                    self._content_width() - 4,
                    rows,
                    self._prefix_width(entry.speaker, font),
                )
                blocks.append(self._tag_html(entry.speaker) + _rich(page))
                if lane:
                    pages.append((lane, page, offset + used))
            self._translated.setText("<br>".join(blocks))
            if self._translated.sizeHint().height() <= budget:
                break
        for lane, page, end in pages:
            if lane.page_end != end:
                lane.page_end = end
                dwell = max(0.6, reading_time_s(page) / (1 + len(lane.queue)))
                lane.dwell.start(int(dwell * 1000))
        return blocks

    def _fit_live(
        self, live: list[tuple[Direction | None, str]], budget: int, *, secondary: bool
    ) -> bool:
        size = self._original_px() if secondary else self._font_size
        style = (
            f"color: {self._text_rgba(160 if secondary else 225)}; "
            f"font-size: {size}px; background: transparent;"
        )
        if self._live.styleSheet() != style:
            self._live.setStyleSheet(style)
        self._live.setText("<br>".join(self._compact(self._live, text, sp) for sp, text in live))
        # Two tagged lines can exceed the nominal budget by a few pixels.
        # As for finals, trim vertical padding before dropping a speaker.
        limit = budget if secondary else self.height()
        if live and self._live.sizeHint().height() > limit:
            self._live.clear()
            return False
        return True

    def _still_reading(self, entry: Caption) -> bool:
        lane = self._lanes[entry.speaker]
        return bool(lane.dwell.isActive() or lane.queue or lane.page_end < len(entry.translated))

    def _fit_captions(
        self, entries: list[Caption], live: list[tuple[Direction | None, str]], height: int
    ) -> tuple[list[Caption], list[str], int]:
        blocks = self._fit_finals(entries, height)
        budget = height - (self._translated.sizeHint().height() + _SPACING if blocks else 0)
        if self._fit_live(live, budget, secondary=bool(entries)) or self._sample is not None:
            return entries, blocks, budget

        # A source-only update must not crowd out another speaker's translation.
        translated = [
            (sp, text) for sp, text in live if (draft := self._lanes[sp].draft) and draft.translated
        ]
        if not translated or (
            translated != live and self._fit_live(translated, budget, secondary=bool(entries))
        ):
            return entries, blocks, budget

        # Keep the actual lanes and page offsets intact for retractions. Don't
        # repaginate an unread final or restart its reading timer to make room.
        unread = [(e, b) for e, b in zip(entries, blocks, strict=True) if self._still_reading(e)]
        kept = [e for e, _ in unread]
        pages = [b for _, b in unread]
        available = budget
        if len(kept) < len(entries):
            self._translated.setText("<br>".join(pages))
            available = height - (self._translated.sizeHint().height() + _SPACING if pages else 0)
            if self._fit_live(translated, available, secondary=bool(kept)):
                return kept, pages, available
        if len(translated) > 1:
            # With just one free line, prefer the speaker without a final.
            occupied = {e.speaker for e in kept}
            choice = next((item for item in translated if item[0] not in occupied), translated[0])
            if self._fit_live([choice], available, secondary=bool(kept)):
                return kept, pages, available
        self._translated.setText("<br>".join(blocks))
        return entries, blocks, budget

    def _layout_content(self) -> None:
        entries, live = self._current_lines(), self._live_lines()
        speakers = {e.speaker for e in entries} | {d for d, _ in live}
        self._tagged = self.merged and len(speakers - {None}) > 1
        entries, blocks, budget = self._fit_captions(entries, live, self.height() - 2 * _PAD_Y)
        if self._live.text():
            budget -= self._live.sizeHint().height() + _SPACING

        original = ""
        if self._show_original and len(entries) == 1 and entries[0].original:
            original = self._compact(self._original, entries[0].original)
        self._original.setText(original)
        if original and self._original.sizeHint().height() > budget:
            self._original.clear()
        if self._original.text():
            budget -= self._original.sizeHint().height() + _SPACING
        if self._show_original and len(entries) > 1:
            bilingual = []
            for entry, block in zip(entries, blocks, strict=True):
                if entry.original:
                    source = self._compact(self._original, entry.original)
                    block = (
                        f'<span style="font-size:{self._original_px()}px; font-weight:400">{source}</span><br>'
                        + block
                    )
                bilingual.append(block)
            base = self._translated.sizeHint().height()
            self._translated.setText("<br>".join(bilingual))
            extra = self._translated.sizeHint().height() - base
            if extra > budget:
                self._translated.setText("<br>".join(blocks))
            else:
                budget -= extra

        history: list[str] = []
        self._history_label.clear()
        for old in reversed(self._history):
            if budget <= 0 or not (entries or live):
                break
            item = self._compact(self._history_label, old.translated, old.speaker)
            self._history_label.setText("<br>".join([item, *history]))
            if self._history_label.sizeHint().height() > budget:
                self._history_label.setText("<br>".join(history))
                break
            history.insert(0, item)

        labels = (self._history_label, self._original, self._translated, self._live)
        shown = [label for label in labels if label.text()]
        for label in labels:
            label.setVisible(bool(label.text()))
        self._plate = QRect()
        if shown:
            width = min(self.width(), max(label.sizeHint().width() for label in shown) + 2 * _PAD_X)
            # A fallback font can have taller leading than the configured family.
            # Sacrifice padding before clipping a one-line-per-speaker layout.
            content = (
                sum(label.sizeHint().height() for label in shown) + (len(shown) - 1) * _SPACING
            )
            padding = max(0, min(_PAD_Y, (self.height() - content) // 2))
            height = content + 2 * padding
            top = 0 if self._direction == Direction.OUTBOUND else self.height() - height
            self._plate = QRect((self.width() - width) // 2, top, width, height)
            y = top + padding
            for label in shown:
                h = label.sizeHint().height()
                label.setGeometry(0, y, self.width(), h)
                y += h + _SPACING
        self.update()

    def _archive(self, caption: Caption) -> None:
        if self._history_cap > 0 and caption.translated:
            self._history.append(caption)

    def _show_caption(self, lane: _Lane, caption: Caption) -> None:
        if lane.current is not None:
            self._archive(lane.current)
        lane.current = caption
        lane.offset = lane.page_end = 0

    def _advance_queue(self, speaker: Direction | None) -> None:
        lane = self._lanes[speaker]
        if lane.current and 0 < lane.page_end < len(lane.current.translated):
            lane.offset = lane.page_end
        elif lane.queue:
            self._show_caption(lane, lane.queue.popleft())
        else:
            # A new translation may have been waiting for this last page to finish.
            if any(other.draft and other.draft.translated for other in self._lanes.values()):
                self._render()
            return
        self._wake()
        lane.expiry.start()
        self._render()

    def set_auto_hide(self, enabled: bool) -> None:
        if self._auto_hide != enabled:
            self._auto_hide = bool(enabled)
            self._wake()

    def _wake(self) -> None:
        """Show the window fully and restart the idle countdown."""
        if self._fade.state() == QVariantAnimation.State.Running or self.windowOpacity() < 1.0:
            self._fade.stop()
            self.setWindowOpacity(1.0)
        if self._auto_hide and not self._adjusting:
            self._idle_timer.start()
        else:
            self._idle_timer.stop()

    def _fade_out_if_idle(self) -> None:
        if not self._auto_hide or self._adjusting:
            return
        if any(lane.queue or lane.dwell.isActive() for lane in self._lanes.values()):
            self._idle_timer.start()
            return
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    # Bound slots (not lambdas) so Qt drops them when the window is destroyed mid-animation.
    def _clear_after_fade(self) -> None:
        for lane in self._lanes.values():
            lane.expiry.stop()
            lane.current = lane.draft = None
        self._history.clear()
        self._render()

    def _on_fade_value(self, value: object) -> None:
        self.setWindowOpacity(float(value))  # type: ignore[arg-type]

    def set_font_size(self, size: int) -> None:
        self._font_size = max(12, min(72, int(size)))
        self._apply_style()
        self._render()

    def set_opacity(self, opacity: float) -> None:
        self._opacity = max(0.0, min(1.0, float(opacity)))
        self.update()

    def set_menu_style(self, stylesheet: str) -> None:
        """Theme QSS for the right-click menu (the overlay is a separate top-level window)."""
        self._menu_style = stylesheet

    def set_appearance(self, *, text_color: str, background_color: str, font_family: str) -> None:
        self._text_rgb = _parse_rgb(text_color, DEFAULT_TEXT_COLOR)
        self._bg_rgb = _parse_rgb(background_color, DEFAULT_BG_COLOR)
        self._font_family = (font_family or "").strip()
        self._apply_style()
        self._render()
        self.update()

    def _text_rgba(self, alpha: int) -> str:
        r, g, b = self._text_rgb
        return f"rgba({r},{g},{b},{max(0, min(255, int(alpha)))})"

    def _font_families(self) -> list[str]:
        families = list(_DEFAULT_FAMILIES)
        if self._font_family:
            families.insert(0, self._font_family)
        return families

    def set_locked(self, locked: bool) -> None:
        if locked:
            self.end_adjustment()
        else:
            self.adjust(None)

    @property
    def key(self) -> str:
        return self._key

    def is_locked(self) -> bool:
        return not self._adjusting

    def restore_geometry_tuple(self, geom: tuple[int, int, int, int] | list[int]) -> None:
        if len(geom) != 4:
            return
        x, y, w, h = (int(v) for v in geom)
        if w >= 200 and h >= 60 and all(abs(v) < 2**30 for v in (x, y, w, h)):
            rect = QRect(x, y, max(w, self.minimumWidth()), max(h, self.minimumHeight()))
            self.setGeometry(
                fit_to_screen(rect, [s.availableGeometry() for s in QGuiApplication.screens()])
            )

    def get_geometry(self) -> tuple[int, int, int, int]:
        g = self.geometry()
        return g.x(), g.y(), g.width(), g.height()

    def _notify_geometry(self) -> None:
        if self._on_geometry_changed:
            self._on_geometry_changed(self._key, self.get_geometry())

    def _show_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        if self._menu_style:
            menu.setStyleSheet(self._menu_style)
        lock_action = menu.addAction("完成调整")
        menu.addSeparator()
        larger = menu.addAction("字体更大")
        smaller = menu.addAction("字体更小")
        opacity_menu = menu.addMenu("背景不透明度")
        opacity_actions: dict[object, float] = {}
        if opacity_menu is not None:
            for value in OPACITY_PRESETS:
                action = opacity_menu.addAction(f"{round(value * 100)}%")
                if action is not None:
                    action.setCheckable(True)
                    action.setChecked(abs(value - self._opacity) < 0.025)
                    opacity_actions[action] = value
        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen == lock_action:
            self.end_adjustment()
        elif chosen in (larger, smaller):
            step = 2 if chosen == larger else -2
            self._request_font_size(self._font_size + step)
        elif chosen in opacity_actions:
            self._request_opacity(opacity_actions[chosen])

    def _request_font_size(self, size: int) -> None:
        size = max(12, min(72, size))
        if self._on_font_size_requested is not None:
            self._on_font_size_requested(size)
        else:
            self.set_font_size(size)

    def _request_opacity(self, opacity: float) -> None:
        if self._on_opacity_requested is not None:
            self._on_opacity_requested(opacity)
        else:
            self.set_opacity(opacity)

    @override
    def closeEvent(self, event: QCloseEvent | None) -> None:
        # A queued timeout must never show a detached top-level window again.
        self._idle_timer.stop()
        self._fade.stop()
        for lane in self._lanes.values():
            lane.dwell.stop()
            lane.expiry.stop()
            lane.queue.clear()
            lane.current = lane.draft = None
        self._sample = None
        self._history.clear()
        super().closeEvent(event)

    @override
    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self._layout_content()

    @override
    def sizeHint(self) -> QSize:
        return QSize(560, 130)

    @override
    def paintEvent(self, event: QPaintEvent | None) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._adjusting:
            rect = self.rect().adjusted(1, 1, -1, -1)
            painter.setPen(QColor("#83CCFF"))
            painter.setBrush(QColor(16, 28, 44, 100))
            painter.drawRoundedRect(rect, 10, 10)
            for n in (6, 10, 14):
                painter.drawLine(
                    rect.right() - n, rect.bottom() - 4, rect.right() - 4, rect.bottom() - n
                )
        if not self._plate.isEmpty():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(*self._bg_rgb, round(self._opacity * 255)))
            painter.drawRoundedRect(self._plate, 10, 10)

    @override
    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None or not self._adjusting:
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._show_menu(event.globalPosition().toPoint())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.pos()
            rect = self.rect()
            in_corner = (
                pos.x() >= rect.width() - self._CORNER_SIZE
                and pos.y() >= rect.height() - self._CORNER_SIZE
            )
            if in_corner:
                self._resizing = True
                self._resize_start = event.globalPosition().toPoint()
                self._start_geometry = self.geometry()
                self.setCursor(QCursor(Qt.CursorShape.SizeFDiagCursor))
            else:
                self._dragging = True
                self._drag_offset = (
                    event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                )
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))

    @override
    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None or not self._adjusting:
            return
        if self._dragging:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
        elif self._resizing:
            delta = event.globalPosition().toPoint() - self._resize_start
            new_geom = self._start_geometry.adjusted(0, 0, delta.x(), delta.y())
            if (
                new_geom.width() >= self.minimumWidth()
                and new_geom.height() >= self.minimumHeight()
            ):
                self.setGeometry(new_geom)
        else:
            pos = event.pos()
            rect = self.rect()
            in_corner = (
                pos.x() >= rect.width() - self._CORNER_SIZE
                and pos.y() >= rect.height() - self._CORNER_SIZE
            )
            self.setCursor(
                QCursor(Qt.CursorShape.SizeFDiagCursor)
                if in_corner
                else QCursor(Qt.CursorShape.OpenHandCursor)
            )

    @override
    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        del event
        if self._dragging or self._resizing:
            self._fit_window()
            self._notify_geometry()
        self._dragging = False
        self._resizing = False
        self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))

    @override
    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        if event is None or not self._adjusting:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.end_adjustment()
