"""Qt integration tests for subtitle overlay window."""

import pytest
from PyQt6.QtCore import QRect, Qt

from src.gui.subtitle_layout import fit_to_screen
from src.gui.subtitle_overlay import Caption, SubtitleOverlay
from src.models.enums import Direction


@pytest.fixture
def overlay(qtbot):
    w = SubtitleOverlay(Direction.OUTBOUND, history_lines=2, show_original=True)
    qtbot.addWidget(w)
    w.show()
    return w


def test_overlay_set_text(overlay):
    overlay.set_text("你好", "Hello")
    assert overlay._original.text() == "你好"
    assert overlay._translated.text() == "Hello"


def test_partial_goes_to_live_line_without_replacing_caption(overlay):
    overlay.set_text("hello there", "你好", is_final=True)
    overlay.set_text("and then we", "正在翻译…", is_final=False)

    assert overlay._translated.text() == "你好"
    assert overlay._original.text() == "hello there"
    assert overlay._live.text() == "and then we"
    assert not overlay._live.isHidden()

    overlay.set_text("and then we", "然后我们", is_final=False)
    assert overlay._live.text() == "然后我们"


def test_next_caption_waits_for_reading_time(overlay, qtbot):
    overlay.set_text("a", "第一句话比较长需要时间读完", is_final=True)
    overlay.set_text("b", "第二句", is_final=True)

    assert overlay._translated.text() == "第一句话比较长需要时间读完"
    assert overlay._live.isHidden()

    qtbot.waitUntil(lambda: overlay._translated.text() == "第二句", timeout=4000)
    assert list(overlay._history) == [
        Caption("a", "第一句话比较长需要时间读完", Direction.OUTBOUND)
    ]


def test_caption_shows_immediately_after_reading_time(overlay):
    overlay.set_text("a", "第一句", is_final=True)
    overlay._lanes[Direction.OUTBOUND].dwell.stop()
    overlay.set_text("b", "第二句", is_final=True)
    assert overlay._translated.text() == "第二句"


def test_backlog_overflow_skips_to_history(overlay):
    overlay.set_history_lines(20)
    overlay.set_text("", "line-0", is_final=True)
    for i in range(1, 8):
        overlay.set_text("", f"line-{i}", is_final=True)

    assert overlay._translated.text() == "line-0"
    assert [c.translated for c in overlay._lanes[Direction.OUTBOUND].queue] == [
        "line-5",
        "line-6",
        "line-7",
    ]
    assert [c.translated for c in overlay._history] == [f"line-{i}" for i in range(1, 5)]


def test_reading_time_bounds():
    from src.gui.subtitle_overlay import reading_time_s

    assert reading_time_s("好") == pytest.approx(1.2)
    assert reading_time_s("这" * 100) == pytest.approx(4.0)
    assert reading_time_s("这是一句十个字的话。") > reading_time_s("This has ten.")


def test_overlay_lock_toggles_mouse_transparency(overlay):
    assert overlay.is_locked()
    overlay.adjust(None)
    assert not overlay.is_locked()
    assert not overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert not overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput
    overlay.set_text("", "实况")
    assert not overlay.is_locked() and overlay.isVisible()
    overlay.end_adjustment()
    assert overlay.is_locked() and overlay.isVisible()
    assert overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert overlay.windowFlags() & Qt.WindowType.WindowTransparentForInput


def test_overlay_geometry(overlay):
    overlay.setGeometry(50, 60, 400, 100)
    assert overlay.get_geometry() == (50, 60, 400, 100)


def test_taller_window_shows_more_history(overlay, qtbot):
    overlay.set_history_lines(20)
    overlay.set_show_original(False)
    overlay.set_font_size(18)
    # Seed finalized lines into history via successive finals
    overlay.set_text("", "line-0", is_final=True)
    for i in range(1, 12):
        overlay.set_text("", f"line-{i}", is_final=True)
    while overlay._lanes[Direction.OUTBOUND].queue:
        overlay._advance_queue(Direction.OUTBOUND)

    # A Wayland compositor can override the initial size on first exposure.
    # Only measure after that configure event, at the requested client size.
    qtbot.waitUntil(lambda: overlay.windowHandle().isExposed())

    def visible_history(height):
        overlay.setGeometry(50, 60, 480, height)
        assert (overlay.width(), overlay.height()) == (480, height)
        assert overlay._plate.height() <= height
        return overlay._history_label.text().count("line-")

    short_count = visible_history(120)
    tall_count = visible_history(420)
    assert visible_history(120) == short_count
    assert tall_count > short_count
    assert overlay._translated.text() == "line-11"


def test_font_is_independent_of_window_size(overlay, qtbot):
    overlay.set_font_size(22)
    overlay.setGeometry(40, 40, 560, 130)
    qtbot.wait(20)
    assert overlay._font_size == 22

    overlay.setGeometry(40, 40, 1120, 260)
    qtbot.wait(20)
    assert overlay._translated.font().pixelSize() == 22

    overlay.setGeometry(40, 40, 280, 80)
    qtbot.wait(20)
    assert overlay._translated.font().pixelSize() == 22


def test_widening_alone_does_not_zoom_text(overlay, qtbot):
    overlay.set_font_size(22)
    overlay.setGeometry(40, 40, 1400, 130)
    qtbot.wait(20)
    assert overlay._font_size == 22


def test_overlay_has_no_channel_title(overlay):
    from PyQt6.QtWidgets import QLabel

    texts = {label.text() for label in overlay.findChildren(QLabel)}
    assert "麦克风" not in texts
    assert "游戏语音" not in texts


def test_opacity_only_affects_background(overlay):
    overlay.set_opacity(0.0)
    assert overlay._opacity == 0.0
    assert "rgba(255,255,255,255)" in overlay._translated.styleSheet()
    overlay.set_opacity(0.4)
    assert overlay._opacity == 0.4
    assert "rgba(255,255,255,255)" in overlay._translated.styleSheet()


def test_menu_requests_route_through_callbacks(qtbot):
    fonts: list[int] = []
    opacities: list[float] = []
    w = SubtitleOverlay(
        Direction.INBOUND,
        font_size=70,
        on_font_size_requested=fonts.append,
        on_opacity_requested=opacities.append,
    )
    qtbot.addWidget(w)
    w._request_font_size(74)
    w._request_opacity(0.15)
    assert fonts == [72]
    assert opacities == [0.15]


def test_single_channel_overlay_has_no_speaker_tags(overlay):
    overlay.set_text("a<b", "x & y", speaker=Direction.OUTBOUND)
    assert overlay._translated.text() == "x &amp; y"
    assert "我" not in overlay._translated.text()


def test_merged_overlay_tags_each_speaker(qtbot):
    w = SubtitleOverlay(None, history_lines=5)
    qtbot.addWidget(w)
    assert w.key == "merged"
    w.set_text("Enemy mid", "中路有敌人", speaker=Direction.INBOUND)
    assert "对方" not in w._translated.text()
    w.set_text("收到", "Copy that", speaker=Direction.OUTBOUND)
    assert "我" in w._translated.text()
    assert "对方" in w._translated.text()
    assert not w._history_label.text()

    w.set_text("push", "推", is_final=False, speaker=Direction.INBOUND)
    w.set_text("wait", "等等", is_final=False, speaker=Direction.OUTBOUND)
    live = w._live.text()
    assert "推" in live and "等等" in live
    w.clear_speaker(Direction.INBOUND)
    assert "推" not in w._live.text()
    assert "等等" in w._live.text()


def test_locked_overlay_fades_when_idle_and_wakes_on_speech(qtbot):
    w = SubtitleOverlay(None)
    qtbot.addWidget(w)
    w.show()
    w._idle_timer.setInterval(20)
    w._fade.setDuration(10)
    w.set_text("a", "第一句")
    w._lanes[None].dwell.stop()
    w._wake()
    qtbot.waitUntil(lambda: w.windowOpacity() < 0.05, timeout=2000)

    w.set_text("b", "第二句")
    assert w.windowOpacity() == 1.0


def test_unlocked_overlay_never_fades(qtbot):
    w = SubtitleOverlay(None)
    w.adjust(None)
    qtbot.addWidget(w)
    w.set_text("a", "第一句")
    assert not w._idle_timer.isActive()
    w.set_locked(True)
    assert w._idle_timer.isActive()
    w.set_auto_hide(False)
    assert not w._idle_timer.isActive()


def test_translation_only_hides_source_even_mid_draft(overlay):
    overlay.set_text("Push mid", "正在翻译…", is_final=False)
    assert overlay._live.text() == "Push mid" and not overlay._translated.text()
    overlay.set_show_original(False)
    assert not overlay._live.text() and not overlay.isVisible()
    overlay.set_text("Push mid", "进攻中路", is_final=False)
    assert overlay._live.text() == "进攻中路" and overlay.isVisible()
    overlay.set_text("Do not push mid", "…", is_final=False)
    assert not overlay.isVisible()
    overlay.set_text("Do not push mid", "不要进攻中路")
    assert not overlay._original.text() and overlay._translated.text() == "不要进攻中路"


def test_merged_lanes_advance_and_stop_independently(qtbot):
    w = SubtitleOverlay(None, history_lines=2, show_original=False)
    qtbot.addWidget(w)
    mic, game = Direction.OUTBOUND, Direction.INBOUND
    for d, word in [(mic, "Cover"), (mic, "Wait"), (game, "撤退"), (game, "小心")]:
        w.set_text("original", word, speaker=d)
    assert [c.translated for c in w._current_lines()] == ["撤退", "Cover"]
    assert "original" not in w._translated.text()
    w._advance_queue(mic)
    w.set_text("a", "stopped", speaker=mic)
    w.set_text("b", "pending", speaker=mic, is_final=False)
    w.clear_speaker(mic)
    assert not w._lanes[mic].queue and not w._lanes[mic].dwell.isActive()
    assert not w._history and not w._live_lines()
    assert w._lanes[game].dwell.isActive() and "撤退" in w._translated.text()
    w._advance_queue(game)
    assert [c.translated for c in w._current_lines()] == ["小心"]
    assert [c.translated for c in w._history] == ["撤退"]


def test_lost_final_expires_without_erasing_other_direction(qtbot):
    w = SubtitleOverlay(None)
    qtbot.addWidget(w)
    w.set_text("a", "draft", speaker=Direction.OUTBOUND, is_final=False)
    w.set_text("b", "confirmed", speaker=Direction.INBOUND)
    w._lanes[Direction.OUTBOUND].expiry.start(20)
    qtbot.waitUntil(lambda: not w._live_lines())
    assert "confirmed" in w._translated.text()
    assert w.isVisible()


def test_adjustment_sample_never_enters_history_or_dwell(overlay):
    overlay.adjust(Caption("Enemy spotted mid.", "中路发现敌人。", Direction.INBOUND))
    assert overlay.isVisible() and not overlay._lanes
    overlay.set_text("test", "first")
    assert overlay._translated.text() == "first" and not overlay._history
    overlay.set_text("test", "second")
    lane = overlay._lanes[Direction.OUTBOUND]
    overlay.close()
    assert not lane.dwell.isActive() and not lane.expiry.isActive()


def test_plate_follows_content_without_mutating_saved_bounds(qtbot):
    w = SubtitleOverlay(None)
    qtbot.addWidget(w)
    bounds = w.get_geometry()
    w.set_text("Fall back", "撤退！", speaker=Direction.INBOUND)
    small = w._plate
    assert small.width() < w.width() // 2 and small.height() < w.height() // 2
    assert w.grab().toImage().pixelColor(10, 10).alpha() == 0
    assert w._original.isHidden() and w._history_label.isHidden()
    w.set_text("", "Covering the bridge", speaker=Direction.OUTBOUND)
    assert w._plate.width() > small.width() and w._plate.height() > small.height()
    assert w._plate.bottom() == small.bottom() == w.rect().bottom()
    assert abs(w._plate.center().x() - small.center().x()) <= 1
    assert bounds == w.get_geometry()
    w.clear_speaker(Direction.OUTBOUND)
    assert w._plate == small and w._translated.text() == "撤退！"
    w.clear_speaker(Direction.INBOUND)
    assert not w.isVisible() and w._plate.isEmpty()


@pytest.mark.parametrize("text", ["进攻中路！" * 20, "abcdefghij" * 16, "A😀中\nB✨字" * 13])
def test_long_final_pages_before_next_and_archives_once(overlay, text):
    overlay.resize(280, 90)
    overlay.set_text("", text)
    overlay.set_text("", "next")
    lane = overlay._lanes[Direction.OUTBOUND]
    pages = []
    while overlay._translated.text() != "next":
        assert lane.dwell.isActive() and len(pages) < len(text)
        page = overlay._translated.text()
        assert page.count("<br>") <= 1
        assert overlay._translated.sizeHint().width() <= overlay.width()
        assert overlay.rect().contains(overlay._plate)
        pages.append(page.replace("<br>", ""))
        overlay._advance_queue(Direction.OUTBOUND)
    assert len(pages) > 1 and "".join(pages) == text.replace("\n", "")
    assert [e.translated for e in overlay._history] == [text]


@pytest.mark.parametrize(("size", "width"), [(72, 280), (22, 560), (28, 560)])
def test_two_large_finals_fit_a_short_region_before_secondary_text(qtbot, size, width):
    w = SubtitleOverlay(None, show_original=True, history_lines=10, font_size=size)
    qtbot.addWidget(w)
    w.resize(width, 80)
    for d in Direction:
        w.set_text("source" * 20, "他们正在从左侧绕过来，先别过桥。" * 5, speaker=d)
        w.set_text("", "draft" * 20, speaker=d, is_final=False)
    assert "我" in w._translated.text() and "对方" in w._translated.text()
    assert w._live.isHidden() and w._original.isHidden()
    assert w.rect().contains(w._plate)
    assert w._translated.sizeHint().width() <= w.width()
    assert all(lane.dwell.isActive() for lane in w._lanes.values())


def test_screen_fit_preserves_negative_positions_and_recovers_disconnected_window():
    primary = QRect(0, 0, 800, 560)
    left = QRect(-1280, -100, 1280, 720)
    saved = QRect(-640, -50, 420, 120)
    assert fit_to_screen(saved, [primary, left]) == saved
    assert fit_to_screen(saved, [primary]) == QRect(0, 0, 420, 120)
    assert fit_to_screen(QRect(-300, 10, 400, 120), [primary, left]).right() == -1
    assert fit_to_screen(QRect(9999, 800, 1500, 1100), [primary]) == primary


def test_restored_window_visible_on_current_screen(overlay):
    overlay.restore_geometry_tuple((4000, 6000, 3000, 2000))
    assert overlay.screen().availableGeometry().contains(overlay.geometry())


def test_pages_reflow_without_repeating_read_text_or_restarting_on_drafts(qtbot):
    w = SubtitleOverlay(None, font_size=18)
    qtbot.addWidget(w)
    w.resize(370, 125)
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    text = "前面的桥上有人，先别过桥。" * 10
    w.set_text("", text, speaker=game)
    lane = w._lanes[game]
    w._advance_queue(game)
    offset = lane.offset
    assert offset > 0
    w.set_text("", text, speaker=mic)
    assert w.rect().contains(w._plate)
    w.resize(310, 100)
    assert lane.offset == offset and lane.page_end > offset
    lane.dwell.start(123)
    w.set_text("", "草稿", speaker=mic, is_final=False)
    assert lane.dwell.interval() == 123
    w.clear_speaker(mic)
    assert lane.offset == offset and w.rect().contains(w._plate)


def test_double_click_finishes_only_adjustment(overlay, qtbot):
    overlay.adjust(Caption("", "示例"))
    qtbot.mouseDClick(overlay, Qt.MouseButton.LeftButton)
    assert overlay.is_locked() and not overlay.isVisible()
    assert not overlay._idle_timer.isActive()


def test_small_overlay_reveals_translation_after_reading_time_and_restores_on_cancel(qtbot):
    game = Direction.INBOUND
    w = SubtitleOverlay(game, font_size=36, history_lines=2)
    qtbot.addWidget(w)
    w.resize(380, 80)
    w.set_text("previous", "上一句")
    lane = w._lanes[game]
    lane.dwell.start(100)
    w.set_text("turn left", "向左转", is_final=False)
    assert w._translated.text() == "上一句" and not w._live.text()
    qtbot.waitUntil(lambda: "向左转" in w._live.text(), timeout=1000)
    assert not w._translated.text() and not lane.dwell.isActive()
    assert not w._history and w.rect().contains(w._plate)
    w.clear_draft(game)
    assert w._translated.text() == "上一句" and not lane.dwell.isActive()
    w.set_text("turn right", "向右转", is_final=False)
    assert "向右转" in w._live.text()
    w.set_text("turn right", "向右转。")
    assert w._translated.text() == "向右转。" and not w._live.text()
    assert list(w._history) == [Caption("previous", "上一句", game)]


def test_tight_merged_overlay_keeps_translation_when_other_draft_is_source_only(qtbot):
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    w = SubtitleOverlay(None, font_size=28, show_original=True)
    qtbot.addWidget(w)
    w.resize(440, w.minimumHeight())
    w.set_text("last", "定稿", speaker=game)
    w.set_text("next", "新译文", speaker=mic, is_final=False)
    assert "新译文" in w._live.text()
    w.set_text("unfinished", "正在翻译…", speaker=game, is_final=False)
    assert "新译文" in w._live.text() and "unfinished" not in w._live.text()
    assert "定稿" in w._translated.text() and w._lanes[game].dwell.isActive()
    assert w.rect().contains(w._plate)


def test_read_final_yields_only_after_last_page_and_does_not_reset_other_lane(qtbot):
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    w = SubtitleOverlay(None, font_size=28, history_lines=2)
    qtbot.addWidget(w)
    w.resize(440, w.minimumHeight())
    w.set_text("", "旧句", speaker=game)
    w.set_text("", "keep reading " * 12, speaker=mic)
    w._lanes[game].dwell.stop()
    lane = w._lanes[mic]
    lane.dwell.start(1234)
    end = lane.page_end
    w.set_text("next", "新译文", speaker=game, is_final=False)
    assert "新译文" in w._live.text() and "旧句" not in w._translated.text()
    assert "keep" in w._translated.text() and "对方" in w._live.text()
    assert lane.page_end == end and lane.dwell.interval() == 1234
    assert not w._history and w.rect().contains(w._plate)
    w._expire_lane(game)
    assert "新译文" not in w._live.text()


def test_one_available_line_prefers_speaker_without_unread_final(qtbot):
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    w = SubtitleOverlay(None, font_size=28)
    qtbot.addWidget(w)
    w.resize(440, w.minimumHeight())
    w.set_text("", "定稿", speaker=game)
    w.set_text("", "后一句", speaker=game, is_final=False)
    w.set_text("", "先显示", speaker=mic, is_final=False)
    assert "先显示" in w._live.text() and "后一句" not in w._live.text()
    assert "定稿" in w._translated.text()
    w.clear_draft(mic)
    assert "后一句" in w._live.text()
    assert w._lanes[game].dwell.isActive()


def test_translation_never_skips_queued_final_in_a_short_overlay(qtbot):
    game = Direction.INBOUND
    w = SubtitleOverlay(game, font_size=36, history_lines=2)
    qtbot.addWidget(w)
    w.resize(380, 80)
    w.set_text("", "第一句")
    w.set_text("", "第二句")
    lane = w._lanes[game]
    lane.dwell.stop()
    w.set_text("", "第三句草稿", is_final=False)
    assert w._translated.text() == "第一句" and not w._live.text()
    w._advance_queue(game)
    assert w._translated.text() == "第二句" and not w._live.text()
    lane.dwell.stop()
    w._advance_queue(game)
    assert "第三句草稿" in w._live.text()
    w.clear_draft(game)
    assert w._translated.text() == "第二句"
    assert [c.translated for c in w._history] == ["第一句"]


def test_compact_bilingual_retraction_never_pairs_new_source_with_old_translation(qtbot):
    game = Direction.INBOUND
    w = SubtitleOverlay(game, font_size=36, show_original=True)
    qtbot.addWidget(w)
    w.resize(380, 80)
    w.set_text("stay here", "留在这里")
    w._lanes[game].dwell.stop()
    w.set_text("go", "出发", is_final=False)
    assert w._live.text() == "出发" and not w._original.text()
    w.set_text("do not go", "正在翻译…", is_final=False)
    assert "出发" not in w._live.text() and w._translated.text() == "留在这里"
    w.set_text("do not go", "不要出发", is_final=False)
    assert w._live.text() == "不要出发" and not w._translated.text()
    w.resize(640, 220)
    assert w._translated.text() == "留在这里" and w._original.text() == "stay here"
    assert w._live.text() == "不要出发" and not w._lanes[game].dwell.isActive()


def test_two_translated_drafts_share_short_overlay_after_both_finals_are_read(qtbot):
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    w = SubtitleOverlay(None, font_size=28)
    qtbot.addWidget(w)
    w.resize(450, w.minimumHeight())
    for speaker in (game, mic):
        w.set_text("", "已读定稿", speaker=speaker)
    for lane in w._lanes.values():
        lane.dwell.stop()
    w.set_text("", "注意桥上的敌人。", speaker=game, is_final=False)
    w.set_text("", "我马上就到。", speaker=mic, is_final=False)
    assert "注意桥上的敌人" in w._live.text() and "我马上就到" in w._live.text()
    assert w.rect().contains(w._plate)
