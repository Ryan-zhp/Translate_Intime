"""Quick setup and opt-in audio diagnostics, independent of the live editors."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future
from dataclasses import dataclass
from typing import override

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.audio import diagnostics
from src.audio.device_guard import saved_device_index
from src.core.model_settings import check_setup_files
from src.core.quick_setup import Endpoint, SetupChoices
from src.engines.pipeline.model_sources import nllb_source
from src.gui.device_labels import distinguish_labels
from src.models.config import AppConfigModel
from src.utils import offline
from src.utils.hotkeys import combo_to_display


@dataclass(frozen=True)
class DeviceOptions:
    microphones: list[Endpoint]
    outputs: list[Endpoint]
    captures: list[Endpoint]
    cable_inputs: list[str]


def _label(text: str, style: str = "fieldLabel") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setObjectName(style)
    label.setWordWrap(True)
    return label


def _combo(items: list[tuple[str, str]], value: str) -> QComboBox:
    combo = QComboBox()
    for label, key in items:
        combo.addItem(label, key)
    combo.setCurrentIndex(max(0, combo.findData(value)))
    return combo


def _devices(items: list[Endpoint], current: int | str | None, name: str, empty: str) -> QComboBox:
    combo = QComboBox()
    combo.addItem(empty, None)
    choices = [(device.device, device.name) for device in items]
    for device, label in zip(items, distinguish_labels(choices), strict=True):
        combo.addItem(label, device)
    selected = saved_device_index(choices, current, name)
    if selected is not None:
        combo.setCurrentIndex(selected + 1)
    if current is not None and not combo.currentIndex():
        combo.setItemText(0, "原设备不可用，请重选" if empty != "关闭" else "关闭")
    return combo


class QuickSetupDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        *,
        config: AppConfigModel,
        devices: DeviceOptions,
        languages: list[tuple[str, str]],
        executor: Executor,
        commit: Callable[[SetupChoices], None] | None,
        first_run: bool = False,
    ) -> None:
        super().__init__(parent)
        self._base = config
        self._devices = devices
        self._commit = commit
        self._executor = executor
        self._future: Future[str] | None = None
        self._cancel = threading.Event()
        self._timer = QTimer(self)
        self._timer.setInterval(60)
        self._timer.timeout.connect(self._poll)
        self.setWindowTitle("声渡 · 快速设置" if commit else "声渡 · 设备诊断")
        self.setMinimumWidth(560)
        self.resize(600, 420)
        root = QVBoxLayout(self)
        self._root = root
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        self.heading = _label("", "sectionTitle")
        root.addWidget(self.heading)
        self.pages = QStackedWidget()
        root.addWidget(self.pages, 1)
        scene = QFrame()
        scene.setObjectName("card")
        self.pages.addWidget(scene)
        grid = QGridLayout(scene)
        grid.setContentsMargins(18, 14, 18, 14)
        grid.setSpacing(10)
        self.scene = _combo(
            [("只看字幕", "listen"), ("双向同传 · 按住说话", "duplex")],
            "duplex" if config.enable_mic and config.play_mic_voice and not first_run else "listen",
        )
        self.mine = _combo(languages, config.source_language)
        self.theirs = _combo(languages, config.target_language)
        self.profile = _combo(
            [
                ("均衡 · 日常对话", "balanced"),
                ("极速 · 短句优先", "turbo"),
                ("本地隐私 · 离线启动", "private"),
            ],
            "private"
            if config.offline_on_start
            else "turbo"
            if config.quality_preset == "turbo"
            else "balanced",
        )
        self.engine = _combo(
            [("本地翻译", "local"), ("火山同传 · 云端计费", "volc")],
            "volc" if config.translation_mode == "volc" and not first_run else "local",
        )
        for row, (name, widget) in enumerate(
            (
                ("使用场景", self.scene),
                ("我的语言", self.mine),
                ("对方语言", self.theirs),
                ("性能预设", self.profile),
                ("翻译引擎", self.engine),
            )
        ):
            grid.addWidget(_label(name), row, 0)
            grid.addWidget(widget, row, 1)
        grid.setColumnStretch(1, 1)
        self.description = _label("")
        grid.addWidget(self.description, 5, 0, 1, 2)
        grid.setRowStretch(6, 1)
        audio = QFrame()
        audio.setObjectName("card")
        self.pages.addWidget(audio)
        form = QGridLayout(audio)
        form.setContentsMargins(18, 14, 18, 14)
        form.setSpacing(10)
        self.backend = _combo(
            [
                ("系统回采 · 包含其他应用声音", "loopback"),
                ("指定应用 · 稍后选择播放源", "application"),
            ],
            config.capture_backend,
        )
        self.game = _devices(
            [d for d in devices.captures if d.loopback],
            config.loopback_device,
            config.loopback_device_name,
            "选择系统回采设备",
        )
        self.mic = _devices(
            [d for d in devices.microphones if d.local],
            config.input_device,
            config.input_device_name,
            "选择真实麦克风",
        )
        self.output = _devices(
            [d for d in devices.outputs if d.cable],
            config.output_device,
            config.output_device_name,
            "选择虚拟声卡",
        )
        self.monitor = _devices(
            [d for d in devices.outputs if d.local],
            config.monitor_device,
            config.monitor_device_name,
            "关闭",
        )
        if config.loopback_device is None and self.game.count() == 2:
            self.game.setCurrentIndex(1)
        if config.output_device is None and self.output.count() == 2:
            self.output.setCurrentIndex(1)
        if config.loopback_device is None and self.game.count() == 1:
            self.backend.setCurrentIndex(self.backend.findData("application"))
        self.mic_test = QPushButton("测音量 · 3 秒")
        self.ear_test = QPushButton("播放短音")
        self.mic_test.clicked.connect(self._measure)
        self.ear_test.clicked.connect(self._tone)
        self.file_test = QPushButton("校验本地模型")
        self.file_test.clicked.connect(self._files)
        self._rows: list[tuple[QLabel, QComboBox, QPushButton | None]] = []
        for row, (title, combo, button) in enumerate(
            (
                ("捕获方式", self.backend, None),
                ("字幕音源", self.game, None),
                ("麦克风", self.mic, self.mic_test),
                ("对方听到", self.output, None),
                ("译文耳返", self.monitor, self.ear_test),
            )
        ):
            label = _label(title)
            self._rows.append((label, combo, button))
            form.addWidget(label, row, 0)
            form.addWidget(combo, row, 1, 1, 1 if button else 2)
            if button:
                form.addWidget(button, row, 2)
        form.setColumnStretch(1, 1)
        self.route = _label("")
        form.addWidget(self.route, 5, 0, 1, 3)
        form.setRowStretch(6, 1)
        self.feedback = _label("")
        root.addWidget(self.feedback)
        buttons = QHBoxLayout()
        root.addLayout(buttons)
        self.cancel_button = QPushButton("稍后设置" if first_run else "取消" if commit else "关闭")
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        buttons.addStretch(1)
        buttons.addWidget(self.file_test)
        self.back = QPushButton("上一步")
        self.back.clicked.connect(lambda: self._page(0))
        buttons.addWidget(self.back)
        self.next = QPushButton()
        self.next.setObjectName("primaryButton")
        self.next.clicked.connect(self._advance)
        buttons.addWidget(self.next)
        self.next.setDefault(True)
        for combo in self.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.currentIndexChanged.connect(self._refresh)
        for btn in self.findChildren(QPushButton):
            btn.setAutoDefault(False)
        self._page(0 if commit else 1)

    def _page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        self.heading.setText(
            ("1 / 2    场景与语言", "2 / 2    音频设备")[index]
            if self._commit
            else "设备诊断 · 测试不会保存设置"
        )
        self.back.setVisible(bool(index and self._commit))
        self.next.setVisible(self._commit is not None)
        self.next.setText("保存并完成" if index else "下一步")
        self._refresh()

    def choices(self) -> SetupChoices:
        return SetupChoices(
            self.scene.currentData() == "duplex" or self._commit is None,
            self.mine.currentData(),
            self.theirs.currentData(),
            self.profile.currentData(),
            self.engine.currentData() == "volc",
            self.backend.currentData() == "application",
            self.game.currentData(),
            self.mic.currentData(),
            self.output.currentData(),
            self.monitor.currentData(),
        )

    def _refresh(self) -> None:
        private = self.profile.currentData() == "private"
        local_only = private or offline.enabled() or self._base.offline_on_start
        if local_only:
            self.engine.setCurrentIndex(0)
        self.engine.setEnabled(not local_only)
        c = self.choices()
        audio = self.pages.currentIndex() == 1
        self.file_test.setVisible(bool(not audio and not c.cloud))
        self.file_test.setEnabled(True)
        notes = []
        if c.cloud:
            notes.append("开启通道后，音频会发送至火山引擎，按量计费。")
            notes.append("在「设置 → 云端服务」配置密钥。")
        elif private:
            notes.append(
                "保存后关闭翻译记录。"
                + ("当前已离线。" if offline.enabled() else "重启后离线运行，请提前准备模型。")
            )
        elif offline.enabled():
            notes.append("当前离线，缺少模型时不会下载。")
        elif self._base.offline_on_start:
            notes.append("下次启动仍为离线模式，请提前准备模型。")
        else:
            model = nllb_source(self._base.economy_nllb_model)
            size = f"（仅翻译模型约 {model.size_mb} MB）" if model else ""
            notes.append(f"首次使用可能联网下载模型{size}。")
        if not private and self._base.transcript_logging_enabled:
            notes.append("翻译记录保存在本机。")
        if c.preset == "turbo":
            notes.append("不过滤音源中的静音，可能增加费用。" if c.cloud else "长句可能被拆分。")
        self.description.setText("".join(notes))
        show_mic = c.duplex or not self._commit
        for index, row in enumerate(self._rows):
            visible = not c.application if index == 1 else index == 0 or show_mic
            for widget in row:
                if widget:
                    widget.setVisible(visible)
        self.mic_test.setEnabled(c.mic is not None)
        self.ear_test.setEnabled(c.monitor is not None)
        hints = []
        if c.application and self._commit:
            hints.append("让目标应用播放声音，再到「同传字幕」刷新并选择应用。")
        if show_mic:
            if self._commit:
                key = combo_to_display(self._base.mic_hold_key)
                hints.append(f"开启麦克风后，按住 {key} 将译文发给对方。")
            if c.output:
                monitor = f"{c.output.device}.monitor"
                if monitor in self._devices.cable_inputs:
                    hints.append(f"目标应用的麦克风：{monitor}")
                elif self._devices.cable_inputs:
                    hints.append(
                        "请核对目标应用的麦克风：" + "、".join(self._devices.cable_inputs[:2])
                    )
                else:
                    hints.append("未找到配对设备，请检查 CABLE Output 或虚拟输出的 monitor。")
            hints.append("测音量不保存或转发录音；短音只发往所选耳机。")
        self.route.setText("\n".join(hints))
        self.route.setVisible(bool(hints))
        self.next.setEnabled(True)
        message = ""
        try:
            if not self._commit:
                c.route_config(self._base, diagnostic=True)
            elif audio:
                c.build(self._base)
            else:
                c.engine_config(self._base)
        except ValueError as exc:
            message = str(exc)
            if not self._commit and not c.output and c.mic and (c.application or c.game):
                message = "未选虚拟声卡，请检查 CABLE Input 或虚拟输出。"
            self.next.setEnabled(False)
            self.file_test.setEnabled(False)
        self._feedback(message)

    def _feedback(self, message: str) -> None:
        self.feedback.setText(message)
        self.feedback.setVisible(bool(message))
        # QStackedWidget normally reserves the tall duplex form on both pages.
        page = self.pages.currentWidget()
        if page is not None and (form := page.layout()) is not None:
            margins = self._root.contentsMargins()
            width = self.contentsRect().width() - margins.left() - margins.right()
            form.invalidate()
            height = form.totalHeightForWidth(width)
            self.pages.setFixedHeight(height if height > 0 else form.totalSizeHint().height())
        self._root.activate()
        self.resize(self.width(), self.sizeHint().height())

    def _advance(self) -> None:
        if not self._commit or self._future is not None or not self.next.isEnabled():
            return
        if not self.pages.currentIndex():
            self._page(1)
            return
        try:
            self._commit(self.choices())
        except Exception as exc:
            self._feedback(f"未能保存：{exc}")
            return
        self.accept()

    def _measure(self) -> None:
        self._run(diagnostics.test_microphone, self.mic.currentData(), "请对着麦克风说话…")

    def _tone(self) -> None:
        self._run(diagnostics.test_headphones, self.monitor.currentData(), "正在向耳机发送短音…")

    def _files(self) -> None:
        cfg = self.choices().engine_config(self._base)
        self._run(check_setup_files, cfg, "正在检查模型文件，不下载…")

    def _run(self, task: Callable[..., str], target: object, pending: str) -> None:
        if self._future or target is None or self._cancel.is_set():
            return
        self._future = self._executor.submit(task, target, self._cancel)
        self.pages.setEnabled(False)
        for button in (self.file_test, self.next, self.back):
            button.setEnabled(False)
        self._feedback(pending)
        self._timer.start()

    def _poll(self) -> None:
        if not self._future or not self._future.done():
            return
        self._timer.stop()
        try:
            message = self._future.result()
        except Exception as exc:
            message = f"检查未通过：{exc}"
        self._future = None
        self.pages.setEnabled(True)
        self.file_test.setEnabled(True)
        self.back.setEnabled(True)
        self._refresh()
        if not self.next.isEnabled():
            message += "\n" + self.feedback.text()
        self._feedback(message)

    @property
    def pending(self) -> Future[str] | None:
        return self._future

    @override
    def done(self, result: int) -> None:
        self._timer.stop()
        self._cancel.set()
        if self._future:
            self._future.cancel()
        super().done(result)
