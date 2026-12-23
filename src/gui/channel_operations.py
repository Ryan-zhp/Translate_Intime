"""Serialize session operations and marshal completions to the Qt thread."""

from __future__ import annotations

import functools
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from src.utils.logger import logger

Channel = Literal["mic", "game"]
Completion = Callable[[], None]


class ChannelOperations(QObject):
    finished = pyqtSignal(object)

    def __init__(self, parent: QObject, refresh: Completion, report: Callable[[str], None]) -> None:
        super().__init__(parent)
        self.busy: Counter[str] = Counter()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="channel-op")
        self._refresh = refresh
        self._report = report
        self._closed = False
        self.finished.connect(self._deliver)

    @pyqtSlot(object)
    def _deliver(self, callback: Completion) -> None:
        if not self._closed:
            callback()

    def run(self, channels: Channel | tuple[Channel, ...], work: Callable[[], Completion]) -> None:
        if self._closed:
            return
        names = (channels,) if isinstance(channels, str) else channels
        self.busy.update(names)
        self._refresh()

        def run() -> None:
            try:
                done = work()
            except Exception as exc:
                logger.exception("Channel operation failed")
                done = functools.partial(self._report, f"通道操作失败: {exc}")

            def finish() -> None:
                for name in names:
                    self.busy[name] -= 1
                    if not self.busy[name]:
                        del self.busy[name]
                try:
                    done()
                finally:
                    self._refresh()

            if not self._closed:
                self.finished.emit(finish)

        self.executor.submit(run)

    def shutdown(self, *, wait: bool, cancel_futures: bool = False) -> None:
        self._closed = True
        self.executor.shutdown(wait=wait, cancel_futures=cancel_futures)
