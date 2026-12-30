"""Lifecycle of the system monitor, without a real NVIDIA driver."""

import sys
import threading
from unittest.mock import Mock

import pytest

from src.utils.device_utils import ResourceMonitor


@pytest.mark.parametrize("missing_device", [True, False])
def test_monitor_balances_nvml_and_interrupts_sleep(monkeypatch, missing_device):
    nvml = Mock()
    if missing_device:
        nvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError("no device")
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    monitor = ResourceMonitor(interval_ms=60000)
    sampled = threading.Event()
    monkeypatch.setattr(monitor, "_collect", sampled.set)
    for cycle in range(1, 4):
        sampled.clear()
        monitor.start()
        thread = monitor._thread
        try:
            assert sampled.wait(2)
            assert monitor.has_gpu is not missing_device
            monitor.start()
            assert thread is monitor._thread
        finally:
            monitor.stop()
            monitor.stop()
        assert not thread.is_alive() and not monitor.has_gpu
        assert nvml.nvmlInit.call_count == nvml.nvmlShutdown.call_count == cycle
