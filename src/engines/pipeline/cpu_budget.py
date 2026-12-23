"""Conservative per-runtime CPU limits, evaluated on the model loader thread."""

from __future__ import annotations

import os
import threading
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import psutil


@dataclass(frozen=True, slots=True)
class CpuBudget:
    asr: int
    mt: int


def cpu_budget() -> CpuBudget:
    # Don't size every concurrent native pool from the full logical CPU count.
    available = os.cpu_count() or 1
    with suppress(AttributeError, NotImplementedError, OSError, psutil.Error):
        available = min(available, len(psutil.Process().cpu_affinity()))
    try:
        physical = psutil.cpu_count(logical=False)
    except (NotImplementedError, OSError, psutil.Error):
        physical = None
    cores = min(available, physical or max(1, available // 2))
    # Leave headroom for capture, the single-threaded recognizer and foreground work.
    asr = max(1, min(4, cores - 2))
    mt = max(1, min(3, cores // 2))
    try:
        ceiling = int(os.environ.get("OMP_NUM_THREADS", ""))
    except ValueError:
        ceiling = 0
    if ceiling > 0:
        asr, mt = min(asr, ceiling), min(mt, ceiling)
    return CpuBudget(asr, mt)


_torch_lock = threading.Lock()


def limit_torch_cpu(torch: Any) -> None:
    # PyTorch intra-op policy is shared. Only lower it on CPU model load, never
    # toggle it around individual calls or increase an existing smaller budget.
    with _torch_lock:
        threads = cpu_budget().asr
        if torch.get_num_threads() > threads:
            torch.set_num_threads(threads)
