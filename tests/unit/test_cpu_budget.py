"""Local CPU allocation and rolling draft policy; no device or weights needed."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.core.latency import InferenceMetrics
from src.engines.pipeline import cpu_budget as budget
from src.models.enums import Direction


@pytest.mark.parametrize(
    "logical,physical,affinity,omp,expected",
    [
        (12, 6, 12, "4", (4, 3)),
        (12, 6, 2, "", (1, 1)),
        (64, 32, 64, "1", (1, 1)),
        (64, 32, 64, "bad", (4, 3)),
        (8, None, 8, "0", (2, 2)),
        (None, None, 1, "", (1, 1)),
    ],
)
def test_budget_caps_native_pools(monkeypatch, logical, physical, affinity, omp, expected):
    monkeypatch.setattr(budget.os, "cpu_count", lambda: logical)
    monkeypatch.setattr(budget.psutil, "cpu_count", lambda logical: physical)
    monkeypatch.setattr(
        budget.psutil, "Process", lambda: SimpleNamespace(cpu_affinity=lambda: range(affinity))
    )
    monkeypatch.setenv("OMP_NUM_THREADS", omp)
    assert budget.cpu_budget() == budget.CpuBudget(*expected)


def test_restricted_platform_and_smaller_torch_pool(monkeypatch):
    monkeypatch.setattr(budget.psutil, "Process", Mock(side_effect=budget.psutil.AccessDenied()))
    monkeypatch.setattr(budget.psutil, "cpu_count", Mock(side_effect=NotImplementedError()))
    monkeypatch.setattr(budget.os, "cpu_count", lambda: 12)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert budget.cpu_budget() == budget.CpuBudget(4, 3)
    torch = Mock()
    torch.get_num_threads.return_value = 1
    budget.limit_torch_cpu(torch)
    torch.set_num_threads.assert_not_called()


def test_hymt_limits_prompt_and_generation_threads(monkeypatch, tmp_path):
    from src.engines.pipeline.llm_mt import HyMtLocal
    from src.utils.model_fetch import RepoManifest

    loader = Mock()
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(Llama=loader))
    monkeypatch.setattr(RepoManifest, "ready", lambda *args: True)
    mt = HyMtLocal(model_dir=tmp_path, device_preference="cpu")
    assert mt._load()
    options = loader.call_args.kwargs
    assert options["n_threads"] == options["n_threads_batch"] == budget.cpu_budget().mt
    assert options["n_gpu_layers"] == 0


@pytest.mark.parametrize("slow", ["asr", "mt"])
def test_recent_cost_thins_repeated_drafts_then_recovers(slow):
    metrics = InferenceMetrics()
    game, mic = Direction.INBOUND, Direction.OUTBOUND
    for _ in range(3):
        metrics.recognition(game, 500 if slow == "asr" else 100, 1000)
        metrics.translation(game, 500 if slow == "mt" else 100)
    assert metrics.allow_preview(game, repeat=False)
    assert not metrics.allow_preview(game, repeat=True)
    assert metrics.allow_preview(mic, repeat=True)
    for _ in range(3):
        metrics.recognition(game, 100, 1000)
        metrics.translation(game, 50)
    assert metrics.allow_preview(game, repeat=True)
