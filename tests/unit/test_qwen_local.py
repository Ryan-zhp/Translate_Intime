"""Local Qwen runtime placement must not require Accelerate on CPU."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.engines.pipeline.qwen_asr import QwenLocalAsr


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_qwen_explicit_device_map_only_for_gpu(monkeypatch, device):
    loader = Mock(return_value=(Mock(), {}))
    runtime = SimpleNamespace(
        AutoProcessor=Mock(),
        Qwen3ASRForConditionalGeneration=SimpleNamespace(from_pretrained=loader),
    )
    torch = SimpleNamespace(
        float32="float32", bfloat16="bfloat16", get_num_threads=lambda: 32, set_num_threads=Mock()
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", runtime)
    monkeypatch.setattr("src.engines.pipeline.qwen_asr.resolve_torch_device", lambda _: device)
    model = QwenLocalAsr(model_id="qwen3-asr-0.6b", device_preference=device)
    monkeypatch.setattr(model, "_ensure_files", lambda: True)
    assert model._load()
    kwargs = loader.call_args.kwargs
    assert kwargs["local_files_only"] is True
    if device == "cpu":
        assert "device_map" not in kwargs
        assert 1 <= torch.set_num_threads.call_args.args[0] <= 4
    else:
        assert kwargs["device_map"] == device
        torch.set_num_threads.assert_not_called()


def test_qwen_requires_explicit_non_sampling_generation_for_reuse():
    model = QwenLocalAsr()
    assert not model.reusable_preview
    model._model = SimpleNamespace(generation_config=SimpleNamespace(do_sample=True))
    assert not model.reusable_preview and not model.predecode_on_pause
    model._model.generation_config.do_sample = False
    assert model.reusable_preview and model.predecode_on_pause
    model._device = "cuda:0"
    assert not model.predecode_on_pause
