import sys
from types import ModuleType, SimpleNamespace

from src.processing import _load_vllm_model


def test_vllm_defaults_to_all_visible_gpus_and_90_percent_memory(monkeypatch):
    options = {}

    class FakeLLM:
        def __init__(self, model, **kwargs):
            options.update(kwargs)

    vllm_module = ModuleType("vllm")
    vllm_module.LLM = FakeLLM
    torch_module = ModuleType("torch")
    torch_module.cuda = SimpleNamespace(device_count=lambda: 4)

    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.delenv("VLLM_TENSOR_PARALLEL_SIZE", raising=False)
    _load_vllm_model.cache_clear()
    try:
        _load_vllm_model("test-model")
    finally:
        _load_vllm_model.cache_clear()

    assert options == {
        "tensor_parallel_size": 4,
        "gpu_memory_utilization": 0.9,
    }
