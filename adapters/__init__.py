"""Adapter registry — the only place that knows which adapters exist.

One adapter per model (`FACTORIES`); the runtime is picked per registry entry with
`backend`. Adding a model = one file + one `FACTORIES` entry; the harness and the
scoring do not change.
"""

from __future__ import annotations

from collections.abc import Callable

from adapters.base import Adapter
from adapters.gemma3 import Gemma3Adapter
from adapters.llama3_2 import Llama32Adapter
from adapters.qwen2_5 import Qwen25Adapter
from adapters.qwen3 import Qwen3Adapter
from adapters.seallm_v3 import SeaLLMv3Adapter

FACTORIES: dict[str, Callable[[], Adapter]] = {
    "qwen3": Qwen3Adapter,
    "qwen2.5": Qwen25Adapter,
    "gemma3": Gemma3Adapter,
    "llama3.2": Llama32Adapter,
    "seallm-v3": SeaLLMv3Adapter,
}

#: `config` keys every entry may declare.
COMMON_KEYS = frozenset({"adapter", "backend", "precision", "provider", "note"})

#: Per-backend `config` contract, checked by `harness/registry.py` at load time.
#: `precisions` = the `precision` labels this backend can actually run.
BACKENDS: dict[str, dict] = {
    "llama.cpp": {
        "allowed": frozenset({"path", "n_ctx", "n_gpu_layers", "flash_attn"}),
        "required": frozenset({"path"}),
        "precisions": frozenset({"gguf-q4_0", "gguf-q4_k_m", "gguf-q8_0", "gguf-f16"}),
    },
    "transformers": {
        # gptq_backend: pin the gptqmodel kernel (GPTQ checkpoints only), e.g. `gptq_torch`
        "allowed": frozenset({"path", "torch_dtype", "gptq_backend"}),
        "required": frozenset({"path", "torch_dtype"}),
        "precisions": frozenset({"fp16", "bf16", "fp32", "awq-int4", "gptq-int4", "gptq-int8"}),
    },
}


def create(name: str) -> Adapter:
    try:
        return FACTORIES[name]()
    except KeyError:
        raise KeyError(f"unknown adapter: {name!r}; known {sorted(FACTORIES)}") from None
