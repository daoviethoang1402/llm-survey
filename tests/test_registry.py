"""Registry validation: the real registry loads; contradictions are rejected."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

import adapters
from harness.registry import RegistryError, load

ROOT = Path(__file__).resolve().parent.parent
BASE = {"adapter": "qwen3", "backend": "llama.cpp", "precision": "gguf-q4_k_m", "path": "models/x.gguf"}


def _load(*configs: dict):
    doc = {"version": 1, "models": [{"name": f"m{i}", "config": c} for i, c in enumerate(configs)]}
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(doc, handle)
    try:
        return load(handle.name)
    finally:
        Path(handle.name).unlink()


class RegistryTest(unittest.TestCase):
    def test_real_registry(self) -> None:
        reg = load(ROOT / "registry.yaml")
        self.assertEqual(len(reg.specs), 12)
        # every real adapter is used (test controls may be registered by other test modules)
        self.assertEqual({s.adapter for s in reg.specs}, {"qwen3", "qwen2.5", "gemma3", "llama3.2", "seallm-v3"})
        self.assertTrue({s.adapter for s in reg.specs} <= set(adapters.FACTORIES))

    def test_every_model_has_a_download_recipe(self) -> None:
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import download_models
        names = {s.name for s in load(ROOT / "registry.yaml").specs}
        self.assertEqual(names, set(download_models.MODELS))

    def test_valid_minimal(self) -> None:
        self.assertEqual(len(_load(BASE).specs), 1)

    def test_rejections(self) -> None:
        bad = [
            {**BASE, "adapter": "gpt-9"},                                  # unknown adapter
            {**BASE, "backend": "vllm"},                                   # unknown backend
            {**BASE, "precision": "awq-int4"},                             # not runnable by llama.cpp
            {**BASE, "torch_dtype": "fp16"},                               # key of the other backend
            {**{k: v for k, v in BASE.items() if k != "path"}},            # missing path
            {"adapter": "qwen3", "backend": "transformers", "precision": "fp16",
             "torch_dtype": "bf16", "path": "models/x"},                   # precision != dtype
            {**BASE, "provider": "remote"},                                # bad provider
            {"adapter": "qwen3", "backend": "transformers", "precision": "awq-int4",
             "torch_dtype": "fp16", "path": "models/x", "gptq_backend": "gptq_torch"},  # not a GPTQ model
        ]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(RegistryError):
                _load(config)


if __name__ == "__main__":
    unittest.main()
