"""Adapter interface.

The harness calls only `load`, `generate`, `weights_mb` and `close`. Every model
has its own adapter class (one file per model in `adapters/`); what differs between
inference runtimes lives in `adapters/backends.py`, shared by all model adapters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class ModelUnavailable(RuntimeError):
    """Raised from `load()` when the model cannot be used here (missing runtime, gated weights).

    The harness skips the model and records the reason instead of aborting the run.
    """


@dataclass(frozen=True)
class Generation:
    """One answer. `text` is the verbatim model output (adapters only strip reasoning tags)."""

    text: str
    prompt_tokens: int
    output_tokens: int
    #: time to first generated token, ms (prefill included)
    ttft_ms: float | None


class Adapter(Protocol):
    #: only test control adapters set `True`; the harness gives reference answers to those alone
    needs_ground_truth: bool

    def load(self, config: dict) -> None: ...

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        """Greedy decoding, no cache reused from a previous call (every request is cold)."""

    def weights_mb(self) -> float | None: ...

    def close(self) -> None: ...


def weight_files_mb(path: str | Path) -> float:
    """Size of the weight files in MB: one file, or every *.safetensors / *.gguf / *.bin of a folder."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size / (1024 * 1024)
    files = [p for ext in ("*.safetensors", "*.gguf", "*.bin") for p in path.glob(ext)]
    return sum(p.stat().st_size for p in files) / (1024 * 1024)
