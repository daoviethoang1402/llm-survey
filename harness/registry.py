"""Read and validate `registry.yaml` — the only place that knows about models.

This module never runs a model. Every typo or contradiction is rejected here, before
any model is loaded. Each entry has only `name` + `config`; the per-backend key
contract lives in `adapters.BACKENDS`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

import adapters
from adapters.backends import TransformersBackend
from harness.runner import ROOT, ModelSpec

ALLOWED_TOP = {"version", "run", "models"}
ALLOWED_MODEL = {"name", "config"}
ALLOWED_RUN = {"num_threads", "warmup_samples", "max_new_tokens"}
PROVIDERS = ("cpu", "cuda")


class RegistryError(SystemExit):
    """Invalid registry — stop before loading any model."""

    def __init__(self, path: Path, problems: list[str]):
        body = "\n".join(f"  - {item}" for item in problems)
        super().__init__(f"{path}: {len(problems)} configuration error(s)\n{body}")


@dataclass(frozen=True)
class Registry:
    path: Path
    num_threads: int
    warmup_samples: int
    max_new_tokens: int
    specs: tuple[ModelSpec, ...] = field(default_factory=tuple)

    def by_name(self, name: str) -> ModelSpec:
        for spec in self.specs:
            if spec.name == name:
                return spec
        raise KeyError(f"no model {name!r} in {self.path.name}")


def _check_keys(where: str, given, allowed, problems: list[str]) -> None:
    unknown = sorted(set(given) - set(allowed))
    if unknown:
        problems.append(f"{where}: unknown key(s) {unknown}; allowed {sorted(allowed)}")


def _check_model(entry, seen: set[str], problems: list[str]) -> ModelSpec | None:
    if not isinstance(entry, dict) or "name" not in entry:
        problems.append("models[]: every entry needs `name` and `config`")
        return None
    name = str(entry["name"]).strip()
    where = f"models[{name}]"
    _check_keys(where, entry, ALLOWED_MODEL, problems)
    if name in seen:
        problems.append(f"{where}: duplicate `name`")
    seen.add(name)
    config = entry.get("config")
    if not isinstance(config, dict):
        problems.append(f"{where}: `config` missing or not a mapping")
        return None

    adapter, backend, precision = config.get("adapter"), config.get("backend"), config.get("precision")
    if adapter not in adapters.FACTORIES:
        problems.append(f"{where}.config.adapter: {adapter!r} unknown; known {sorted(adapters.FACTORIES)}")
    if backend not in adapters.BACKENDS:
        problems.append(f"{where}.config.backend: {backend!r} unknown; known {sorted(adapters.BACKENDS)}")
        return None
    deal = adapters.BACKENDS[backend]
    _check_keys(f"{where}.config", config, adapters.COMMON_KEYS | deal["allowed"], problems)
    for key in sorted(deal["required"] | {"precision"}):
        if config.get(key) in (None, ""):
            problems.append(f"{where}.config: missing `{key}` (required by {backend})")
    if precision and precision not in deal["precisions"]:
        problems.append(f"{where}.config.precision: {precision!r} cannot run on {backend}; "
                        f"allowed {sorted(deal['precisions'])}")
    if backend == "transformers":
        dtype = config.get("torch_dtype")
        if dtype not in TransformersBackend.DTYPES:
            problems.append(f"{where}.config.torch_dtype: {dtype!r} not in {list(TransformersBackend.DTYPES)}")
        if config.get("gptq_backend") and not str(precision).startswith("gptq-"):
            problems.append(f"{where}.config.gptq_backend: only for GPTQ checkpoints, precision is {precision!r}")
        if precision in TransformersBackend.DTYPES and dtype in TransformersBackend.DTYPES and precision != dtype:
            problems.append(f"{where}.config: precision {precision!r} != torch_dtype {dtype!r} "
                            "(the reported precision must be the one actually run)")
    provider = config.get("provider", "cuda")
    if provider not in PROVIDERS:
        problems.append(f"{where}.config.provider: {provider!r} not in {list(PROVIDERS)}")
    if adapter not in adapters.FACTORIES:
        return None
    return ModelSpec(name=name, adapter=str(adapter), backend=str(backend),
                     precision=str(precision or ""), config=dict(config))


def load(path: Path | str | None = None, only: list[str] | None = None) -> Registry:
    """Read and validate the registry. Any problem ⇒ `RegistryError` listing all of them."""
    target = Path(path) if path else ROOT / "registry.yaml"
    if not target.is_file():
        raise RegistryError(target, ["registry file not found"])
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise RegistryError(target, ["top level must be a mapping"])
    problems: list[str] = []
    _check_keys("registry", raw, ALLOWED_TOP, problems)
    run_cfg = raw.get("run") or {}
    _check_keys("run", run_cfg, ALLOWED_RUN, problems)

    specs: list[ModelSpec] = []
    seen: set[str] = set()
    for entry in raw.get("models") or []:
        spec = _check_model(entry, seen, problems)
        if spec is not None and (not only or spec.name in only):
            specs.append(spec)
    if only:
        missing = sorted(set(only) - seen)
        if missing:
            problems.append(f"--model: not in the registry: {missing}")
        specs.sort(key=lambda spec: only.index(spec.name))
    if not specs and not problems:
        problems.append("models: the registry has no model")
    if problems:
        raise RegistryError(target, problems)
    return Registry(
        path=target,
        num_threads=int(run_cfg.get("num_threads") or 4),
        warmup_samples=int(run_cfg.get("warmup_samples", 3)),
        max_new_tokens=int(run_cfg.get("max_new_tokens", 256)),
        specs=tuple(specs),
    )
