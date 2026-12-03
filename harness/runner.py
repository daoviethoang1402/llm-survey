"""Run one model over the dataset and return per-sample scores and resource probes.

Per model (docs/METRIC.md): warm-up on the first samples (not recorded), then one pass
over the whole dataset that gives both answer quality and resource footprint. The timer
covers only `generate()`; scoring happens outside it. There are no gates: a model that
loads is always measured and reported.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import adapters
import scoring
from adapters.base import ModelUnavailable

from . import probe
from .prompt import build_messages

ROOT = Path(__file__).resolve().parent.parent

#: Orin Nano 8 GB: unified memory left for the inference process after OS/JetPack.
ORIN_BUDGET_MB = 6000.0
#: A cuda model below this peak VRAM almost surely ran on CPU.
CPU_FALLBACK_VRAM_MB = 100.0

STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_LOAD_FAILED = "load_failed"
STATUS_RUN_FAILED = "run_failed"


def load_manifest(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    adapter: str
    backend: str
    #: reported as `precision` (e.g. `fp16`, `awq-int4`, `gguf-q4_k_m`)
    precision: str
    #: every other parameter — the registry is the only place declaring them
    config: dict = field(default_factory=dict)

    @property
    def device(self) -> str:
        return str(self.config.get("provider", "cuda"))


@dataclass
class RunContext:
    records: list[dict]
    warmup_samples: int = 0
    max_new_tokens: int = 256
    num_threads: int = 4


@dataclass
class ModelResult:
    spec: ModelSpec
    status: str = STATUS_OK
    rows: list[dict] = field(default_factory=list)
    resource: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    #: wall time of `adapter.load()` (weights read + moved to the device), seconds
    load_s: float | None = None


def _adapter_config(adapter, ctx: RunContext, spec: ModelSpec) -> dict:
    config = {**spec.config, "num_threads": ctx.num_threads}
    if "path" in config:
        config["path"] = str((ROOT / config["path"]).resolve())
    if getattr(adapter, "needs_ground_truth", False):  # control adapters only
        config["references"] = {
            tuple(m["content"] for m in build_messages(r)): r for r in ctx.records
        }
    return config


def _run_pass(adapter, ctx: RunContext, records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        messages = build_messages(record)
        started = time.perf_counter()
        gen = adapter.generate(messages, ctx.max_new_tokens)
        latency_ms = (time.perf_counter() - started) * 1000.0
        score = scoring.score_record(record, gen.text)
        rows.append({
            "id": record["id"],
            "lang": record["lang"],
            "venue_type": record["venue_type"],
            "question": record["question"],
            "answer": record["answer"],
            "key_points": record.get("key_points") or [],
            "output": gen.text,
            **asdict(score),
            "prompt_tokens": gen.prompt_tokens,
            "output_tokens": gen.output_tokens,
            "ttft_ms": gen.ttft_ms,
            "latency_ms": latency_ms,
        })
    return rows


def _resource(spec: ModelSpec, adapter, rows: list[dict], sampler: probe.MemorySampler) -> dict:
    rounded = lambda value, digits=1: None if value is None else round(value, digits)  # noqa: E731
    latencies = [row["latency_ms"] for row in rows]
    ttfts = [row["ttft_ms"] for row in rows if row["ttft_ms"] is not None]
    decode_s = sum(row["latency_ms"] - (row["ttft_ms"] or 0.0) for row in rows) / 1000.0
    tokens = sum(row["output_tokens"] for row in rows)
    gen = sampler.peak("gen")
    return {
        "device": spec.device,
        "backend": spec.backend,
        "precision": spec.precision,
        "model_size_mb": rounded(adapter.weights_mb()),
        # @peaksum, generation only (warm-up + measured pass): RAM and VRAM read in the
        # same poll, the one where their sum is highest -> compared with the Orin budget
        "gen_ram_mb": rounded(gen.ram_mb) if gen else None,
        "gen_vram_mb": rounded(gen.vram_mb) if gen else None,
        "gen_peak_mb": rounded(gen.total_mb) if gen else None,
        # @peakself, whole run (loading included), each at its own moment: never add them up.
        # RAM = VmHWM (exact, kernel-tracked); VRAM = highest sampled value.
        "peak_rss_mb": rounded(probe.peak_rss_mb()),
        "peak_vram_mb": rounded(sampler.peak_vram_mb),
        "vram_method": sampler.method,
        "latency_p50_ms": rounded(scoring.percentile(latencies, 0.50)),
        "latency_p95_ms": rounded(scoring.percentile(latencies, 0.95)),
        "ttft_p50_ms": rounded(scoring.percentile(ttfts, 0.50)),
        "throughput_tok_s": round(tokens / decode_s, 2) if decode_s > 0 else None,
        # GPU clock/temperature only mean something when the model ran on the GPU
        **(probe.gpu_state() if spec.device == "cuda" else {}),
    }


def _notes(spec: ModelSpec, ctx: RunContext, result: ModelResult) -> list[str]:
    notes = []
    res = result.resource
    vram, gen_peak = res.get("peak_vram_mb"), res.get("gen_peak_mb")
    if spec.device == "cuda" and vram is not None and vram < CPU_FALLBACK_VRAM_MB:
        notes.append(f"provider is cuda but peak VRAM is {vram:.0f} MB: the runtime most likely ran on CPU")
    if gen_peak is not None and gen_peak > ORIN_BUDGET_MB:
        notes.append(f"peak RAM + VRAM while generating = {gen_peak:.0f} MB > Orin Nano budget "
                     f"{ORIN_BUDGET_MB:.0f} MB")
    cut = sum(1 for row in result.rows if row["output_tokens"] >= ctx.max_new_tokens)
    if cut:
        notes.append(f"{cut} answer(s) hit max_new_tokens={ctx.max_new_tokens} (truncated)")
    clock, clock_max = res.get("gpu_sm_clock_mhz"), res.get("gpu_sm_clock_max_mhz")
    if clock and clock_max and clock < 0.8 * clock_max:
        notes.append(f"GPU SM clock {clock:.0f}/{clock_max:.0f} MHz at the end of the pass: possible throttling")
    return notes


def run_model(spec: ModelSpec, ctx: RunContext) -> ModelResult:
    """Load → warm-up → one measured pass for one model; writes no file."""
    result = ModelResult(spec=spec)
    sampler = probe.MemorySampler(gpu=spec.device == "cuda").start()  # phase `load`
    adapter = adapters.create(spec.adapter)
    try:
        started = time.perf_counter()
        adapter.load(_adapter_config(adapter, ctx, spec))
        result.load_s = round(time.perf_counter() - started, 1)
        sampler.set_phase("gen")
        if ctx.warmup_samples > 0:
            _run_pass(adapter, ctx, ctx.records[: ctx.warmup_samples])
    except ModelUnavailable as exc:
        result.status, result.error = STATUS_UNAVAILABLE, str(exc)
    except Exception as exc:  # noqa: BLE001 - a load failure is a result, not a crash
        result.status, result.error = STATUS_LOAD_FAILED, f"{type(exc).__name__}: {exc}"
    if result.status != STATUS_OK:
        sampler.stop()
        return result

    try:
        result.rows = _run_pass(adapter, ctx, ctx.records)
    except Exception as exc:  # noqa: BLE001
        result.status, result.error = STATUS_RUN_FAILED, f"{type(exc).__name__}: {exc}"
    finally:
        sampler.stop()

    if result.rows:
        result.resource = _resource(spec, adapter, result.rows, sampler)
        result.notes = _notes(spec, ctx, result)
    try:
        adapter.close()
    except Exception:  # noqa: BLE001 - the process ends right after; never lose the result
        pass
    return result
