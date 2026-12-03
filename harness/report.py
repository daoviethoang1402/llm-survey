"""Write the report artifacts of one run.

    summary.md        the tables to read (quality whole / per group, resources)
    quality.csv       one row per model × group: raw counts + rates
    resource.csv      one row per model
    per_sample/       one JSONL per model: every output, its score and timings
    fingerprint.json  machine and run identity (written by the CLI)
    probe.md          `--probe` only, instead of the files above except per_sample/

Cell convention: `—` = undefined (e.g. refusal accuracy of a group without unanswerable samples).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scoring import ALL, Aggregate, by_group

from .runner import ORIN_BUDGET_MB, STATUS_OK, ModelResult

UNDEFINED = "—"

QUALITY_COLUMNS = [
    "model", "group", "samples", "answerable", "unanswerable",
    "kp_found", "kp_total", "kp_recall",
    "refused_unanswerable", "refusal_accuracy", "refused_answerable", "false_refusal_rate",
    "lang_matched", "lang_match", "length_mean", "length_p95",
]
RESOURCE_COLUMNS = [
    "device", "backend", "precision", "model_size_mb",
    "gen_ram_mb", "gen_vram_mb", "gen_peak_mb", "peak_rss_mb", "peak_vram_mb", "vram_method",
    "latency_p50_ms", "latency_p95_ms", "ttft_p50_ms", "throughput_tok_s",
    "gpu_sm_clock_mhz", "gpu_sm_clock_max_mhz", "gpu_temp_c",
]


def _pct(value: float | None) -> str:
    return UNDEFINED if value is None else f"{value * 100:.1f}%"


def _num(value, digits: int = 0, unit: str = "") -> str:
    return UNDEFINED if value is None else f"{value:.{digits}f}{unit}"


def _csv(value) -> str:
    if value is None:
        return ""
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _quality_row(model: str, group: str, agg: Aggregate) -> dict:
    return {
        "model": model, "group": group, "samples": agg.samples,
        "answerable": agg.answerable, "unanswerable": agg.unanswerable,
        "kp_found": agg.kp_found, "kp_total": agg.kp_total, "kp_recall": agg.kp_recall,
        "refused_unanswerable": agg.refused_unanswerable, "refusal_accuracy": agg.refusal_accuracy,
        "refused_answerable": agg.refused_answerable, "false_refusal_rate": agg.false_refusal_rate,
        "lang_matched": agg.lang_matched, "lang_match": agg.lang_match,
        "length_mean": agg.length_mean, "length_p95": agg.length_p95,
    }


def write_per_sample(results: list[ModelResult], directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for result in results:
        if result.rows:
            with (directory / f"{result.spec.name}.jsonl").open("w", encoding="utf-8") as handle:
                for row in result.rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_quality_csv(results: list[ModelResult], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=QUALITY_COLUMNS)
        writer.writeheader()
        for result in results:
            if result.rows:
                for group, agg in by_group(result.rows).items():
                    writer.writerow({k: _csv(v) for k, v in _quality_row(result.spec.name, group, agg).items()})


def write_resource_csv(results: list[ModelResult], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "status", *RESOURCE_COLUMNS])
        writer.writeheader()
        for result in results:
            row = {"model": result.spec.name, "status": result.status}
            row.update({key: result.resource.get(key) for key in RESOURCE_COLUMNS})
            writer.writerow({key: _csv(value) for key, value in row.items()})


def _quality_line(prefix: str, agg: Aggregate) -> str:
    return (
        f"| {prefix} | {_pct(agg.kp_recall)} ({agg.kp_found}/{agg.kp_total}) | "
        f"{_pct(agg.refusal_accuracy)} ({agg.refused_unanswerable}/{agg.unanswerable}) | "
        f"{_pct(agg.false_refusal_rate)} ({agg.refused_answerable}/{agg.answerable}) | "
        f"{_pct(agg.lang_match)} ({agg.lang_matched}/{agg.samples}) | "
        f"{_num(agg.length_mean)} / {_num(agg.length_p95)} |"
    )


_QUALITY_HEAD = ("Key-point recall | Refusal accuracy | False refusal | Language match | "
                 "Length mean / p95 (tokens) |")


def write_summary_md(results: list[ModelResult], fingerprint: dict, path: Path) -> None:
    measured = [result for result in results if result.rows]
    lines = [
        "# LLM survey results",
        "",
        f"Generated `{fingerprint['timestamp']}` · GPU `{fingerprint.get('gpu') or 'none'}` · "
        f"{fingerprint.get('samples', '?')} samples · max_new_tokens {fingerprint.get('max_new_tokens', '?')} · "
        f"warm-up {fingerprint.get('warmup_samples', '?')}",
        "",
    ]
    if measured:
        lines += [
            "## 1. Answer quality — whole dataset", "",
            f"| Model | {_QUALITY_HEAD}", "|---|---:|---:|---:|---:|---:|",
        ]
        lines += [_quality_line(f"`{r.spec.name}`", Aggregate.of(r.rows)) for r in measured]
        lines += [
            "", "## 2. Answer quality — per language and venue type", "",
            f"| Model | Group | {_QUALITY_HEAD}", "|---|---|---:|---:|---:|---:|---:|",
        ]
        for result in measured:
            for group, agg in by_group(result.rows).items():
                if group != ALL:
                    lines.append(_quality_line(f"`{result.spec.name}` | `{group}`", agg))
        lines += [
            "", "## 3. Resource footprint", "",
            "| Model | Backend | Precision | Model size | RAM @peaksum | VRAM @peaksum | RAM + VRAM @peaksum | "
            "RAM @peakself | VRAM @peakself | p50 latency | p95 latency | TTFT p50 | Throughput |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for result in measured:
            res = result.resource
            mb = lambda key: _num(res.get(key), 0, " MB")  # noqa: E731
            ms = lambda key: _num(res.get(key), 0, " ms")  # noqa: E731
            lines.append(
                f"| `{result.spec.name}` | {res.get('backend')} | {res.get('precision')} | "
                f"{mb('model_size_mb')} | {mb('gen_ram_mb')} | {mb('gen_vram_mb')} | **{mb('gen_peak_mb')}** | "
                f"{mb('peak_rss_mb')} | {mb('peak_vram_mb')} | "
                f"{ms('latency_p50_ms')} | {ms('latency_p95_ms')} | {ms('ttft_p50_ms')} | "
                f"{_num(res.get('throughput_tok_s'), 1, ' tok/s')} |"
            )
        lines.append("")

    failed = [result for result in results if result.status != STATUS_OK]
    if failed:
        lines += ["## Models not measured / failed", "", "| Model | Status | Reason |", "|---|---|---|"]
        for result in failed:
            reason = (result.error or "").replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{result.spec.name}` | {result.status} | {reason} |")
        lines.append("")
    noted = [result for result in results if result.notes]
    if noted:
        lines += ["## Notes", ""]
        lines += [f"- `{r.spec.name}`: {note}" for r in noted for note in r.notes]
        lines.append("")
    lines += [
        "## How to read",
        "",
        "Definitions: `docs/METRIC.md`. Rates are micro averages; raw counts are in brackets. "
        f"`{UNDEFINED}` = undefined (empty denominator). Resources are Kaggle T4 numbers: compare models "
        f"with them, do not read them as Orin numbers. Memory: while the model generates (warm-up + measured pass, "
        "loading excluded), RAM and VRAM are read in the same poll (every 0.1 s) and added; *@peaksum* is the "
        "poll with the highest sum, so RAM @peaksum + VRAM @peaksum = RAM + VRAM @peaksum. That sum is the "
        f"footprint compared with the Orin Nano budget of {ORIN_BUDGET_MB:.0f} MB (see Notes). *@peakself* "
        "is each value's own highest over the whole run (loading included); the two come from different "
        "moments, so **do not add them up**. RAM @peakself is usually the load spike, when the weights are in "
        "RAM and VRAM at once before the host copy is freed: a large gap to RAM @peaksum means the host copy "
        "was freed, a small one means it stayed. Key points are matched verbatim after "
        "normalization: check `per_sample/` before concluding that a low recall means wrong answers.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_all(results: list[ModelResult], fingerprint: dict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "fingerprint.json").write_text(
        json.dumps(fingerprint, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_quality_csv(results, directory / "quality.csv")
    write_resource_csv(results, directory / "resource.csv")
    write_per_sample(results, directory / "per_sample")
    summary = directory / "summary.md"
    write_summary_md(results, fingerprint, summary)
    return summary


def estimate_full_run_s(result: ModelResult, full_samples: int, warmup_samples: int) -> float | None:
    """load + (warm-up + every sample) × mean latency seen in the probe.

    Probe requests are cold (no warm-up), so this slightly over-estimates.
    """
    if not result.rows or result.load_s is None:
        return None
    mean_s = sum(row["latency_ms"] for row in result.rows) / len(result.rows) / 1000.0
    return result.load_s + (warmup_samples + full_samples) * mean_s


def write_probe(results: list[ModelResult], fingerprint: dict, directory: Path,
                full_samples: int, warmup_samples: int) -> Path:
    """Can each model run on this machine, and how long would the full run take?"""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "fingerprint.json").write_text(
        json.dumps(fingerprint, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    write_per_sample(results, directory / "per_sample")
    ok = sum(result.status == STATUS_OK for result in results)
    lines = [
        "# Probe: can every model run here?",
        "",
        f"Generated `{fingerprint['timestamp']}` · GPU `{fingerprint.get('gpu') or 'none'}` · "
        f"{fingerprint.get('samples', '?')} probe sample(s) per model, no warm-up · "
        f"**{ok}/{len(results)} model(s) ok**",
        "",
        "| Model | Status | Load | Mean latency | Output tokens | RAM @peaksum | VRAM @peaksum | RAM + VRAM @peaksum | "
        f"Est. full run ({full_samples} samples) | Reason |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    total = 0.0
    for result in results:
        res, rows = result.resource, result.rows
        mean_ms = sum(r["latency_ms"] for r in rows) / len(rows) if rows else None
        tokens = "/".join(str(r["output_tokens"]) for r in rows) or UNDEFINED
        est = estimate_full_run_s(result, full_samples, warmup_samples)
        total += est or 0.0
        reason = (result.error or "; ".join(result.notes)).replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{result.spec.name}` | {result.status} | {_num(result.load_s, 1, ' s')} | "
            f"{_num(mean_ms, 0, ' ms')} | {tokens} | {_num(res.get('gen_ram_mb'), 0, ' MB')} | "
            f"{_num(res.get('gen_vram_mb'), 0, ' MB')} | {_num(res.get('gen_peak_mb'), 0, ' MB')} | "
            f"{_num(est / 60 if est is not None else None, 1, ' min')} | {reason} |"
        )
    lines += [
        "",
        f"**Estimated full run of the ok models: {total / 60:.0f} min** (+ process start-up per model; "
        "downloads not included). Estimate = load + (warm-up + samples) × mean probe latency; probe "
        "requests are cold, so it slightly over-estimates. Answers longer than in the probe take longer.",
        "",
        "Outputs of the probe samples: `per_sample/`. A model that is not `ok` will fail the full run "
        "the same way: fix it (install, download, memory) before launching `python run.py`.",
        "",
    ]
    path = directory / "probe.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
