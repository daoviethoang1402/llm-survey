"""Command-line entry of the survey harness.

    python run.py --manifest M                 # run every model of the registry on dataset M
    python run.py --manifest M --model a b     # run only these models
    python run.py --list                       # list the models (needs no manifest)
    python run.py --manifest M --limit 5       # smoke test on the first 5 samples
    python run.py --manifest M --probe         # can every model run here? 1 en + 1 vi sample each
    python run.py --manifest M --check_data    # only check the dataset, run no model
    python run.py --manifest M --warmup false --output report-x/

`--manifest` is required (except with `--list`). The dataset is checked before any model is
loaded (`harness/dataset.py`); an error stops the run. Model parameters are never CLI flags:
they all live in `registry.yaml`.
"""

from __future__ import annotations

import argparse
import hashlib
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

from cuda_env import ensure_process_env
from harness import dataset, probe, report
from harness.registry import Registry, load
from harness.runner import ROOT, STATUS_OK, STATUS_RUN_FAILED, ModelResult, RunContext, load_manifest, run_model

PROBE_OUTPUT = ROOT / "report-probe"

DEFAULTS = {
    "registry": ROOT / "registry.yaml",
    "output": ROOT / "report",
}


def _bool(text: str) -> bool:
    value = text.strip().lower()
    if value in ("true", "yes", "1"):
        return True
    if value in ("false", "no", "0"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {text!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Benchmark local LLMs on the bilingual venue-QA dataset.",
        epilog="Without --model every model of the registry is run.",
    )
    parser.add_argument("--model", nargs="*", metavar="NAME", help="run only these models (see --list)")
    parser.add_argument("--list", action="store_true", help="list the models of the registry and exit")
    parser.add_argument("--check_data", action="store_true",
                        help="check --manifest (schema, values, context length) and exit; "
                             "every run does this check first")
    parser.add_argument("--warmup", type=_bool, default=True, metavar="true|false",
                        help="run the first `run.warmup_samples` samples once before measuring (default: true)")
    parser.add_argument("--limit", type=int, metavar="N", help="use only the first N samples (smoke test)")
    parser.add_argument("--probe", action="store_true",
                        help="check that every model loads and answers here: one shot on the first en and "
                             "first vi sample, no warm-up; writes probe.md with the estimated full-run time "
                             "(default output: report-probe/)")
    parser.add_argument("--registry", type=Path, default=DEFAULTS["registry"], help="model registry")
    parser.add_argument("--manifest", type=Path,
                        help="dataset manifest (format: docs/DATASET.md), required except with --list")
    parser.add_argument("--output", type=Path, default=DEFAULTS["output"], help="report directory (default: report/)")
    parser.add_argument("--threads", type=int, help="override `run.num_threads`")
    # internal: run exactly one model in this process and pickle the result
    parser.add_argument("--single", help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    return parser


def probe_records(records: list[dict]) -> list[dict]:
    """The first sample of each language: one shot per language covers both system prompts."""
    picked: dict[str, dict] = {}
    for record in records:
        picked.setdefault(record["lang"], record)
    return list(picked.values())


def build_context(reg: Registry, args) -> RunContext:
    records = load_manifest(args.manifest)
    if args.limit:
        records = records[: args.limit]
    if args.probe:
        records = probe_records(records)
    return RunContext(
        records=records,
        warmup_samples=reg.warmup_samples if args.warmup and not args.probe else 0,
        max_new_tokens=reg.max_new_tokens,
        num_threads=args.threads or reg.num_threads,
    )


def list_models(reg: Registry) -> None:
    print(f"{'model':26}{'adapter':11}{'backend':14}{'precision':13}path")
    for spec in reg.specs:
        print(f"{spec.name:26}{spec.adapter:11}{spec.backend:14}{spec.precision:13}{spec.config.get('path', '')}")
    print(f"\n{len(reg.specs)} model(s) in {reg.path.name}")


def _child_command(name: str, out: Path, args) -> list[str]:
    command = [
        sys.executable, "-m", "harness.cli", "--single", name, "--out", str(out),
        "--registry", str(args.registry), "--manifest", str(args.manifest),
        "--output", str(args.output), "--warmup", str(args.warmup).lower(),
    ]
    if args.threads:
        command += ["--threads", str(args.threads)]
    if args.limit:
        command += ["--limit", str(args.limit)]
    if args.probe:
        command += ["--probe"]
    return command


def run_isolated(reg: Registry, args) -> list[ModelResult]:
    """Run each model in its own process: VmHWM only grows, and VRAM must not be shared."""
    results = []
    for index, spec in enumerate(reg.specs, 1):
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as handle:
            out = Path(handle.name)
        print(f"[{index}/{len(reg.specs)}] {spec.name}: running in a separate process ...", flush=True)
        completed = subprocess.run(_child_command(spec.name, out, args), cwd=ROOT)
        if completed.returncode == 0 and out.is_file() and out.stat().st_size:
            result = pickle.loads(out.read_bytes())
        else:
            result = ModelResult(spec=spec, status=STATUS_RUN_FAILED,
                                 error=f"worker process exited with code {completed.returncode}")
        out.unlink(missing_ok=True)
        if result.status != STATUS_OK:
            print(f"[{index}/{len(reg.specs)}] {spec.name}: {result.status} — {result.error} "
                  "(skipping to the next model)", flush=True)
        results.append(result)
    return results


def _sha16(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        ensure_process_env(["-m", "harness.cli"])  # before any CUDA library is loaded
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.model is not None and not args.model:
        parser.error("--model needs at least one model name (use --list to see them)")
    if args.manifest is None and not args.list:
        parser.error("--manifest is required (e.g. --manifest data/manifest.jsonl)")
    if args.probe and args.output == DEFAULTS["output"]:
        args.output = PROBE_OUTPUT

    if args.check_data:
        checked = dataset.check(args.manifest)
        print(checked.render(args.manifest))
        return 0 if checked.ok else 1

    registry = load(args.registry, only=args.model or ([args.single] if args.single else None))
    if args.list:
        list_models(registry)
        return 0
    if args.single:
        if not args.out:
            raise SystemExit("--single needs --out")
        result = run_model(registry.by_name(args.single), build_context(registry, args))
        Path(args.out).write_bytes(pickle.dumps(result))
        return 0

    checked = dataset.check(args.manifest)
    print(checked.render(args.manifest), flush=True)
    if not checked.ok:
        print("Fix the dataset (or pass another --manifest) before running models.", file=sys.stderr)
        return 1

    context = build_context(registry, args)
    results = run_isolated(registry, args)
    fingerprint = probe.fingerprint(context.num_threads, extra={
        "models": [spec.name for spec in registry.specs],
        "warmup_samples": context.warmup_samples,
        "max_new_tokens": context.max_new_tokens,
        "samples": len(context.records),
        "manifest": str(args.manifest),
        "manifest_sha256_16": _sha16(args.manifest),
        "registry_sha256_16": _sha16(args.registry),
    })
    if args.probe:
        full = len(load_manifest(args.manifest)[: args.limit] if args.limit else load_manifest(args.manifest))
        summary = report.write_probe(results, fingerprint, args.output,
                                     full_samples=full, warmup_samples=registry.warmup_samples)
    else:
        summary = report.write_all(results, fingerprint, args.output)
    print(f"\n{'model':26}{'status':14}detail")
    for result in results:
        print(f"{result.spec.name:26}{result.status:14}{result.error or ''}")
    if args.probe:
        print("\n" + summary.read_text(encoding="utf-8"))
    print(f"-> {summary}")
    if all(result.status != STATUS_OK for result in results):
        print("No model could be measured.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
