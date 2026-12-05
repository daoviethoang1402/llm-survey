"""Harness tests on the control adapters (no real model, no GPU), plus the report and CLI."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from harness import cli, probe, report
from harness.prompt import build_messages
from harness.runner import STATUS_LOAD_FAILED, STATUS_OK, ModelSpec, RunContext, load_manifest, run_model
from scoring import REFUSALS, Aggregate
from tests import controls

controls.register()

ROOT = Path(__file__).resolve().parent.parent
RECORDS = load_manifest(ROOT / "datasets" / "dstc9+utd+ca400" / "manifest.jsonl")


def spec(adapter: str, **config) -> ModelSpec:
    return ModelSpec(name=adapter, adapter=adapter, backend="llama.cpp", precision="gguf-q4_k_m",
                     config={"adapter": adapter, "provider": "cpu", **config})


class ControlTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ctx = RunContext(records=RECORDS, warmup_samples=2)
        cls.results = {name: run_model(spec(name), ctx) for name in controls.CONTROLS}

    def test_oracle_is_perfect(self) -> None:
        result = self.results["oracle"]
        self.assertEqual(result.status, STATUS_OK)
        agg = Aggregate.of(result.rows)
        self.assertEqual(agg.samples, len(RECORDS))
        self.assertEqual((agg.kp_recall, agg.refusal_accuracy, agg.false_refusal_rate, agg.lang_match),
                         (1.0, 1.0, 0.0, 1.0))

    def test_dummy_scores_zero(self) -> None:
        agg = Aggregate.of(self.results["dummy"].rows)
        self.assertEqual((agg.kp_recall, agg.refusal_accuracy, agg.lang_match), (0.0, 0.0, 0.0))

    def test_resource_fields(self) -> None:
        res = self.results["oracle"].resource
        for key in ("precision", "latency_p50_ms", "latency_p95_ms", "ttft_p50_ms", "throughput_tok_s",
                    "gen_ram_mb", "gen_vram_mb", "gen_peak_mb", "peak_rss_mb", "peak_vram_mb", "model_size_mb"):
            self.assertIn(key, res)
        self.assertEqual(res["precision"], "gguf-q4_k_m")
        # cpu provider: no VRAM, the total is RAM alone, and both phases were sampled
        self.assertEqual(res["gen_vram_mb"], 0.0)
        self.assertEqual(res["gen_peak_mb"], res["gen_ram_mb"])
        # peakself RAM (VmHWM, whole run) can never be below RAM at the generation peak
        self.assertGreaterEqual(res["peak_rss_mb"], res["gen_ram_mb"])

    def test_report_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report.write_all(list(self.results.values()), {"timestamp": "t", "samples": len(RECORDS)}, out)
            for name in ("summary.md", "quality.csv", "resource.csv", "fingerprint.json",
                         "per_sample/oracle.jsonl"):
                self.assertTrue((out / name).is_file(), name)
            with (out / "quality.csv").open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            groups = {row["group"] for row in rows if row["model"] == "oracle"}
            self.assertEqual(groups, {"all", "lang:en", "lang:vi", "venue_type:hotel",
                                      "venue_type:restaurant", "venue_type:school"})


class ProbeTest(unittest.TestCase):
    def test_probe_picks_one_sample_per_language(self) -> None:
        picked = cli.probe_records(RECORDS)
        self.assertEqual([r["lang"] for r in picked], ["en", "vi"])
        self.assertEqual(picked[0]["id"], RECORDS[0]["id"])

    def test_probe_report_and_estimate(self) -> None:
        ctx = RunContext(records=cli.probe_records(RECORDS))
        ok = run_model(spec("oracle"), ctx)
        self.assertIsNotNone(ok.load_s)
        mean_s = sum(r["latency_ms"] for r in ok.rows) / len(ok.rows) / 1000
        est = report.estimate_full_run_s(ok, full_samples=90, warmup_samples=3)
        self.assertAlmostEqual(est, ok.load_s + 93 * mean_s)
        failed = run_model(ModelSpec(name="x", adapter="qwen2.5", backend="llama.cpp", precision="gguf-q4_k_m",
                                     config={"adapter": "qwen2.5", "backend": "llama.cpp", "provider": "cpu",
                                             "path": "models/does-not-exist.gguf"}), ctx)
        self.assertIsNone(report.estimate_full_run_s(failed, 90, 3))
        with tempfile.TemporaryDirectory() as tmp:
            path = report.write_probe([ok, failed], {"timestamp": "t", "samples": 2}, Path(tmp), 90, 3)
            text = path.read_text(encoding="utf-8")
            self.assertIn("1/2 model(s) ok", text)
            self.assertIn("`x`", text)
            self.assertTrue((Path(tmp) / "per_sample" / "oracle.jsonl").is_file())


class FailureTest(unittest.TestCase):
    def test_missing_weights_is_load_failed(self) -> None:
        result = run_model(ModelSpec(name="x", adapter="qwen2.5", backend="llama.cpp", precision="gguf-q4_k_m",
                                     config={"adapter": "qwen2.5", "backend": "llama.cpp", "provider": "cpu",
                                             "path": "models/does-not-exist.gguf"}),
                           RunContext(records=RECORDS[:1]))
        # llama-cpp-python missing → unavailable; installed → FileNotFoundError → load_failed
        self.assertIn(result.status, (STATUS_LOAD_FAILED, "unavailable"))
        self.assertFalse(result.rows)


class PromptTest(unittest.TestCase):
    def test_prompt_carries_context_question_and_refusal(self) -> None:
        for record in (RECORDS[0], next(r for r in RECORDS if r["lang"] == "vi")):
            system, user = build_messages(record)
            self.assertIn(record["context"], system["content"])
            self.assertIn(REFUSALS[record["lang"]], system["content"])
            self.assertEqual(user["content"], record["question"])


class CliTest(unittest.TestCase):
    def test_list(self) -> None:
        self.assertEqual(cli.main(["--list"]), 0)


if __name__ == "__main__":
    unittest.main()


class MemorySamplerTest(unittest.TestCase):
    """Peak of the sum, per phase: RAM and VRAM come from the same poll."""

    def run_polls(self, polls: list[tuple[str, float, float]]) -> probe.MemorySampler:
        sampler = probe.MemorySampler(gpu=True)
        for phase, ram, vram in polls:
            sampler.phase = phase
            sampler._vram = lambda vram=vram: (vram, "per_process")
            original = probe.current_rss_mb
            probe.current_rss_mb = lambda ram=ram: ram
            try:
                sampler.sample()
            finally:
                probe.current_rss_mb = original
        return sampler

    def test_peak_of_sum_not_sum_of_peaks(self) -> None:
        sampler = self.run_polls([
            ("load", 4500.0, 1000.0), ("load", 4500.0, 4000.0),  # end of loading: two copies
            ("gen", 500.0, 4500.0), ("gen", 600.0, 4300.0),       # generating: host copy freed
        ])
        gen, load = sampler.peak("gen"), sampler.peak("load")
        self.assertEqual((gen.ram_mb, gen.vram_mb, gen.total_mb), (500.0, 4500.0, 5000.0))
        self.assertEqual(load.total_mb, 8500.0)
        self.assertEqual(sampler.peak_vram_mb, 4500.0)
        self.assertEqual(sampler.method, "per_process")

    def test_unknown_phase(self) -> None:
        with self.assertRaises(ValueError):
            probe.MemorySampler(gpu=False).set_phase("decode")
