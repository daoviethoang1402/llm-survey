"""Dataset check (`harness/dataset.py`): the shipped manifest passes, broken ones fail."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from harness import cli, dataset

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "datasets" / "dstc9+utd+ca400" / "manifest.jsonl"

GOOD = {"id": "v-en-001", "lang": "en", "venue_type": "hotel", "context": "Check-in from 3 PM.",
        "question": "When is check-in?", "answer": "From 3 PM.", "key_points": ["3 PM"]}


def _check(*records) -> dataset.DatasetCheck:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "manifest.jsonl"
        path.write_text("\n".join(json.dumps(r) if isinstance(r, dict) else r for r in records),
                        encoding="utf-8")
        return dataset.check(path)


class DatasetCheckTest(unittest.TestCase):
    def test_shipped_manifest_is_valid(self) -> None:
        checked = dataset.check(MANIFEST)
        self.assertEqual(checked.errors, [])
        self.assertTrue(checked.records)

    def test_good_record(self) -> None:
        checked = _check(GOOD)
        self.assertTrue(checked.ok)
        self.assertFalse([note for note in checked.notes if note.startswith("v-en-001")])

    def test_errors(self) -> None:
        cases = {
            "missing field": {k: v for k, v in GOOD.items() if k != "answer"},
            "order": dict(reversed(list(GOOD.items()))),
            "unknown field": {**GOOD, "extra": 1},
            "lang": {**GOOD, "lang": "fr"},
            "venue_type": {**GOOD, "venue_type": "museum"},
            "empty question": {**GOOD, "question": " "},
            "long context": {**GOOD, "context": "x" * 10_000},
            "key_points type": {**GOOD, "key_points": "3 PM"},
            "status": {**GOOD, "annotation_status": "done"},
        }
        for name, record in cases.items():
            with self.subTest(name):
                self.assertFalse(_check(record).ok)
        self.assertFalse(_check(GOOD, GOOD).ok)            # duplicate id
        self.assertFalse(_check("{not json").ok)
        self.assertFalse(dataset.check(Path("/nonexistent/manifest.jsonl")).ok)

    def test_notes_do_not_fail(self) -> None:
        checked = _check({**GOOD, "key_points": ["5 PM"]}, {**GOOD, "id": "v-en-002", "answer": ""})
        self.assertTrue(checked.ok)
        self.assertTrue(any("not found in `answer`" in note for note in checked.notes))
        self.assertTrue(any("unanswerable sample" in note for note in checked.notes))


class BenchmarkManifestTest(unittest.TestCase):
    """Every built manifest under datasets/ passes the check, and gold answers score perfectly."""

    def test_built_manifests(self) -> None:
        from scoring import REFUSALS, score_record

        manifests = sorted((ROOT / "datasets").glob("*/manifest.jsonl"))
        for manifest in manifests:
            with self.subTest(manifest.parent.name):
                checked = dataset.check(manifest)
                self.assertEqual(checked.errors, [])
                for record in checked.records:
                    score = score_record(record, record["answer"] or REFUSALS[record["lang"]])
                    self.assertEqual(score.kp_found, score.kp_total, record["id"])
                    self.assertEqual(score.refusal, not score.answerable, record["id"])


class CliManifestTest(unittest.TestCase):
    def test_manifest_required(self) -> None:
        with self.assertRaises(SystemExit):
            cli.main([])

    def test_check_data(self) -> None:
        self.assertEqual(cli.main(["--manifest", str(MANIFEST), "--check_data"]), 0)


if __name__ == "__main__":
    unittest.main()
