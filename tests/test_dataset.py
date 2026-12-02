"""The committed manifest passes data/validate_dataset.py without errors."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data"))
import validate_dataset  # noqa: E402


class DatasetTest(unittest.TestCase):
    def test_manifest_is_valid(self) -> None:
        errors, _warnings, records = validate_dataset.validate(ROOT / "data" / "manifest.jsonl", 2048)
        self.assertEqual(errors, [])
        self.assertTrue(records)


if __name__ == "__main__":
    unittest.main()
