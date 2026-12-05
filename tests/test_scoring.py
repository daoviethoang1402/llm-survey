"""Scoring functions (docs/METRIC.md)."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import scoring
from scoring import Aggregate, by_group, detect_lang, is_refusal, key_points_found, normalize, score_record


class NormalizeTest(unittest.TestCase):
    def test_keeps_tone_marks_and_drops_punctuation(self) -> None:
        self.assertEqual(normalize("Hóa đơn: 3:00 PM!"), "hóa đơn 3 00 pm")
        self.assertNotEqual(normalize("hóa"), normalize("hoa"))

    def test_nfc(self) -> None:
        decomposed = "hóa"  # o + combining acute
        self.assertEqual(normalize(decomposed), normalize("hóa"))


class KeyPointTest(unittest.TestCase):
    def test_verbatim_after_normalization(self) -> None:
        self.assertEqual(key_points_found("Check-in starts at 3:00 pm.", ["3:00 PM"]), ["3:00 PM"])

    def test_paraphrase_is_not_credited(self) -> None:
        self.assertEqual(key_points_found("Check-in starts at 3 in the afternoon.", ["3:00 PM"]), [])

    def test_whole_tokens_only(self) -> None:
        self.assertEqual(key_points_found("Room 180 is upstairs", ["18"]), [])


class RefusalTest(unittest.TestCase):
    def test_exact_sentences(self) -> None:
        for sentence in scoring.REFUSALS.values():
            self.assertTrue(is_refusal(sentence))

    def test_variant_and_curly_apostrophe(self) -> None:
        self.assertTrue(is_refusal("Sorry, I don’t have that information about the spa."))

    def test_answer_is_not_refusal(self) -> None:
        self.assertFalse(is_refusal("Check-in starts at 3:00 PM."))


class LanguageTest(unittest.TestCase):
    def test_vietnamese(self) -> None:
        self.assertEqual(detect_lang("Nhà hàng Larkspur Restaurant and Bar ở tầng trệt."), "vi")

    def test_english_with_names(self) -> None:
        self.assertEqual(detect_lang("Larkspur Restaurant and Bar is on the ground floor."), "en")

    def test_no_letters(self) -> None:
        self.assertIsNone(detect_lang("  42 !"))


class AggregateTest(unittest.TestCase):
    def test_micro_average(self) -> None:
        rows = []
        for record, output in (
            ({"lang": "en", "answer": "a", "key_points": ["x", "y", "z"]}, "x y"),   # 2/3
            ({"lang": "en", "answer": "a", "key_points": ["w"]}, "nothing"),          # 0/1
            ({"lang": "en", "answer": ""}, scoring.REFUSALS["en"]),                   # refused
        ):
            score = score_record(record, output)
            rows.append({**vars(score), "lang": "en", "venue_type": "hotel", "output_tokens": 3})
        agg = Aggregate.of(rows)
        self.assertEqual((agg.kp_found, agg.kp_total), (2, 4))
        self.assertAlmostEqual(agg.kp_recall, 0.5)          # micro, not mean of 2/3 and 0
        self.assertEqual((agg.refusal_accuracy, agg.false_refusal_rate), (1.0, 0.0))
        self.assertEqual(set(by_group(rows)), {"all", "lang:en", "venue_type:hotel"})

    def test_undefined_rate_is_none(self) -> None:
        self.assertIsNone(Aggregate().kp_recall)


class LeafTest(unittest.TestCase):
    def test_scoring_imports_nothing_from_the_project(self) -> None:
        tree = ast.parse(Path(scoring.__file__).read_text(encoding="utf-8"))
        project = {"adapters", "harness", "tests", "data", "datasets"}
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                self.assertNotIn(name.split(".")[0], project)


if __name__ == "__main__":
    unittest.main()
