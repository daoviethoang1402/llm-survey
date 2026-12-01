"""Answer-quality scoring — implements docs/METRIC.md. Imports nothing from the project.

Per sample (`score_record`): key points found, refusal, output language.
Over samples (`Aggregate`): micro averages — sum numerators, sum denominators, divide.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field

ALL = "all"

#: The exact sentence the system prompt asks for when the KB lacks the answer.
REFUSALS = {
    "en": "Sorry, I don't have that information.",
    "vi": "Xin lỗi, tôi không có thông tin này.",
}
#: Fixed list of accepted variants, identical for every model (docs/METRIC.md).
REFUSAL_VARIANTS = (
    *REFUSALS.values(),
    "I don't have that information",
    "I do not have that information",
    "I don't have information",
    "not in the knowledge base",
    "tôi không có thông tin",
    "không có thông tin này",
    "không có trong cơ sở kiến thức",
)

#: An output is Vietnamese when at least this share of its letters is Vietnamese-specific.
VI_LETTER_SHARE = 0.05


def normalize(text: str) -> str:
    """NFC → lowercase → every punctuation character becomes a space → collapse spaces.

    Tone marks are kept: `hóa` != `hoa`.
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


_REFUSAL_FORMS = tuple(dict.fromkeys(normalize(v) for v in REFUSAL_VARIANTS))


def is_refusal(output: str) -> bool:
    out = f" {normalize(output)} "
    return any(f" {form} " in out for form in _REFUSAL_FORMS)


def _vietnamese_letter(ch: str) -> bool:
    """ă â đ ê ô ơ ư and any vowel carrying a tone mark (any combining mark after NFD)."""
    if ch in "đĐ":
        return True
    return any(unicodedata.combining(part) for part in unicodedata.normalize("NFD", ch))


def detect_lang(output: str) -> str | None:
    """`vi` / `en` by the share of Vietnamese-specific letters; `None` if no letter."""
    letters = [ch for ch in unicodedata.normalize("NFC", output) if ch.isalpha()]
    if not letters:
        return None
    share = sum(_vietnamese_letter(ch) for ch in letters) / len(letters)
    return "vi" if share >= VI_LETTER_SHARE else "en"


def key_points_found(output: str, key_points: list[str]) -> list[str]:
    """Key points whose normalized form is a substring of the normalized output."""
    out = f" {normalize(output)} "
    return [kp for kp in key_points if f" {normalize(kp)} " in out]


@dataclass(frozen=True)
class Score:
    answerable: bool
    kp_total: int
    kp_found: int
    refusal: bool
    out_lang: str | None
    lang_match: bool


def score_record(record: dict, output: str) -> Score:
    answerable = bool(record["answer"].strip())
    key_points = list(record.get("key_points") or []) if answerable else []
    out_lang = detect_lang(output)
    return Score(
        answerable=answerable,
        kp_total=len(key_points),
        kp_found=len(key_points_found(output, key_points)),
        refusal=is_refusal(output),
        out_lang=out_lang,
        lang_match=out_lang == record["lang"],
    )


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear-interpolated percentile; `None` for an empty input."""
    items = sorted(values)
    if not items:
        return None
    position = fraction * (len(items) - 1)
    lower = int(position)
    upper = min(lower + 1, len(items) - 1)
    return items[lower] + (items[upper] - items[lower]) * (position - lower)


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


@dataclass
class Aggregate:
    """Raw counts over a set of scored rows, and the micro rates built from them."""

    samples: int = 0
    answerable: int = 0
    unanswerable: int = 0
    kp_total: int = 0
    kp_found: int = 0
    refused_unanswerable: int = 0
    refused_answerable: int = 0
    lang_matched: int = 0
    output_tokens: list[int] = field(default_factory=list)

    @classmethod
    def of(cls, rows: list[dict]) -> "Aggregate":
        agg = cls()
        for row in rows:
            agg.samples += 1
            if row["answerable"]:
                agg.answerable += 1
                agg.kp_total += row["kp_total"]
                agg.kp_found += row["kp_found"]
                agg.refused_answerable += row["refusal"]
            else:
                agg.unanswerable += 1
                agg.refused_unanswerable += row["refusal"]
            agg.lang_matched += row["lang_match"]
            if row.get("output_tokens") is not None:
                agg.output_tokens.append(row["output_tokens"])
        return agg

    @property
    def kp_recall(self) -> float | None:
        return _rate(self.kp_found, self.kp_total)

    @property
    def refusal_accuracy(self) -> float | None:
        return _rate(self.refused_unanswerable, self.unanswerable)

    @property
    def false_refusal_rate(self) -> float | None:
        return _rate(self.refused_answerable, self.answerable)

    @property
    def lang_match(self) -> float | None:
        return _rate(self.lang_matched, self.samples)

    @property
    def length_mean(self) -> float | None:
        return sum(self.output_tokens) / len(self.output_tokens) if self.output_tokens else None

    @property
    def length_p95(self) -> float | None:
        return percentile(self.output_tokens, 0.95)


def by_group(rows: list[dict]) -> dict[str, Aggregate]:
    """`all`, then `lang:<x>`, then `venue_type:<x>`."""
    groups: dict[str, list[dict]] = {ALL: list(rows)}
    for key in ("lang", "venue_type"):
        for value in sorted({row[key] for row in rows}):
            groups[f"{key}:{value}"] = [row for row in rows if row[key] == value]
    return {name: Aggregate.of(items) for name, items in groups.items()}
