"""Dataset check run before any model is loaded (`python run.py --manifest M --check_data` runs it alone).

It applies to any dataset in the harness format (docs/DATASET.md), not only the shipped one. Two levels:

- **errors** stop the run: anything that would crash a model mid-run or make a number wrong
  (schema, field order, duplicate id, unknown `lang` / `venue_type`, empty context or question,
  a context too long for the prompt).
- **notes** are printed and the run goes on: things a reviewer should look at
  (group sizes, answerable samples without `key_points`, key points not found in the answer).

Manifest record, one JSON object per line. The required fields come first, in this order;
the optional ones follow.

    required  id · lang · venue_type · context · question · answer
    optional  key_points · source · annotation_status
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_FIELDS = ["id", "lang", "venue_type", "context", "question", "answer"]
OPTIONAL_FIELDS = ["key_points", "source", "annotation_status"]
LANGS = {"en", "vi"}
#: `public`: public benchmarks that are not about a venue (e.g. Wikipedia reading)
VENUE_TYPES = {"restaurant", "hotel", "school", "public"}
STATUSES = {"reviewed", "pending"}
#: a context longer than this (estimated) is an error; the prompt adds ~300 tokens and n_ctx is 4096
MAX_CONTEXT_TOKENS = 2048
#: conservative characters per token for en/vi (no tokenizer needed)
CHARS_PER_TOKEN = 3.0
#: at most this many errors / notes are printed
MAX_PRINTED = 30


@dataclass
class DatasetCheck:
    records: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self, manifest: Path) -> str:
        if self.errors:
            lines = [f"Dataset check FAILED ({manifest}): {len(self.errors)} error(s)"]
            lines += [f"  - {error}" for error in self.errors[:MAX_PRINTED]]
            if len(self.errors) > MAX_PRINTED:
                lines.append(f"  ... and {len(self.errors) - MAX_PRINTED} more")
        else:
            unanswerable = sum(1 for record in self.records if not record["answer"].strip())
            lines = [f"Dataset check passed ({manifest}): {len(self.records)} samples, "
                     f"{unanswerable} unanswerable"]
        lines += [f"  note: {note}" for note in self.notes[:MAX_PRINTED]]
        if len(self.notes) > MAX_PRINTED:
            lines.append(f"  ... and {len(self.notes) - MAX_PRINTED} more note(s)")
        return "\n".join(lines)


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def check_record(record: dict) -> list[str]:
    """Errors of one record."""
    if not isinstance(record, dict):
        return ["not a JSON object"]
    missing = [name for name in REQUIRED_FIELDS if name not in record]
    if missing:
        return [f"missing field(s) {missing}"]
    errors = []
    keys = list(record)
    unknown = [key for key in keys if key not in REQUIRED_FIELDS + OPTIONAL_FIELDS]
    if unknown:
        errors.append(f"unknown field(s) {unknown}")
    if keys[: len(REQUIRED_FIELDS)] != REQUIRED_FIELDS:
        errors.append(f"required fields must come first, in order {REQUIRED_FIELDS}")
    not_str = [name for name in REQUIRED_FIELDS if not isinstance(record[name], str)]
    if not_str:
        return errors + [f"field(s) must be strings: {not_str}"]
    if not record["id"]:
        errors.append("`id` must be a non-empty string")
    if record["lang"] not in LANGS:
        errors.append(f"`lang` must be one of {sorted(LANGS)}")
    if record["venue_type"] not in VENUE_TYPES:
        errors.append(f"`venue_type` must be one of {sorted(VENUE_TYPES)}")
    for name in ("context", "question"):
        if not record[name].strip():
            errors.append(f"`{name}` is empty")
    tokens = estimate_tokens(record["context"])
    if tokens > MAX_CONTEXT_TOKENS:
        errors.append(f"`context` ~{tokens} tokens > {MAX_CONTEXT_TOKENS}")
    key_points = record.get("key_points")
    if key_points is not None and not (
        isinstance(key_points, list) and all(isinstance(item, str) and item.strip() for item in key_points)
    ):
        errors.append("`key_points` must be a list of non-empty strings")
    status = record.get("annotation_status")
    if status is not None and status not in STATUSES:
        errors.append(f"`annotation_status` must be one of {sorted(STATUSES)}")
    return errors


def record_notes(record: dict) -> list[str]:
    """Reviewer notes of one valid record."""
    answerable = bool(record["answer"].strip())
    key_points = record.get("key_points") or []
    if answerable and not key_points:
        return ["answerable sample without `key_points` (key-point recall skips it)"]
    if not answerable and key_points:
        return ["unanswerable sample (empty `answer`) has `key_points`"]
    missing = [item for item in key_points if item.casefold() not in record["answer"].casefold()]
    if missing:
        return [f"`key_points` not found in `answer`: {missing}"]
    return []


def _summary_notes(records: list[dict]) -> list[str]:
    groups = Counter((record["venue_type"], record["lang"]) for record in records)
    unanswerable = Counter(record["lang"] for record in records if not record["answer"].strip())
    pending = sum(1 for record in records if record.get("annotation_status") != "reviewed")
    notes = ["samples per group: " + ", ".join(
        f"{venue}/{lang} {count}" for (venue, lang), count in sorted(groups.items()))]
    notes.append("unanswerable: " + ", ".join(f"{lang} {unanswerable[lang]}" for lang in sorted(LANGS)))
    if pending:
        notes.append(f"{pending} sample(s) not `reviewed`: results are preliminary")
    return notes


def _load_records(manifest: Path, errors: list[str]) -> list:
    records = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            errors.append(f"manifest line {number}: invalid JSON ({error.msg})")
    return records


def check(manifest: Path) -> DatasetCheck:
    """Check a manifest in the harness format."""
    result = DatasetCheck()
    manifest = Path(manifest)
    if not manifest.is_file():
        result.errors.append(f"{manifest}: file not found")
        return result

    records = _load_records(manifest, result.errors)
    if not records and not result.errors:
        result.errors.append("manifest holds no sample")
    ids = Counter(record.get("id") for record in records if isinstance(record, dict))
    result.errors += [f"{sample}: duplicate id ({count}×)" for sample, count in ids.items()
                      if count > 1 and isinstance(sample, str)]
    notes = []
    for index, record in enumerate(records, 1):
        label = record.get("id") if isinstance(record, dict) and record.get("id") else f"record {index}"
        errors = check_record(record)
        result.errors += [f"{label}: {error}" for error in errors]
        if not errors:
            notes += [f"{label}: {note}" for note in record_notes(record)]

    result.records = records
    if not result.errors:
        result.notes = _summary_notes(records) + notes
    return result
