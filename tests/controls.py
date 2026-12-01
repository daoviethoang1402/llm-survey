"""Control adapters for the tests — fake models that check the harness, not models.

- `oracle`: returns the reference answer, or the exact refusal sentence for an
  unanswerable sample → every quality rate is perfect.
- `dummy`: returns "" → no key point, no refusal, no language.

`register()` adds them to `adapters.FACTORIES` for the test run only.
"""

from __future__ import annotations

import adapters
from adapters.base import Generation
from scoring import REFUSALS


class OracleAdapter:
    needs_ground_truth = True

    def load(self, config: dict) -> None:
        self.references = config["references"]

    def _answer(self, messages: list[dict]) -> str:
        record = self.references[tuple(m["content"] for m in messages)]
        return record["answer"] or REFUSALS[record["lang"]]

    def generate(self, messages: list[dict], max_new_tokens: int) -> Generation:
        text = self._answer(messages)
        return Generation(text=text, prompt_tokens=100, output_tokens=len(text.split()), ttft_ms=1.0)

    def weights_mb(self) -> float:
        return 0.0

    def close(self) -> None:
        pass


class DummyAdapter(OracleAdapter):
    def _answer(self, messages: list[dict]) -> str:
        return ""


CONTROLS = {"oracle": OracleAdapter, "dummy": DummyAdapter}


def register() -> None:
    adapters.FACTORIES.update(CONTROLS)
