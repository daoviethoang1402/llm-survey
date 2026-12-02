"""Qwen3 (Qwen3-1.7B, Qwen3-4B) — hybrid thinking model, run in non-thinking mode.

- transformers: the chat template takes `enable_thinking=False`, which pre-fills an
  empty `<think></think>` block.
- llama.cpp: its chat formatter takes no template arguments, so the documented soft
  switch `/no_think` is appended to the user turn instead; the model then prints an
  empty `<think></think>` block itself (a few extra output tokens).
`postprocess` removes the reasoning block in both cases, so it is never scored.
"""

from __future__ import annotations

import re

from adapters.backends import ChatAdapter

_THINK = re.compile(r"<think>.*?</think>", re.S)


class Qwen3Adapter(ChatAdapter):
    chat_template_kwargs = {"enable_thinking": False}

    def prepare(self, messages: list[dict]) -> list[dict]:
        if self.backend_name != "llama.cpp":
            return messages
        *head, last = messages
        return [*head, {**last, "content": f"{last['content']} /no_think"}]

    def postprocess(self, text: str) -> str:
        text = _THINK.sub("", text)
        return text.split("</think>")[-1].strip()  # a block cut by max_new_tokens
