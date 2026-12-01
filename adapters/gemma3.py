"""Gemma 3 (gemma-3-4b-it, QAT Q4_0 GGUF).

Gemma has no system role: its chat template prepends the system message to the first
user turn, so the shared prompt works unchanged. Text-only use: the vision projector
(mmproj) is not loaded.
"""

from __future__ import annotations

from adapters.backends import ChatAdapter


class Gemma3Adapter(ChatAdapter):
    pass
