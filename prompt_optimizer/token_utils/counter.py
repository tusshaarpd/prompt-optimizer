"""
Thin tiktoken wrapper for counting tokens and computing reduction percentages.
"""
from __future__ import annotations

import tiktoken


class TokenCounter:
    """
    Wraps tiktoken to provide token counting for plain strings and
    OpenAI-style message lists.

    Parameters
    ----------
    encoding_name : str
        tiktoken encoding to use. Defaults to 'cl100k_base' (GPT-4 / GPT-3.5).
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._enc = tiktoken.get_encoding(encoding_name)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def count(self, text: str) -> int:
        """Return the token count of *text*."""
        return len(self._enc.encode(text))

    def count_messages(self, messages: list[dict]) -> int:
        """
        Count tokens for a full OpenAI messages list, including per-message
        overhead (4 tokens per message + 2 tokens reply priming).

        Matches the approach documented in OpenAI's tiktoken cookbook.
        """
        total = 0
        for msg in messages:
            total += 4  # per-message overhead
            for value in msg.values():
                total += self.count(str(value))
        total += 2  # reply priming tokens
        return total

    def reduction_pct(self, original: int, optimized: int) -> float:
        """
        Return the percentage of tokens saved, clamped to [0.0, 100.0].

        Example: original=100, optimized=60 → 40.0
        """
        if original == 0:
            return 0.0
        raw = (1.0 - optimized / original) * 100.0
        return round(max(0.0, min(100.0, raw)), 2)
