"""
Step 3 — Prompt Optimizer.

Two-phase optimization:
  Phase 1: Apply deterministic, rule-based local strategies (no LLM cost).
  Phase 2: One GPT-4o-mini call for structural / semantic compression.

The strategy pipeline selected depends on the CompressionMode:
  AGGRESSIVE → all 5 strategies
  MODERATE   → 4 strategies (skip convert_to_bullet_form)
  SAFE       → 2 strategies (filler removal + deduplication only)
"""
from __future__ import annotations

import json
import logging
from typing import Callable

from openai import OpenAI

from prompt_optimizer.config import settings
from prompt_optimizer.models.schemas import (
    ClassificationResult,
    CompressionMode,
    OptimizationResult,
    PromptAnalysis,
)
from prompt_optimizer.optimizer.strategies import (
    StrategyResult,
    compress_verbose_conditionals,
    convert_to_bullet_form,
    deduplicate_instructions,
    remove_filler_words,
    replace_repeated_phrases,
)
from prompt_optimizer.token_utils.counter import TokenCounter

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Strategy pipelines per compression mode
# ---------------------------------------------------------------------------

StrategyFn = Callable[[str], StrategyResult]

_PIPELINES: dict[CompressionMode, list[StrategyFn]] = {
    CompressionMode.AGGRESSIVE: [
        remove_filler_words,
        deduplicate_instructions,
        replace_repeated_phrases,
        compress_verbose_conditionals,
        convert_to_bullet_form,
    ],
    CompressionMode.MODERATE: [
        remove_filler_words,
        deduplicate_instructions,
        replace_repeated_phrases,
        compress_verbose_conditionals,
    ],
    CompressionMode.SAFE: [
        remove_filler_words,
        deduplicate_instructions,
    ],
}

# ---------------------------------------------------------------------------
# LLM compression system prompt builder
# ---------------------------------------------------------------------------

_INTENSITY_PHRASES: dict[CompressionMode, str] = {
    CompressionMode.AGGRESSIVE: (
        "Aggressively compress the prompt. Convert narrative prose to terse bullet "
        "points or schema form. Eliminate every non-essential word."
    ),
    CompressionMode.MODERATE: (
        "Moderately compress the prompt. Remove redundancy and restructure for "
        "clarity, but keep all explanatory detail."
    ),
    CompressionMode.SAFE: (
        "Apply minimal compression only. Preserve all detail, structure, and "
        "phrasing. Only fix clear redundancies."
    ),
}


def _build_llm_system_prompt(mode: CompressionMode, analysis: PromptAnalysis) -> str:
    intensity = _INTENSITY_PHRASES[mode]
    constraints_str = "\n".join(f"  - {c}" for c in analysis.constraints) or "  (none identified)"
    return (
        f"You are a prompt compression specialist.\n\n"
        f"Task: {intensity}\n\n"
        f"RULES — you must NEVER violate these:\n"
        f"1. Preserve intent exactly: {analysis.intent!r}\n"
        f"2. Preserve all constraints:\n{constraints_str}\n"
        f"3. Do not introduce new content or change factual accuracy.\n"
        f"4. Do not use obscure abbreviations unknown to the reader.\n\n"
        f"Respond ONLY with a valid JSON object — no markdown fences:\n"
        f'{{"optimized_prompt": "<compressed prompt>", "changes": ["<change 1>", ...]}}'
    )


def _parse_llm_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Optimizer received invalid JSON from LLM: {exc}\nRaw: {raw!r}"
        ) from exc


# ---------------------------------------------------------------------------
# Optimizer class
# ---------------------------------------------------------------------------


class PromptOptimizer:
    """
    Optimizes a prompt using a two-phase strategy:
      1. Deterministic local strategies (regex-based, no LLM calls).
      2. LLM-based semantic/structural compression (one GPT-4o-mini call).

    Parameters
    ----------
    client  : OpenAI client.
    counter : TokenCounter for tracking token counts.
    """

    def __init__(self, client: OpenAI, counter: TokenCounter) -> None:
        self._client = client
        self._counter = counter

    def optimize(
        self,
        analysis: PromptAnalysis,
        classification: ClassificationResult,
    ) -> OptimizationResult:
        """
        Run the full two-phase optimization pipeline.

        Parameters
        ----------
        analysis       : Output of :class:`PromptAnalyzer`.
        classification : Output of :class:`TaskClassifier`.

        Returns
        -------
        OptimizationResult with the compressed prompt and a full change log.
        """
        mode = classification.compression_mode
        logger.debug("Optimizing | mode=%s", mode.value)

        # ---- Phase 1: local strategies ----
        text = analysis.original_prompt
        all_changes: list[str] = []

        for strategy in _PIPELINES[mode]:
            result = strategy(text)
            if result.changes:
                all_changes.extend(result.changes)
            text = result.text

        logger.debug(
            "Phase 1 complete | local changes=%d | tokens: %d → %d",
            len(all_changes),
            analysis.token_count,
            self._counter.count(text),
        )

        # ---- Phase 2: LLM compression ----
        text, llm_changes = self._llm_compress(text, analysis, mode)
        all_changes.extend(llm_changes)

        optimized_token_count = self._counter.count(text)
        logger.debug(
            "Phase 2 complete | llm changes=%d | final tokens=%d",
            len(llm_changes),
            optimized_token_count,
        )

        return OptimizationResult(
            optimized_prompt=text,
            changes_made=all_changes,
            token_count=optimized_token_count,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _llm_compress(
        self,
        text: str,
        analysis: PromptAnalysis,
        mode: CompressionMode,
    ) -> tuple[str, list[str]]:
        """
        Single GPT-4o-mini call for higher-level structural compression.

        Returns (compressed_text, list_of_changes).
        Falls back to returning *text* unchanged if the LLM returns invalid JSON.
        """
        system = _build_llm_system_prompt(mode, analysis)

        try:
            response = self._client.chat.completions.create(
                model=settings.openai_model,
                temperature=settings.openai_temperature,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
            )
            raw = response.choices[0].message.content or "{}"
            data = _parse_llm_json(raw)
            compressed = data.get("optimized_prompt", text).strip()
            changes = data.get("changes", [])

            if not compressed:
                logger.warning("LLM returned empty optimized_prompt — keeping phase-1 result")
                return text, []

            return compressed, [f"LLM: {c}" for c in changes]

        except (ValueError, Exception) as exc:
            logger.warning("LLM compression failed (%s) — keeping phase-1 result", exc)
            return text, []
