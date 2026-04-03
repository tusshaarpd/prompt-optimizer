"""
Step 4 — Output Controller.

Determines the optimal output format and token budget for the LLM response
based on task type and requested verbosity level.

Produces an OutputConstraints object whose ``format_instruction`` is appended
to the optimized prompt before sending it to the downstream LLM.
"""
from __future__ import annotations

import logging

from prompt_optimizer.config import settings
from prompt_optimizer.models.schemas import (
    ClassificationResult,
    OutputConstraints,
    TaskType,
    VerbosityLevel,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------

# Maps TaskType → preferred response format label
_FORMAT_MAP: dict[TaskType, str] = {
    TaskType.INFORMATIONAL: "bullet",
    TaskType.CREATIVE: "paragraph",
    TaskType.TECHNICAL: "schema",
    TaskType.MULTI_STEP: "numbered_list",
    TaskType.AMBIGUOUS: "paragraph",
}

# Maps VerbosityLevel → max token budget for the LLM response
_TOKEN_BUDGET: dict[VerbosityLevel, int] = {
    VerbosityLevel.LOW: 200,
    VerbosityLevel.MEDIUM: 512,
    VerbosityLevel.HIGH: 1024,
}

# Human-readable format instructions appended to the optimized prompt
_FORMAT_PHRASES: dict[str, str] = {
    "bullet": "Respond using concise bullet points.",
    "paragraph": "Respond in concise paragraphs.",
    "schema": "Respond using structured schema, code blocks, or tables where applicable.",
    "numbered_list": "Respond as a numbered step-by-step list.",
}

# Verbosity modifiers
_VERBOSITY_PHRASES: dict[VerbosityLevel, str] = {
    VerbosityLevel.LOW: "Be extremely concise — omit all non-essential detail.",
    VerbosityLevel.MEDIUM: "Be balanced — informative but not verbose.",
    VerbosityLevel.HIGH: "Be thorough and detailed, but avoid repetition.",
}


# ---------------------------------------------------------------------------
# OutputController class
# ---------------------------------------------------------------------------


class OutputController:
    """
    Determines output format and token budget for the LLM response.

    Parameters
    ----------
    verbosity : Default verbosity level (overridable per call).
    """

    def __init__(self, verbosity: VerbosityLevel = settings.default_verbosity) -> None:
        self._default_verbosity = verbosity

    def build_constraints(
        self,
        classification: ClassificationResult,
        verbosity_override: VerbosityLevel | None = None,
    ) -> OutputConstraints:
        """
        Build :class:`OutputConstraints` for the given classification.

        Parameters
        ----------
        classification    : Output of :class:`TaskClassifier`.
        verbosity_override: If provided, overrides the instance default.

        Returns
        -------
        OutputConstraints with format, token budget, and instruction string.
        """
        verbosity = verbosity_override or self._default_verbosity
        fmt = _FORMAT_MAP[classification.task_type]
        max_tokens = _TOKEN_BUDGET[verbosity]
        instruction = self._build_format_instruction(fmt, verbosity, max_tokens)

        logger.debug(
            "Output constraints | format=%s | verbosity=%s | max_tokens=%d",
            fmt,
            verbosity.value,
            max_tokens,
        )

        return OutputConstraints(
            verbosity=verbosity,
            max_tokens=max_tokens,
            preferred_format=fmt,
            format_instruction=instruction,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_format_instruction(
        fmt: str,
        verbosity: VerbosityLevel,
        max_tokens: int,
    ) -> str:
        """
        Compose the instruction string that will be appended to the optimized prompt.
        """
        fmt_phrase = _FORMAT_PHRASES.get(fmt, "Respond clearly.")
        verbosity_phrase = _VERBOSITY_PHRASES[verbosity]
        return (
            f"\n\n---\n"
            f"Response instructions: {fmt_phrase} "
            f"{verbosity_phrase} "
            f"Limit your response to {max_tokens} tokens."
        )
