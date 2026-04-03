"""
Step 5 — Semantic Validator.

Compares the original prompt with the optimized prompt and verifies that:
  - The core intent is preserved.
  - All constraints are preserved.
  - The semantic similarity score meets the configured threshold.

Makes one GPT-4o-mini call at temperature=0 (deterministic judgement).
"""
from __future__ import annotations

import json
import logging

from openai import OpenAI

from prompt_optimizer.config import settings
from prompt_optimizer.models.schemas import (
    OptimizationResult,
    PromptAnalysis,
    ValidationResult,
)

logger = logging.getLogger(__name__)


def _build_system_prompt(analysis: PromptAnalysis) -> str:
    constraints_str = (
        "\n".join(f"  - {c}" for c in analysis.constraints)
        or "  (none identified)"
    )
    return (
        "You are a semantic equivalence judge for prompts.\n\n"
        f"Expected intent: {analysis.intent!r}\n"
        f"Required constraints that must be present:\n{constraints_str}\n\n"
        "Compare the ORIGINAL prompt against the OPTIMIZED prompt and evaluate whether "
        "the optimized version preserves all meaning and constraints.\n\n"
        "Respond ONLY with a valid JSON object — no markdown fences:\n"
        "{\n"
        '  "intent_preserved": true or false,\n'
        '  "constraints_preserved": true or false,\n'
        '  "similarity_score": <float 0.0–1.0>,\n'
        '  "warnings": ["<warning if any>", ...]\n'
        "}\n\n"
        "similarity_score scale:\n"
        "  1.0 = identical meaning\n"
        "  0.8 = minor wording differences, same intent\n"
        "  0.5 = partial meaning preserved\n"
        "  0.0 = completely different meaning"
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
            f"Validator received invalid JSON from LLM: {exc}\nRaw: {raw!r}"
        ) from exc


class SemanticValidator:
    """
    Validates that the optimized prompt preserves the original's intent
    and constraints.

    Parameters
    ----------
    client : OpenAI client instance.
    """

    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def validate(
        self,
        analysis: PromptAnalysis,
        optimization: OptimizationResult,
    ) -> ValidationResult:
        """
        Compare *analysis.original_prompt* against *optimization.optimized_prompt*.

        Returns
        -------
        ValidationResult with:
          - is_valid       : True if intent + constraints preserved AND similarity ≥ threshold.
          - recommendation : "accept" | "review" | "reject"
        """
        logger.debug("Validating optimized prompt")

        system = _build_system_prompt(analysis)
        user_payload = (
            f"ORIGINAL:\n{analysis.original_prompt}\n\n"
            f"OPTIMIZED:\n{optimization.optimized_prompt}"
        )

        try:
            response = self._client.chat.completions.create(
                model=settings.validation_model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_payload},
                ],
            )
            raw = response.choices[0].message.content or "{}"
            data = _parse_llm_json(raw)
        except (ValueError, Exception) as exc:
            logger.warning("Validation LLM call failed (%s) — defaulting to review", exc)
            return ValidationResult(
                is_valid=False,
                intent_preserved=False,
                constraints_preserved=False,
                similarity_score=0.0,
                warnings=[f"Validation could not complete: {exc}"],
                recommendation="review",
            )

        intent_ok = bool(data.get("intent_preserved", False))
        constraints_ok = bool(data.get("constraints_preserved", False))
        similarity = float(data.get("similarity_score", 0.0))
        warnings = data.get("warnings", [])

        threshold = settings.similarity_threshold
        is_valid = intent_ok and constraints_ok and similarity >= threshold

        # Determine recommendation
        if is_valid:
            recommendation = "accept"
        elif similarity >= threshold * 0.85:
            recommendation = "review"
        else:
            recommendation = "reject"

        result = ValidationResult(
            is_valid=is_valid,
            intent_preserved=intent_ok,
            constraints_preserved=constraints_ok,
            similarity_score=similarity,
            warnings=warnings,
            recommendation=recommendation,
        )

        logger.debug(
            "Validation: %s | similarity=%.2f | intent=%s | constraints=%s",
            recommendation.upper(),
            similarity,
            intent_ok,
            constraints_ok,
        )
        return result
