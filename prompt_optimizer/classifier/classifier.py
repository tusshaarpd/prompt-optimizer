"""
Step 2 — Task Classifier.

Given a PromptAnalysis, determines:
- TaskType  (informational / creative / technical / multi_step / ambiguous)
- CompressionMode  (aggressive / moderate / safe)
- Confidence and reasoning
"""
from __future__ import annotations

import json
import logging

from openai import OpenAI

from prompt_optimizer.config import settings
from prompt_optimizer.models.schemas import (
    ClassificationResult,
    CompressionMode,
    PromptAnalysis,
    TaskType,
)

logger = logging.getLogger(__name__)

_TASK_TYPES = [t.value for t in TaskType]

_SYSTEM_PROMPT = f"""\
You are a task classification expert. Given a prompt's intent, constraints, and complexity \
score, classify the task.

Task types:
- informational : factual questions, explanations, summaries
- creative       : writing, brainstorming, storytelling, ideation
- technical      : code, architecture, debugging, data analysis
- multi_step     : sequential workflows, planning, multi-part instructions
- ambiguous      : unclear, contradictory, or highly open-ended prompts

Respond ONLY with a valid JSON object — no markdown, no extra text:
{{
  "task_type": "<one of: {', '.join(_TASK_TYPES)}>",
  "confidence": <float 0.0–1.0>,
  "reasoning": "<one sentence explaining the classification>"
}}
"""


def _parse_llm_json(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Classifier received invalid JSON from LLM: {exc}\nRaw: {raw!r}"
        ) from exc


class TaskClassifier:
    """
    Classifies the task type of a prompt and determines the appropriate
    :class:`CompressionMode`.

    Parameters
    ----------
    client : OpenAI client instance.
    """

    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def classify(self, analysis: PromptAnalysis) -> ClassificationResult:
        """
        Classify the task described by *analysis*.

        Makes one GPT-4o-mini call at temperature=0 (deterministic).
        """
        logger.debug("Classifying task | intent=%r", analysis.intent)

        user_payload = (
            f"Intent: {analysis.intent}\n"
            f"Constraints: {analysis.constraints}\n"
            f"Complexity score: {analysis.estimated_complexity:.2f}"
        )

        response = self._client.chat.completions.create(
            model=settings.openai_model,
            temperature=0.0,  # deterministic classification
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
        )

        raw = response.choices[0].message.content or "{}"
        data = _parse_llm_json(raw)

        # Guard against invalid task_type values from the LLM
        raw_type = data.get("task_type", "ambiguous")
        try:
            task_type = TaskType(raw_type)
        except ValueError:
            logger.warning("LLM returned unknown task_type %r — falling back to ambiguous", raw_type)
            task_type = TaskType.AMBIGUOUS

        compression_mode = self._derive_compression_mode(task_type, analysis.estimated_complexity)

        result = ClassificationResult(
            task_type=task_type,
            confidence=float(data.get("confidence", 0.5)),
            compression_mode=compression_mode,
            reasoning=data.get("reasoning", ""),
        )

        logger.debug(
            "Classification: type=%s | mode=%s | confidence=%.2f",
            result.task_type.value,
            result.compression_mode.value,
            result.confidence,
        )
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _derive_compression_mode(
        self, task_type: TaskType, complexity: float
    ) -> CompressionMode:
        """
        Map task type + complexity score to a :class:`CompressionMode`.

        Rules (in priority order):
        1. Ambiguous tasks → SAFE (always, regardless of complexity)
        2. complexity ≤ aggressive_max_complexity → AGGRESSIVE
        3. complexity ≤ moderate_max_complexity  → MODERATE
        4. Otherwise                              → SAFE
        """
        if task_type == TaskType.AMBIGUOUS:
            return CompressionMode.SAFE
        if complexity <= settings.aggressive_max_complexity:
            return CompressionMode.AGGRESSIVE
        if complexity <= settings.moderate_max_complexity:
            return CompressionMode.MODERATE
        return CompressionMode.SAFE
