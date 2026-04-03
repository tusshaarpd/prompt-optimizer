"""
Step 1 — Prompt Analyzer.

Sends the raw user prompt to GPT-4o-mini and extracts:
- Core intent (one sentence)
- Constraints that must be preserved
- Redundant / filler phrases
- Estimated complexity score (0.0–1.0)
"""
from __future__ import annotations

import json
import logging

from openai import OpenAI

from prompt_optimizer.config import settings
from prompt_optimizer.models.schemas import PromptAnalysis
from prompt_optimizer.token_utils.counter import TokenCounter

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You are an expert prompt analyst. Given a user prompt, extract structured information.

Respond ONLY with a valid JSON object — no markdown fences, no extra text:
{
  "intent": "<single sentence: the core goal of this prompt>",
  "constraints": ["<constraint 1>", "<constraint 2>", ...],
  "redundancies": ["<redundant phrase 1>", "<redundant phrase 2>", ...],
  "estimated_complexity": <float between 0.0 and 1.0>
}

Guidelines:
- intent: distil the prompt to its single essential ask.
- constraints: include ALL explicit requirements, formats, limitations, audiences, etc.
  Never mark a constraint as redundant.
- redundancies: only phrases that add no new information (filler words, restatements,
  polite preamble like "please", "could you", "I was wondering if you could", etc.).
- estimated_complexity:
    0.0–0.35 = simple factual lookup or single-step task
    0.36–0.70 = moderate: multi-concept explanation or structured output
    0.71–1.0  = complex: multi-step reasoning, code design, research synthesis
"""


def _parse_llm_json(raw: str) -> dict:
    """Parse JSON from an LLM response, stripping accidental markdown fences."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # drop first and last fence line
        text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Analyzer received invalid JSON from LLM: {exc}\nRaw: {raw!r}") from exc


class PromptAnalyzer:
    """
    Analyzes a raw user prompt and returns a :class:`PromptAnalysis`.

    Parameters
    ----------
    client  : OpenAI client instance.
    counter : TokenCounter for measuring prompt length.
    """

    def __init__(self, client: OpenAI, counter: TokenCounter) -> None:
        self._client = client
        self._counter = counter

    def analyze(self, prompt: str) -> PromptAnalysis:
        """
        Analyse *prompt* and return a structured :class:`PromptAnalysis`.

        Makes one GPT-4o-mini call with ``response_format=json_object``.
        """
        logger.debug("Analyzing prompt (%d chars)", len(prompt))

        response = self._client.chat.completions.create(
            model=settings.openai_model,
            temperature=settings.openai_temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        raw = response.choices[0].message.content or "{}"
        data = _parse_llm_json(raw)

        analysis = PromptAnalysis(
            original_prompt=prompt,
            intent=data.get("intent", ""),
            constraints=data.get("constraints", []),
            redundancies=data.get("redundancies", []),
            token_count=self._counter.count(prompt),
            estimated_complexity=float(data.get("estimated_complexity", 0.5)),
        )

        logger.debug(
            "Analysis complete | intent=%r | complexity=%.2f | constraints=%d | redundancies=%d",
            analysis.intent,
            analysis.estimated_complexity,
            len(analysis.constraints),
            len(analysis.redundancies),
        )
        return analysis
