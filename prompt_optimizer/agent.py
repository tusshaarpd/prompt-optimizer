"""
Prompt Optimization Agent — Orchestrator.

This is the single public surface for all callers (CLI, demo, tests).
Wires the full 5-step pipeline and exposes one method: ``run()``.

Pipeline:
    [1] PromptAnalyzer      → PromptAnalysis
    [2] TaskClassifier      → ClassificationResult
    [3] PromptOptimizer     → OptimizationResult
    [4] OutputController    → OutputConstraints
    [5] SemanticValidator   → ValidationResult

Auto-fallback: if validation returns "reject", the optimizer is re-run in
SAFE mode and validation is repeated. This self-corrects without requiring
caller intervention.
"""
from __future__ import annotations

import logging

from openai import OpenAI

from prompt_optimizer.analyzer.analyzer import PromptAnalyzer
from prompt_optimizer.classifier.classifier import TaskClassifier
from prompt_optimizer.config import Settings, settings
from prompt_optimizer.models.schemas import (
    CompressionMode,
    OptimizationReport,
    VerbosityLevel,
)
from prompt_optimizer.optimizer.optimizer import PromptOptimizer
from prompt_optimizer.output_controller.output_controller import OutputController
from prompt_optimizer.token_utils.counter import TokenCounter
from prompt_optimizer.validator.validator import SemanticValidator

logger = logging.getLogger(__name__)


class PromptOptimizerAgent:
    """
    Orchestrates the full prompt optimization pipeline.

    Parameters
    ----------
    config : Settings instance. Defaults to the module-level singleton.

    Example
    -------
    >>> agent = PromptOptimizerAgent()
    >>> report = agent.run("Can you please explain how neural networks work in detail?")
    >>> print(report.optimized_prompt)
    >>> print(f"Saved {report.token_reduction_pct:.1f}% tokens")
    """

    def __init__(self, config: Settings = settings) -> None:
        client = OpenAI(api_key=config.openai_api_key)
        counter = TokenCounter(config.tiktoken_encoding)

        self._analyzer = PromptAnalyzer(client, counter)
        self._classifier = TaskClassifier(client)
        self._optimizer = PromptOptimizer(client, counter)
        self._controller = OutputController(config.default_verbosity)
        self._validator = SemanticValidator(client)
        self._counter = counter

        logger.debug("PromptOptimizerAgent initialised | model=%s", config.openai_model)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        prompt: str,
        verbosity: VerbosityLevel | str | None = None,
    ) -> OptimizationReport:
        """
        Optimize *prompt* and return a complete :class:`OptimizationReport`.

        Parameters
        ----------
        prompt    : The raw user prompt to compress.
        verbosity : Output verbosity override — "low", "medium", or "high".
                    If None, uses the configured default (medium).

        Returns
        -------
        OptimizationReport containing:
          - optimized_prompt
          - token_reduction_pct
          - key_changes
          - output_constraints (format + token budget)
          - validation result
          - final_prompt_with_constraints (ready to send to an LLM)
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        if isinstance(verbosity, str):
            verbosity = VerbosityLevel(verbosity.lower())

        logger.info("Starting optimization pipeline | prompt_len=%d chars", len(prompt))

        # ---- Step 1: Analyze ----
        analysis = self._analyzer.analyze(prompt)

        # ---- Step 2: Classify ----
        classification = self._classifier.classify(analysis)

        # ---- Step 3: Optimize ----
        optimization = self._optimizer.optimize(analysis, classification)

        # ---- Step 4: Output constraints ----
        constraints = self._controller.build_constraints(classification, verbosity)

        # ---- Step 5: Validate ----
        validation = self._validator.validate(analysis, optimization)

        # ---- Auto-fallback: re-run in SAFE mode if rejected ----
        if validation.recommendation == "reject":
            logger.warning(
                "Validation rejected (similarity=%.2f) — retrying in SAFE mode",
                validation.similarity_score,
            )
            safe_classification = classification.model_copy(
                update={"compression_mode": CompressionMode.SAFE}
            )
            optimization = self._optimizer.optimize(analysis, safe_classification)
            validation = self._validator.validate(analysis, optimization)
            classification = safe_classification

        # ---- Assemble report ----
        final_prompt = optimization.optimized_prompt + constraints.format_instruction

        report = OptimizationReport(
            original_prompt=prompt,
            optimized_prompt=optimization.optimized_prompt,
            token_reduction_pct=self._counter.reduction_pct(
                analysis.token_count,
                optimization.token_count,
            ),
            original_token_count=analysis.token_count,
            optimized_token_count=optimization.token_count,
            task_type=classification.task_type,
            compression_mode=classification.compression_mode,
            key_changes=optimization.changes_made,
            output_constraints=constraints,
            validation=validation,
            final_prompt_with_constraints=final_prompt,
        )

        logger.info(
            "Optimization complete | reduction=%.1f%% | validation=%s",
            report.token_reduction_pct,
            validation.recommendation.upper(),
        )
        return report
