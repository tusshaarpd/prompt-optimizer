"""
Shared Pydantic models and enums used as typed contracts between all pipeline modules.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TaskType(str, Enum):
    INFORMATIONAL = "informational"
    CREATIVE = "creative"
    TECHNICAL = "technical"
    MULTI_STEP = "multi_step"
    AMBIGUOUS = "ambiguous"


class VerbosityLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CompressionMode(str, Enum):
    AGGRESSIVE = "aggressive"  # simple tasks — run full strategy pipeline
    MODERATE = "moderate"      # complex tasks — run partial pipeline
    SAFE = "safe"              # ambiguous tasks — minimal changes only


# ---------------------------------------------------------------------------
# Pipeline step models
# ---------------------------------------------------------------------------


class PromptAnalysis(BaseModel):
    """Output of Step 1: Analyzer."""

    original_prompt: str
    intent: str = Field(description="One-sentence core goal of the prompt.")
    constraints: list[str] = Field(
        default_factory=list,
        description="All explicit or implicit constraints that must be preserved.",
    )
    redundancies: list[str] = Field(
        default_factory=list,
        description="Phrases or clauses identified as redundant/filler.",
    )
    token_count: int = Field(description="tiktoken token count of original_prompt.")
    estimated_complexity: float = Field(
        ge=0.0,
        le=1.0,
        description="Complexity score: 0.0=trivial lookup, 1.0=deep multi-step reasoning.",
    )


class ClassificationResult(BaseModel):
    """Output of Step 2: Classifier."""

    task_type: TaskType
    confidence: float = Field(ge=0.0, le=1.0)
    compression_mode: CompressionMode
    reasoning: str


class OptimizationResult(BaseModel):
    """Output of Step 3: Optimizer."""

    optimized_prompt: str
    changes_made: list[str] = Field(
        default_factory=list,
        description="Human-readable log of every change applied.",
    )
    token_count: int = Field(description="tiktoken token count of optimized_prompt.")


class OutputConstraints(BaseModel):
    """Output of Step 4: OutputController."""

    verbosity: VerbosityLevel
    max_tokens: Optional[int]
    preferred_format: str = Field(
        description="bullet | paragraph | schema | numbered_list"
    )
    format_instruction: str = Field(
        description="Instruction string to append to the optimized prompt."
    )


class ValidationResult(BaseModel):
    """Output of Step 5: Validator."""

    is_valid: bool
    intent_preserved: bool
    constraints_preserved: bool
    similarity_score: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    recommendation: str = Field(
        description="accept | review | reject"
    )


# ---------------------------------------------------------------------------
# Final output
# ---------------------------------------------------------------------------


class OptimizationReport(BaseModel):
    """Complete report returned to the caller after the full pipeline."""

    original_prompt: str
    optimized_prompt: str
    token_reduction_pct: float = Field(
        description="Percentage of tokens saved (0–100)."
    )
    original_token_count: int
    optimized_token_count: int
    task_type: TaskType
    compression_mode: CompressionMode
    key_changes: list[str]
    output_constraints: OutputConstraints
    validation: ValidationResult
    final_prompt_with_constraints: str = Field(
        description="optimized_prompt + format_instruction, ready to send to an LLM."
    )
