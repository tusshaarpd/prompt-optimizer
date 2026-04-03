"""
Centralised configuration via pydantic-settings.
All values can be overridden through environment variables or a .env file.

Usage:
    from prompt_optimizer.config import settings
    api_key = settings.openai_api_key
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from prompt_optimizer.models.schemas import VerbosityLevel


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- OpenAI ---
    openai_api_key: str = "sk-placeholder"
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.2
    openai_max_tokens: int = 1024

    # --- Compression thresholds (complexity score 0–1) ---
    aggressive_max_complexity: float = 0.35  # ≤ 0.35 → AGGRESSIVE
    moderate_max_complexity: float = 0.70    # ≤ 0.70 → MODERATE, else SAFE

    # --- Semantic validation ---
    similarity_threshold: float = 0.80      # below → reject
    validation_model: str = "gpt-4o-mini"

    # --- Output defaults ---
    default_verbosity: VerbosityLevel = VerbosityLevel.MEDIUM
    default_max_output_tokens: int = 512

    # --- Token counting ---
    tiktoken_encoding: str = "cl100k_base"


# Module-level singleton — import this everywhere instead of instantiating Settings().
settings = Settings()
