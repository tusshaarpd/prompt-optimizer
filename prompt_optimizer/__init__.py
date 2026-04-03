"""
Prompt Optimization Agent

Public API surface:

    from prompt_optimizer import PromptOptimizerAgent
    from prompt_optimizer.models.schemas import VerbosityLevel

    agent = PromptOptimizerAgent()
    report = agent.run("Your verbose prompt here...", verbosity="medium")
"""
from prompt_optimizer.agent import PromptOptimizerAgent

__all__ = ["PromptOptimizerAgent"]
