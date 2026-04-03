"""
End-to-end demo for the Prompt Optimization Agent.

Runs three representative prompts through the full pipeline and prints
a formatted report for each.

Usage:
    python demo.py

Requirements:
    - OPENAI_API_KEY set in .env or environment.
    - pip install -e . (or pip install -r requirements.txt)
"""
from __future__ import annotations

import sys

from prompt_optimizer.agent import PromptOptimizerAgent
from prompt_optimizer.models.schemas import OptimizationReport, VerbosityLevel

# ---------------------------------------------------------------------------
# Demo prompts
# ---------------------------------------------------------------------------

DEMOS: list[dict] = [
    {
        "label": "Informational — ML training explanation",
        "verbosity": VerbosityLevel.LOW,
        "prompt": (
            "Can you please provide a very detailed explanation about how machine "
            "learning models are trained, including all steps, processes, and "
            "considerations that I should be aware of?"
        ),
    },
    {
        "label": "Technical — Python quicksort",
        "verbosity": VerbosityLevel.MEDIUM,
        "prompt": (
            "I would like you to write a Python function that implements the quicksort "
            "algorithm. Please make sure to include all edge cases, add comprehensive "
            "inline comments explaining every step of the process, and ensure that the "
            "function handles empty lists and lists with a single element gracefully. "
            "Also, please add type hints and a docstring."
        ),
    },
    {
        "label": "Creative — Blog post brainstorm",
        "verbosity": VerbosityLevel.HIGH,
        "prompt": (
            "Could you please brainstorm and provide me with a comprehensive list of "
            "creative, unique, and engaging blog post ideas about the topic of "
            "sustainable living and eco-friendly lifestyle choices? I would really "
            "appreciate it if you could include ideas that appeal to a wide range of "
            "audiences, including beginners who are just getting started, as well as "
            "more advanced readers who are already quite knowledgeable on the subject."
        ),
    },
]


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def _divider(char: str = "─", width: int = 65) -> str:
    return char * width


def _print_report(label: str, report: OptimizationReport) -> None:
    print(f"\n{'═' * 65}")
    print(f"  DEMO: {label}")
    print(f"{'═' * 65}")

    print(f"\n{'Original prompt':}")
    print(f"  {report.original_prompt!r}")

    print(f"\n{_divider()}")
    print("Optimized prompt:")
    print(f"  {report.optimized_prompt!r}")

    print(f"\n{_divider()}")
    print(
        f"  Token reduction : {report.token_reduction_pct:.1f}%  "
        f"({report.original_token_count} → {report.optimized_token_count})"
    )
    print(f"  Task type       : {report.task_type.value}")
    print(f"  Compression mode: {report.compression_mode.value}")
    print(
        f"  Validation      : {report.validation.recommendation.upper()}  "
        f"(similarity={report.validation.similarity_score:.2f})"
    )

    if report.key_changes:
        print(f"\n  Key changes:")
        for change in report.key_changes[:8]:  # cap for readability
            print(f"    - {change}")
        if len(report.key_changes) > 8:
            print(f"    ... and {len(report.key_changes) - 8} more")

    print(f"\n  Output constraints:")
    oc = report.output_constraints
    print(f"    Format    : {oc.preferred_format}")
    print(f"    Verbosity : {oc.verbosity.value}")
    print(f"    Max tokens: {oc.max_tokens}")

    if report.validation.warnings:
        print(f"\n  Warnings:")
        for w in report.validation.warnings:
            print(f"    ! {w}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    print("Prompt Optimization Agent — Demo")
    print(_divider("="))
    print(f"Running {len(DEMOS)} demo prompt(s)...\n")

    agent = PromptOptimizerAgent()
    failed = 0

    for demo in DEMOS:
        try:
            report = agent.run(demo["prompt"], verbosity=demo["verbosity"])
            _print_report(demo["label"], report)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[ERROR] Demo '{demo['label']}' failed: {exc}", file=sys.stderr)
            failed += 1

    print(f"\n{'═' * 65}")
    print(f"Done. {len(DEMOS) - failed}/{len(DEMOS)} demo(s) completed successfully.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
