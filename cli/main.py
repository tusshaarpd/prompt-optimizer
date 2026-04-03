"""
CLI entry point for the Prompt Optimization Agent.

Commands
--------
optimize   Compress a prompt and display the full optimization report.
estimate   Quickly count the tokens in a prompt without optimizing.

Usage examples
--------------
    # Optimize a prompt directly
    prompt-optimizer optimize "Can you please explain how neural networks work in detail?"

    # Read prompt from a file, output as JSON
    prompt-optimizer optimize --file prompt.txt --output json

    # Pipe prompt via stdin
    echo "Explain quantum entanglement simply." | prompt-optimizer optimize

    # Set verbosity to low (most compressed output instructions)
    prompt-optimizer optimize -v low "Write me a Python quicksort implementation."

    # Count tokens only (no API calls)
    prompt-optimizer estimate "Your prompt text here"
"""
from __future__ import annotations

import json
import logging
import sys

import click

from prompt_optimizer.agent import PromptOptimizerAgent
from prompt_optimizer.models.schemas import OptimizationReport, VerbosityLevel
from prompt_optimizer.token_utils.counter import TokenCounter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s | %(name)s | %(message)s",
    )


def _print_text_report(report: OptimizationReport) -> None:
    """Pretty-print an OptimizationReport to stdout."""
    sep = "=" * 62

    click.echo(f"\n{sep}")
    click.echo("  OPTIMIZED PROMPT")
    click.echo(sep)
    click.echo(report.optimized_prompt)

    click.echo("\n--- STATS ---")
    click.echo(
        f"Token reduction : {report.token_reduction_pct:.1f}%  "
        f"({report.original_token_count} → {report.optimized_token_count} tokens)"
    )
    click.echo(f"Task type       : {report.task_type.value}")
    click.echo(f"Compression mode: {report.compression_mode.value}")
    click.echo(
        f"Validation      : {report.validation.recommendation.upper()}  "
        f"(similarity={report.validation.similarity_score:.2f})"
    )

    if report.validation.warnings:
        click.echo("\n--- VALIDATION WARNINGS ---")
        for w in report.validation.warnings:
            click.echo(f"  ! {w}")

    if report.key_changes:
        click.echo("\n--- KEY CHANGES ---")
        for change in report.key_changes:
            click.echo(f"  - {change}")

    click.echo("\n--- OUTPUT CONSTRAINTS ---")
    oc = report.output_constraints
    click.echo(f"  Format    : {oc.preferred_format}")
    click.echo(f"  Verbosity : {oc.verbosity.value}")
    click.echo(f"  Max tokens: {oc.max_tokens}")

    click.echo(f"\n{sep}")
    click.echo("  FINAL PROMPT (with output instructions appended)")
    click.echo(sep)
    click.echo(report.final_prompt_with_constraints)
    click.echo()


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------


@click.group()
@click.option("--debug", is_flag=True, default=False, help="Enable debug logging.")
@click.pass_context
def cli(ctx: click.Context, debug: bool) -> None:
    """Prompt Optimization Agent — reduce token usage while preserving intent."""
    ctx.ensure_object(dict)
    ctx.obj["debug"] = debug
    _configure_logging(debug)


# ---------------------------------------------------------------------------
# `optimize` command
# ---------------------------------------------------------------------------


@cli.command("optimize")
@click.argument("prompt", required=False)
@click.option(
    "--file", "-f",
    type=click.Path(exists=True),
    help="Read prompt from a file instead of the argument.",
)
@click.option(
    "--verbosity", "-v",
    type=click.Choice(["low", "medium", "high"], case_sensitive=False),
    default="medium",
    show_default=True,
    help="Output verbosity level for the response instructions.",
)
@click.option(
    "--output", "-o",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format: human-readable text or raw JSON.",
)
@click.pass_context
def optimize(
    ctx: click.Context,
    prompt: str | None,
    file: str | None,
    verbosity: str,
    output: str,
) -> None:
    """
    Optimize PROMPT for token efficiency while preserving its intent.

    PROMPT can be passed as an argument, via --file, or piped via stdin.
    """
    # Resolve prompt source
    if file:
        with open(file, encoding="utf-8") as fh:
            prompt_text = fh.read()
    elif prompt:
        prompt_text = prompt
    elif not sys.stdin.isatty():
        prompt_text = sys.stdin.read()
    else:
        raise click.UsageError(
            "No prompt provided. Pass it as an argument, use --file, or pipe via stdin."
        )

    prompt_text = prompt_text.strip()
    if not prompt_text:
        raise click.UsageError("Prompt is empty.")

    try:
        agent = PromptOptimizerAgent()
        report = agent.run(prompt_text, verbosity=VerbosityLevel(verbosity))
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error: {exc}", err=True)
        if ctx.obj.get("debug"):
            raise
        sys.exit(1)

    if output == "json":
        click.echo(report.model_dump_json(indent=2))
    else:
        _print_text_report(report)


# ---------------------------------------------------------------------------
# `estimate` command
# ---------------------------------------------------------------------------


@cli.command("estimate")
@click.argument("prompt")
@click.option(
    "--encoding", "-e",
    default="cl100k_base",
    show_default=True,
    help="tiktoken encoding to use for counting.",
)
def estimate(prompt: str, encoding: str) -> None:
    """
    Count the tokens in PROMPT without making any API calls.

    Useful for quickly gauging prompt size before optimization.
    """
    try:
        counter = TokenCounter(encoding)
        count = counter.count(prompt)
        click.echo(f"Token count ({encoding}): {count}")
    except Exception as exc:  # noqa: BLE001
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    cli()
