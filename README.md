# Prompt Optimization Agent

An intelligent agent that compresses user prompts and controls LLM output verbosity — minimizing token usage without degrading intent, accuracy, or completeness.

## Features

- **Input compression** — removes filler words, deduplicates instructions, converts narrative prose to bullet form, aliases repeated phrases, and compresses verbose conditionals.
- **Adaptive compression** — automatically selects aggressive, moderate, or safe compression based on task type and complexity.
- **Output control** — appends structured format and token-budget instructions to every optimized prompt.
- **Semantic validation** — an LLM judge compares original vs. optimized prompt and rejects changes that alter meaning, with an automatic SAFE-mode fallback.
- **CLI + Python API** — use it from the terminal or import `PromptOptimizerAgent` directly.

## Architecture

```
User prompt
    │
    ▼
[1] Analyzer         — extract intent, constraints, redundancies, complexity
    │
    ▼
[2] Classifier       — determine TaskType + CompressionMode
    │
    ▼
[3] Optimizer        — Phase 1: local strategies (regex, no LLM cost)
                       Phase 2: one GPT-4o-mini compression call
    │
    ▼
[4] OutputController — set format + token budget for the LLM response
    │
    ▼
[5] Validator        — semantic equivalence check (auto-fallback to SAFE mode)
    │
    ▼
OptimizationReport
```

### Compression modes

| Mode | Trigger | Strategy pipeline |
|---|---|---|
| **AGGRESSIVE** | complexity ≤ 0.35 | All 5 strategies + LLM compression |
| **MODERATE** | complexity ≤ 0.70 | 4 strategies + LLM compression |
| **SAFE** | ambiguous / complex | 2 strategies + minimal LLM pass |

### Output verbosity

| Level | Max tokens | Format |
|---|---|---|
| `low` | 200 | bullets / schema |
| `medium` _(default)_ | 512 | balanced |
| `high` | 1024 | detailed |

## Installation

```bash
# 1. Clone the repo and enter the directory
git clone <repo-url>
cd prompt-optimizer

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -e .

# 4. Configure your API key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-...
```

## Usage

### CLI

```bash
# Optimize a prompt
prompt-optimizer optimize "Can you please explain how neural networks work in detail?"

# Read from file
prompt-optimizer optimize --file my_prompt.txt

# Pipe via stdin
echo "Explain quantum entanglement simply." | prompt-optimizer optimize

# Set verbosity and output as JSON
prompt-optimizer optimize -v low -o json "Write a Python quicksort with comments."

# Count tokens without optimizing (no API calls)
prompt-optimizer estimate "Your prompt text here"

# Enable debug logging
prompt-optimizer --debug optimize "Your prompt..."
```

### Python API

```python
from prompt_optimizer.agent import PromptOptimizerAgent
from prompt_optimizer.models.schemas import VerbosityLevel

agent = PromptOptimizerAgent()

report = agent.run(
    "Can you please provide a very detailed explanation about how machine "
    "learning models are trained, including all steps, processes, and considerations?",
    verbosity=VerbosityLevel.LOW,
)

print(report.optimized_prompt)
print(f"Saved {report.token_reduction_pct:.1f}% tokens")
print(f"Validation: {report.validation.recommendation}")

# Send the optimized prompt (with output instructions) to your LLM:
final = report.final_prompt_with_constraints
```

### Demo

```bash
python demo.py
```

Runs three representative prompts (informational, technical, creative) and prints full reports.

## Project structure

```
prompt-optimizer/
├── prompt_optimizer/
│   ├── agent.py                  # Orchestrator — public API
│   ├── config.py                 # pydantic-settings configuration
│   ├── models/schemas.py         # Pydantic models & enums
│   ├── token_utils/counter.py    # tiktoken wrapper
│   ├── analyzer/analyzer.py      # Step 1: Analyze
│   ├── classifier/classifier.py  # Step 2: Classify
│   ├── optimizer/
│   │   ├── strategies.py         # Pure compression functions
│   │   └── optimizer.py          # Step 3: Optimize
│   ├── output_controller/        # Step 4: Output constraints
│   └── validator/validator.py    # Step 5: Validate
├── cli/main.py                   # Click CLI
├── demo.py                       # End-to-end demo
├── requirements.txt
└── pyproject.toml
```

## Configuration

All settings can be overridden via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | _(required)_ | Your OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model used for all LLM calls |
| `OPENAI_TEMPERATURE` | `0.2` | Temperature for optimization calls |
| `SIMILARITY_THRESHOLD` | `0.80` | Minimum similarity score to accept |
| `AGGRESSIVE_MAX_COMPLEXITY` | `0.35` | Complexity ceiling for AGGRESSIVE mode |
| `MODERATE_MAX_COMPLEXITY` | `0.70` | Complexity ceiling for MODERATE mode |
| `DEFAULT_VERBOSITY` | `medium` | Default output verbosity level |
| `TIKTOKEN_ENCODING` | `cl100k_base` | tiktoken encoding for token counting |

## Output report fields

| Field | Type | Description |
|---|---|---|
| `optimized_prompt` | `str` | The compressed prompt |
| `token_reduction_pct` | `float` | % tokens saved (0–100) |
| `original_token_count` | `int` | Token count before optimization |
| `optimized_token_count` | `int` | Token count after optimization |
| `task_type` | `TaskType` | informational / creative / technical / multi_step / ambiguous |
| `compression_mode` | `CompressionMode` | aggressive / moderate / safe |
| `key_changes` | `list[str]` | Human-readable log of every change |
| `output_constraints` | `OutputConstraints` | Format, verbosity, max_tokens |
| `validation` | `ValidationResult` | Similarity score, recommendation (accept/review/reject) |
| `final_prompt_with_constraints` | `str` | optimized_prompt + format instructions |

## Rules

- **NEVER** changes the user's intent
- **NEVER** removes critical constraints
- **ALWAYS** prefers clarity over over-compression
- Avoids obscure abbreviations
- Auto-falls back to SAFE mode if validation rejects the result
