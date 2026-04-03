"""
Pure, side-effect-free compression strategy functions.

Each function takes a plain string and returns a :class:`StrategyResult`
containing the (possibly modified) text and a list of human-readable change
descriptions. Because they are pure, they are easily testable and composable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class StrategyResult:
    """Return type for every strategy function."""

    text: str
    changes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Strategy 1 — Remove filler words / polite preamble
# ---------------------------------------------------------------------------

# Ordered from longest to shortest to avoid partial-match issues.
_FILLER_PHRASES: list[str] = [
    r"i was wondering if you could\b",
    r"i would like you to\b",
    r"i would like to ask you to\b",
    r"could you please\b",
    r"can you please\b",
    r"would you please\b",
    r"feel free to\b",
    r"as much as possible\b",
    r"as needed\b",
    r"could you\b",
    r"please\b",
    r"kindly\b",
    r"\bbasically\b",
    r"\bjust\b",
    r"\bsimply\b",
    r"\bactually\b",
    r"\bvery detailed\b",
    r"\bvery\b",
    r"\bquite\b",
    r"\breally\b",
]


def remove_filler_words(text: str) -> StrategyResult:
    """
    Remove filler words and polite preamble phrases from *text*.

    Does NOT remove words mid-sentence in ways that would break grammar
    (patterns are anchored to word boundaries).
    """
    changes: list[str] = []
    result = text

    for pattern in _FILLER_PHRASES:
        cleaned, n = re.subn(pattern, "", result, flags=re.IGNORECASE)
        if n:
            readable = pattern.replace(r"\b", "").strip()
            changes.append(f"Removed filler: '{readable}'")
            result = cleaned

    # Collapse multiple spaces introduced by removals
    result = re.sub(r"[ \t]{2,}", " ", result)
    # Clean up space before punctuation
    result = re.sub(r" ([?.!,;:])", r"\1", result)
    result = result.strip()

    return StrategyResult(text=result, changes=changes)


# ---------------------------------------------------------------------------
# Strategy 2 — Deduplicate repeated sentences / clauses
# ---------------------------------------------------------------------------


def deduplicate_instructions(text: str) -> StrategyResult:
    """
    Remove exact duplicate sentences.

    Splits on sentence-ending punctuation, strips duplicates (case-insensitive),
    and rejoins. Near-duplicate removal (edit distance) is left to the LLM pass.
    """
    # Split on '. ', '! ', '? ' — keep the delimiter attached to the sentence.
    sentence_pattern = re.compile(r"(?<=[.!?])\s+")
    sentences = sentence_pattern.split(text)

    seen: set[str] = set()
    unique: list[str] = []
    removed = 0

    for s in sentences:
        key = s.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(s)
        elif key:
            removed += 1

    changes = [f"Removed {removed} duplicate sentence(s)"] if removed else []
    return StrategyResult(text=" ".join(unique), changes=changes)


# ---------------------------------------------------------------------------
# Strategy 3 — Replace repeated phrases with aliases
# ---------------------------------------------------------------------------

_MIN_PHRASE_LEN = 4   # words
_MIN_REPETITIONS = 3  # must appear at least this many times


def replace_repeated_phrases(text: str) -> StrategyResult:
    """
    Detect multi-word phrases repeated ≥ _MIN_REPETITIONS times and replace
    occurrences after the first with a bracketed alias defined inline.

    Example: "the machine learning model" (×4)
      → "the machine learning model [MLM]" on first use,
        "[MLM]" on subsequent uses.
    """
    words = text.split()
    changes: list[str] = []
    aliases: dict[str, str] = {}
    alias_counter = 0

    for phrase_len in range(8, _MIN_PHRASE_LEN - 1, -1):
        if phrase_len > len(words):
            continue

        phrase_counts: dict[str, int] = {}
        for i in range(len(words) - phrase_len + 1):
            phrase = " ".join(words[i : i + phrase_len]).lower()
            phrase_counts[phrase] = phrase_counts.get(phrase, 0) + 1

        for phrase, count in phrase_counts.items():
            if count < _MIN_REPETITIONS or phrase in aliases:
                continue

            # Generate a short alias from initials
            alias_counter += 1
            initials = "".join(w[0].upper() for w in phrase.split() if w.isalpha())
            alias = f"[{initials or f'REF{alias_counter}'}]"
            aliases[phrase] = alias

            # Replace in text: first occurrence keeps definition, rest use alias only
            pattern = re.compile(re.escape(phrase), re.IGNORECASE)
            first = True

            def _replace(m: re.Match, _first: list = [first]) -> str:  # noqa: B006
                if _first[0]:
                    _first[0] = False
                    return f"{m.group(0)} {alias}"
                return alias

            text = pattern.sub(_replace, text)
            words = text.split()
            changes.append(f"Aliased repeated phrase '{phrase}' as {alias}")

    return StrategyResult(text=text, changes=changes)


# ---------------------------------------------------------------------------
# Strategy 4 — Convert narrative prose to bullet list
# ---------------------------------------------------------------------------

_MIN_CLAUSES_FOR_BULLETS = 3

# Splits on: semicolons, "and/also/additionally/furthermore/moreover" after comma,
# or plain commas that separate verb-phrase clauses (heuristic: ≥3 words between commas).
_CLAUSE_SPLIT = re.compile(
    r";\s*(?:and\s+)?|"                                   # semicolons
    r",\s+(?:and|also|additionally|furthermore|moreover)\s+|"  # connective "and …"
    r",\s+(?=[A-Z])|"                                     # comma before capital
    r",\s+(?=\w+\s+\w+\s+\w+)",                           # comma before ≥3-word phrase
    re.IGNORECASE,
)


def convert_to_bullet_form(text: str) -> StrategyResult:
    """
    When a sentence contains ≥ _MIN_CLAUSES_FOR_BULLETS comma/connector-separated
    clauses, convert it to a bullet list for readability and token efficiency.

    Only applied to long run-on sentences; short sentences are left intact.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result_parts: list[str] = []
    converted = 0

    for sentence in sentences:
        clauses = _CLAUSE_SPLIT.split(sentence)
        clauses = [c.strip().rstrip(".,;") for c in clauses if c and c.strip()]

        if len(clauses) >= _MIN_CLAUSES_FOR_BULLETS:
            bullet_block = "\n".join(f"- {c}" for c in clauses)
            result_parts.append(bullet_block)
            converted += 1
        else:
            result_parts.append(sentence)

    changes = [f"Converted {converted} run-on sentence(s) to bullet list"] if converted else []
    return StrategyResult(text="\n\n".join(result_parts), changes=changes)


# ---------------------------------------------------------------------------
# Strategy 5 — Compress verbose conditionals
# ---------------------------------------------------------------------------

_VERBOSE_CONDITIONALS: list[tuple[str, str]] = [
    (r"in the (case|event|situation) (where|in which|that)\s+", "If "),
    (r"in cases? where\s+", "If "),
    (r"should (it be the case that|it happen that)\s+", "If "),
    (r"given that\s+", "If "),
    (r"assuming that\s+", "If "),
    (r"provided that\s+", "If "),
    (r"in order to\s+", "To "),
    (r"for the purpose of\s+", "To "),
    (r"with the goal of\s+", "To "),
    (r"you (should|must|need to|are required to)\s+", ""),
    (r"it is (important|necessary|essential|critical) (to|that you)\s+", ""),
    (r"make sure (to|that you)\s+", ""),
    (r"ensure that you\s+", ""),
]


def compress_verbose_conditionals(text: str) -> StrategyResult:
    """
    Replace wordy conditional / imperative constructions with concise equivalents.

    E.g. "In the case where X occurs, you should do Y" → "If X occurs, do Y".
    """
    changes: list[str] = []
    result = text

    for pattern, replacement in _VERBOSE_CONDITIONALS:
        cleaned, n = re.subn(pattern, replacement, result, flags=re.IGNORECASE)
        if n:
            readable = re.sub(r"[()\\?+*]", "", pattern).strip()
            changes.append(f"Compressed conditional: '{readable}' → '{replacement.strip()}'")
            result = cleaned

    # Clean up double spaces
    result = re.sub(r"[ \t]{2,}", " ", result).strip()

    return StrategyResult(text=result, changes=changes)
