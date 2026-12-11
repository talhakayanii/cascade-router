"""Heuristic request classifier.

Scores how hard a prompt is (1-5) and whether it contains data that must stay
local. It is deliberately cheap: no model call, runs in microseconds, and every
decision comes with the reasons behind it so routing stays explainable.
"""

from __future__ import annotations

import re

from cascade_router.types import Assessment, Request

MIN_COMPLEXITY = 1
MAX_COMPLEXITY = 5

# Roughly 4 characters per token for English text.
_CHARS_PER_TOKEN = 4

_REASONING_TERMS = re.compile(
    r"\b(prove|derive|step[- ]by[- ]step|trade-?offs?|analy[sz]e|architect\w*|design|"
    r"optimi[sz]e|compare|evaluat\w*|reason|root cause|why does|edge cases?|complexity|"
    r"permission model|regressions?|scal(e|ing) to)\b",
    re.IGNORECASE,
)
_CODE_TASK_TERMS = re.compile(
    r"\b(implement|refactor|debug|stack ?trace|traceback|unit tests?|race condition|"
    r"concurren\w+|migrat\w+|algorithm|"
    r"write (a |an )?(\w+ )?(function|class|script|query|parser|endpoint))\b",
    re.IGNORECASE,
)
_CODE_MARKERS = re.compile(
    r"```|\bdef \w+\(|\bclass \w+[:(]|\bfunction \w+\(|=>|\bSELECT\b.+\bFROM\b|#include",
    re.IGNORECASE | re.DOTALL,
)
_SIMPLE_TASK = re.compile(
    r"^\s*(translate|summari[sz]e|classify|extract|fix (the )?(typo|grammar)|rephrase|"
    r"what is|what's|who is|define)\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(r"^\s*(\d+[.)]|[-*])\s+", re.MULTILINE)

# Sensitive-data detectors. Each maps a label to a pattern; matches force local routing.
_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"(?<![\w-])\+?\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}\b"),
    "cnic": re.compile(r"\b\d{5}-\d{7}-\d\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "iban": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "api_key": re.compile(
        r"\b(sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,})\b"
    ),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def estimate_tokens(text: str) -> int:
    """Rough token count; good enough for routing and cost estimates."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


def _luhn_valid(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def detect_pii(text: str) -> tuple[str, ...]:
    """Return the kinds of sensitive data found in ``text``, in a stable order."""
    found = [label for label, pattern in _PII_PATTERNS.items() if pattern.search(text)]
    for match in _CARD_CANDIDATE.finditer(text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn_valid(digits):
            found.append("credit_card")
            break
    # A card number also looks like a phone number; report the more specific label.
    if "credit_card" in found and "phone" in found:
        found.remove("phone")
    return tuple(found)


def score_complexity(text: str) -> tuple[int, tuple[str, ...]]:
    """Score ``text`` from 1 to 5 and explain why."""
    score = MIN_COMPLEXITY
    reasons: list[str] = []

    tokens = estimate_tokens(text)
    if tokens > 6000:
        score += 2
        reasons.append(f"long input (~{tokens} tokens)")
    elif tokens > 1500:
        score += 1
        reasons.append(f"medium input (~{tokens} tokens)")

    reasoning_hits = {m.group().lower() for m in _REASONING_TERMS.finditer(text)}
    if len(reasoning_hits) >= 4:
        score += 3
        reasons.append(f"heavy reasoning cues: {', '.join(sorted(reasoning_hits))}")
    elif len(reasoning_hits) >= 2:
        score += 2
        reasons.append(f"several reasoning cues: {', '.join(sorted(reasoning_hits))}")
    elif reasoning_hits:
        score += 1
        reasons.append(f"reasoning cues: {', '.join(sorted(reasoning_hits))}")

    if _CODE_TASK_TERMS.search(text):
        score += 1
        reasons.append("non-trivial coding task")
    if _CODE_MARKERS.search(text):
        score += 1
        reasons.append("contains code")

    parts = len(_LIST_ITEM.findall(text)) + text.count("?")
    if parts >= 3:
        score += 1
        reasons.append(f"multi-part request ({parts} parts)")

    if _SIMPLE_TASK.search(text) and score > MIN_COMPLEXITY:
        score -= 1
        reasons.append("simple task verb")

    score = max(MIN_COMPLEXITY, min(MAX_COMPLEXITY, score))
    if not reasons:
        reasons.append("no complexity signals")
    return score, tuple(reasons)


def assess(request: Request) -> Assessment:
    """Classify a request for routing."""
    text = request.prompt if request.system is None else f"{request.system}\n{request.prompt}"
    complexity, reasons = score_complexity(request.prompt)
    if request.json_schema is not None:
        reasons = (*reasons, "structured output required")
    pii = detect_pii(text)
    private = request.private or bool(pii)
    if request.private:
        reasons = (*reasons, "caller marked request private")
    if pii:
        reasons = (*reasons, f"sensitive data: {', '.join(pii)}")
    return Assessment(complexity=complexity, private=private, reasons=reasons, pii=pii)
