"""Checks that decide whether an answer is good enough to return.

A failed check makes the router escalate to the next tier. Verifiers are
cheap and deterministic on purpose: they catch the failure modes small
local models actually hit (empty output, truncation, refusals, broken JSON)
without paying for a second model call.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

import jsonschema

from cascade_router.types import Completion, Request


class Verifier(Protocol):
    name: str

    def check(self, request: Request, completion: Completion) -> str | None:
        """Return a failure reason, or None if the completion passes."""
        ...


class NonEmpty:
    name = "non_empty"

    def check(self, request: Request, completion: Completion) -> str | None:
        return None if completion.text.strip() else "empty response"


class NotTruncated:
    name = "not_truncated"
    _TRUNCATED = frozenset({"max_tokens", "length"})

    def check(self, request: Request, completion: Completion) -> str | None:
        if completion.stop_reason in self._TRUNCATED:
            return f"output truncated (stop_reason={completion.stop_reason})"
        return None


class NoRefusal:
    name = "no_refusal"
    _PHRASES = re.compile(
        r"^\s*(I('m| am) (sorry|unable)|I can(no|')t (help|assist|do)|As an AI\b|"
        r"I('m| am) not able to)",
        re.IGNORECASE,
    )

    def check(self, request: Request, completion: Completion) -> str | None:
        if completion.stop_reason == "refusal":
            return "model refused"
        if self._PHRASES.search(completion.text):
            return "response looks like a refusal"
        return None


_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def parse_json_answer(text: str) -> Any:
    """Parse a JSON answer, tolerating a surrounding Markdown code fence."""
    match = _FENCE.match(text)
    return json.loads(match.group(1) if match else text)


class JsonSchemaVerifier:
    name = "json_schema"

    def check(self, request: Request, completion: Completion) -> str | None:
        if request.json_schema is None:
            return None
        try:
            document = parse_json_answer(completion.text)
        except json.JSONDecodeError as exc:
            return f"invalid JSON: {exc.msg}"
        try:
            jsonschema.validate(document, request.json_schema)
        except jsonschema.ValidationError as exc:
            path = "/".join(str(p) for p in exc.absolute_path) or "<root>"
            return f"schema violation at {path}: {exc.message}"
        return None


def default_verifiers() -> tuple[Verifier, ...]:
    return (NonEmpty(), NotTruncated(), NoRefusal(), JsonSchemaVerifier())


def run_verifiers(
    verifiers: tuple[Verifier, ...], request: Request, completion: Completion
) -> tuple[str, ...]:
    """Run every verifier and collect failure reasons."""
    failures = []
    for verifier in verifiers:
        reason = verifier.check(request, completion)
        if reason is not None:
            failures.append(f"{verifier.name}: {reason}")
    return tuple(failures)
