"""Test doubles shared across the test suite."""

from __future__ import annotations

from collections.abc import Iterable

from cascade_router.providers import ProviderError
from cascade_router.types import Completion, Request, Usage


class ScriptedProvider:
    """Returns pre-set completions (or raises) in order, and records requests."""

    def __init__(self, outputs: Iterable[Completion | Exception]) -> None:
        self.outputs = list(outputs)
        self.requests: list[Request] = []

    def complete(self, request: Request) -> Completion:
        self.requests.append(request)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


def ok(text: str = "answer", model: str = "m", tokens: int = 100) -> Completion:
    return Completion(
        text=text,
        model=model,
        usage=Usage(input_tokens=tokens, output_tokens=tokens),
        stop_reason="end_turn",
    )


def down() -> ProviderError:
    return ProviderError("connection refused")
