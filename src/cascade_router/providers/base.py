"""Provider interface."""

from __future__ import annotations

import json
from typing import Protocol

from cascade_router.types import Completion, Request


class ProviderError(RuntimeError):
    """A provider call failed (network, HTTP status, malformed response)."""


class Provider(Protocol):
    """Anything that can turn a request into a completion."""

    def complete(self, request: Request) -> Completion: ...


def json_instruction(schema: dict[str, object]) -> str:
    """System-prompt text asking for JSON that matches ``schema``.

    Used for providers without native structured output.
    """
    return (
        "Respond with a single JSON document and nothing else (no prose, no code fences). "
        f"It must validate against this JSON Schema:\n{json.dumps(schema, indent=2)}"
    )
