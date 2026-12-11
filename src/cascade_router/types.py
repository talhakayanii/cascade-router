"""Core data types shared across the router."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Request:
    """A single prompt to route.

    Attributes:
        prompt: The user message.
        system: Optional system prompt.
        json_schema: When set, the answer must be a JSON document matching this schema.
        max_tokens: Upper bound on output tokens for every attempt.
        private: Force local-only routing, regardless of what the classifier finds.
    """

    prompt: str
    system: str | None = None
    json_schema: dict[str, Any] | None = None
    max_tokens: int = 4096
    private: bool = False


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class Completion:
    """What a provider returned for one attempt."""

    text: str
    model: str
    usage: Usage = field(default_factory=Usage)
    stop_reason: str | None = None


@dataclass(frozen=True)
class Assessment:
    """The classifier's view of a request.

    Attributes:
        complexity: 1 (trivial) to 5 (hard multi-step reasoning).
        private: True when the request must not leave the machine.
        reasons: Human-readable signals that produced the score.
        pii: Kinds of sensitive data found in the prompt (e.g. ``"email"``).
    """

    complexity: int
    private: bool
    reasons: tuple[str, ...] = ()
    pii: tuple[str, ...] = ()
