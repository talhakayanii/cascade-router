"""The cascade: try the cheapest suitable tier, verify, escalate on failure."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from cascade_router.classify import assess
from cascade_router.policy import RouterConfig, Tier
from cascade_router.providers import Provider, ProviderError, build_provider
from cascade_router.types import Assessment, Completion, Request
from cascade_router.verify import Verifier, default_verifiers, run_verifiers

logger = logging.getLogger("cascade_router")


@dataclass(frozen=True)
class Attempt:
    """One call to one tier, successful or not."""

    tier: str
    model: str
    latency_ms: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: tuple[str, ...] = ()
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and not self.failures


@dataclass(frozen=True)
class RouteResult:
    """The outcome of routing one request, with a full trace."""

    assessment: Assessment
    attempts: tuple[Attempt, ...] = field(default_factory=tuple)
    completion: Completion | None = None

    @property
    def ok(self) -> bool:
        return self.completion is not None

    @property
    def text(self) -> str | None:
        return self.completion.text if self.completion else None

    @property
    def tier(self) -> str | None:
        return self.attempts[-1].tier if self.ok else None

    @property
    def escalations(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def cost_usd(self) -> float:
        return sum(a.cost_usd for a in self.attempts)

    @property
    def latency_ms(self) -> float:
        return sum(a.latency_ms for a in self.attempts)


class Router:
    """Routes requests across the tiers in a config.

    Args:
        config: Tiers and limits.
        providers: Optional provider per tier name; missing ones are built from the config
            on first use. Pass fakes here in tests.
        verifiers: Checks every answer must pass. Defaults to :func:`default_verifiers`.
        clock: Monotonic clock in seconds, injectable for tests.
    """

    def __init__(
        self,
        config: RouterConfig,
        providers: Mapping[str, Provider] | None = None,
        verifiers: tuple[Verifier, ...] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self._providers: dict[str, Provider] = dict(providers or {})
        self.verifiers = default_verifiers() if verifiers is None else verifiers
        self._clock = clock

    def _provider(self, tier: Tier) -> Provider:
        if tier.name not in self._providers:
            self._providers[tier.name] = build_provider(tier)
        return self._providers[tier.name]

    def explain(self, request: Request) -> tuple[Assessment, tuple[Tier, ...]]:
        """Show how a request would be routed, without calling any model."""
        assessment = assess(request)
        return assessment, self.config.plan(assessment)

    def route(self, request: Request) -> RouteResult:
        """Send a request through the cascade and return the first verified answer."""
        assessment, plan = self.explain(request)
        if not plan:
            logger.warning("no tier allowed for request (private=%s)", assessment.private)
            return RouteResult(assessment=assessment)

        attempts: list[Attempt] = []
        for tier in plan:
            started = self._clock()
            try:
                completion = self._provider(tier).complete(request)
            except ProviderError as exc:
                attempts.append(
                    Attempt(
                        tier=tier.name,
                        model=tier.model,
                        latency_ms=(self._clock() - started) * 1000,
                        error=str(exc),
                    )
                )
                logger.info("tier %s errored, escalating: %s", tier.name, exc)
                continue

            failures = run_verifiers(self.verifiers, request, completion)
            attempt = Attempt(
                tier=tier.name,
                model=completion.model,
                latency_ms=(self._clock() - started) * 1000,
                cost_usd=tier.cost(completion.usage),
                input_tokens=completion.usage.input_tokens,
                output_tokens=completion.usage.output_tokens,
                failures=failures,
            )
            attempts.append(attempt)
            if attempt.passed:
                return RouteResult(
                    assessment=assessment, attempts=tuple(attempts), completion=completion
                )
            logger.info("tier %s failed verification, escalating: %s", tier.name, failures)

        return RouteResult(assessment=assessment, attempts=tuple(attempts))
