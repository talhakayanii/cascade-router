"""Tier configuration and the routing policy.

A config is an ordered list of tiers, cheapest first. For each request the
policy picks the cheapest tier that can handle its complexity, then lists the
tiers above it as escalation targets. Private requests only ever see local
tiers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from cascade_router.classify import MAX_COMPLEXITY, MIN_COMPLEXITY
from cascade_router.types import Assessment, Usage

PROVIDER_KINDS = ("anthropic", "openai_compatible")


class ConfigError(ValueError):
    """Raised when a router config is invalid."""


@dataclass(frozen=True)
class Tier:
    """One model the router can send a request to.

    Attributes:
        name: Unique label used in traces and logs.
        provider: ``"anthropic"`` or ``"openai_compatible"`` (MLX, Ollama, vLLM, ...).
        model: Model ID passed to the provider.
        local: True if the model runs on this machine; only local tiers see private data.
        max_complexity: Highest complexity score this tier should be tried first for.
        input_cost_per_mtok: USD per million input tokens.
        output_cost_per_mtok: USD per million output tokens.
        options: Provider-specific settings (``base_url``, ``effort``, ``timeout`` ...).
    """

    name: str
    provider: str
    model: str
    local: bool = False
    max_complexity: int = MAX_COMPLEXITY
    input_cost_per_mtok: float = 0.0
    output_cost_per_mtok: float = 0.0
    options: Mapping[str, Any] = field(default_factory=dict)

    def cost(self, usage: Usage) -> float:
        """USD cost of one call with the given token usage."""
        return (
            usage.input_tokens * self.input_cost_per_mtok
            + usage.output_tokens * self.output_cost_per_mtok
        ) / 1_000_000


@dataclass(frozen=True)
class RouterConfig:
    tiers: tuple[Tier, ...]
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ConfigError("config must define at least one tier")
        if self.max_attempts < 1:
            raise ConfigError("max_attempts must be at least 1")
        names = [t.name for t in self.tiers]
        if len(set(names)) != len(names):
            raise ConfigError(f"tier names must be unique, got {names}")
        for tier in self.tiers:
            if tier.provider not in PROVIDER_KINDS:
                raise ConfigError(
                    f"tier {tier.name!r}: unknown provider {tier.provider!r}, "
                    f"expected one of {PROVIDER_KINDS}"
                )
            if not MIN_COMPLEXITY <= tier.max_complexity <= MAX_COMPLEXITY:
                raise ConfigError(
                    f"tier {tier.name!r}: max_complexity must be between "
                    f"{MIN_COMPLEXITY} and {MAX_COMPLEXITY}"
                )
            if tier.input_cost_per_mtok < 0 or tier.output_cost_per_mtok < 0:
                raise ConfigError(f"tier {tier.name!r}: costs cannot be negative")
        ceilings = [t.max_complexity for t in self.tiers]
        if ceilings != sorted(ceilings):
            raise ConfigError("tiers must be ordered by max_complexity, lowest first")

    def tier(self, name: str) -> Tier:
        for t in self.tiers:
            if t.name == name:
                return t
        raise KeyError(name)

    def plan(self, assessment: Assessment) -> tuple[Tier, ...]:
        """Tiers to try for this request, in order. Empty if nothing is allowed."""
        pool = [t for t in self.tiers if t.local] if assessment.private else list(self.tiers)
        if not pool:
            return ()
        start = next(
            (i for i, t in enumerate(pool) if t.max_complexity >= assessment.complexity),
            len(pool) - 1,
        )
        return tuple(pool[start : start + self.max_attempts])


def _parse_tier(raw: Any, index: int) -> Tier:
    if not isinstance(raw, dict):
        raise ConfigError(f"tiers[{index}] must be a mapping")
    missing = [k for k in ("name", "provider", "model") if k not in raw]
    if missing:
        raise ConfigError(f"tiers[{index}] is missing {', '.join(missing)}")
    known = {f for f in Tier.__dataclass_fields__ if f != "options"}
    options = dict(raw.get("options") or {})
    unknown = set(raw) - known - {"options"}
    if unknown:
        raise ConfigError(f"tiers[{index}] has unknown keys: {', '.join(sorted(unknown))}")
    try:
        return Tier(
            name=str(raw["name"]),
            provider=str(raw["provider"]),
            model=str(raw["model"]),
            local=bool(raw.get("local", False)),
            max_complexity=int(raw.get("max_complexity", MAX_COMPLEXITY)),
            input_cost_per_mtok=float(raw.get("input_cost_per_mtok", 0.0)),
            output_cost_per_mtok=float(raw.get("output_cost_per_mtok", 0.0)),
            options=options,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"tiers[{index}]: {exc}") from exc


def config_from_dict(data: Mapping[str, Any]) -> RouterConfig:
    raw_tiers = data.get("tiers")
    if not isinstance(raw_tiers, list):
        raise ConfigError("config needs a 'tiers' list")
    tiers = tuple(_parse_tier(t, i) for i, t in enumerate(raw_tiers))
    return RouterConfig(tiers=tiers, max_attempts=int(data.get("max_attempts", 3)))


def load_config(path: str | Path | None = None) -> RouterConfig:
    """Load a YAML config, or the bundled default when ``path`` is None."""
    if path is None:
        text = resources.files("cascade_router").joinpath("default_config.yaml").read_text()
    else:
        text = Path(path).read_text()
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigError("config file must contain a mapping")
    return config_from_dict(data)
