from pathlib import Path

import pytest

from cascade_router.policy import ConfigError, RouterConfig, Tier, config_from_dict, load_config
from cascade_router.types import Assessment, Usage


def make_config(max_attempts: int = 3) -> RouterConfig:
    return RouterConfig(
        tiers=(
            Tier("local", "openai_compatible", "small", local=True, max_complexity=2),
            Tier("mid", "anthropic", "m", max_complexity=3, input_cost_per_mtok=1),
            Tier("top", "anthropic", "t", max_complexity=5, input_cost_per_mtok=5),
        ),
        max_attempts=max_attempts,
    )


def names(tiers: tuple[Tier, ...]) -> list[str]:
    return [t.name for t in tiers]


def test_default_config_loads() -> None:
    config = load_config()
    assert [t.name for t in config.tiers] == ["local-mlx", "claude-fast", "claude-deep"]
    assert config.tier("local-mlx").local


@pytest.mark.parametrize(
    ("complexity", "expected"),
    [(1, ["local", "mid", "top"]), (3, ["mid", "top"]), (5, ["top"])],
)
def test_plan_starts_at_cheapest_capable_tier(complexity: int, expected: list[str]) -> None:
    plan = make_config().plan(Assessment(complexity=complexity, private=False))
    assert names(plan) == expected


def test_private_requests_stay_local() -> None:
    plan = make_config().plan(Assessment(complexity=5, private=True))
    assert names(plan) == ["local"]


def test_private_with_no_local_tier_has_empty_plan() -> None:
    config = RouterConfig(tiers=(Tier("cloud", "anthropic", "x"),))
    assert config.plan(Assessment(complexity=1, private=True)) == ()


def test_max_attempts_limits_plan() -> None:
    plan = make_config(max_attempts=2).plan(Assessment(complexity=1, private=False))
    assert names(plan) == ["local", "mid"]


def test_cost_uses_per_million_prices() -> None:
    tier = Tier("t", "anthropic", "m", input_cost_per_mtok=4, output_cost_per_mtok=20)
    assert tier.cost(Usage(input_tokens=1_000_000, output_tokens=500_000)) == pytest.approx(14)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, "tiers"),
        ({"tiers": []}, "at least one tier"),
        ({"tiers": [{"name": "a", "provider": "x", "model": "m"}]}, "unknown provider"),
        ({"tiers": [{"name": "a", "provider": "anthropic"}]}, "missing model"),
        (
            {"tiers": [{"name": "a", "provider": "anthropic", "model": "m", "colour": 1}]},
            "unknown keys",
        ),
        (
            {"tiers": [{"name": "a", "provider": "anthropic", "model": "m", "max_complexity": 9}]},
            "max_complexity",
        ),
        (
            {
                "tiers": [
                    {"name": "a", "provider": "anthropic", "model": "m", "max_complexity": 5},
                    {"name": "b", "provider": "anthropic", "model": "m", "max_complexity": 2},
                ]
            },
            "ordered",
        ),
        (
            {
                "tiers": [
                    {"name": "a", "provider": "anthropic", "model": "m"},
                    {"name": "a", "provider": "anthropic", "model": "m"},
                ]
            },
            "unique",
        ),
    ],
)
def test_invalid_configs_are_rejected(data: dict[str, object], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config_from_dict(data)


def test_load_config_from_file(tmp_path: Path) -> None:
    path = tmp_path / "router.yaml"
    path.write_text("tiers:\n  - {name: only, provider: anthropic, model: m}\n")
    assert load_config(path).tiers[0].name == "only"
