import pytest

from cascade_router.policy import RouterConfig, Tier


@pytest.fixture
def config() -> RouterConfig:
    return RouterConfig(
        tiers=(
            Tier("local", "openai_compatible", "small", local=True, max_complexity=2),
            Tier(
                "mid",
                "anthropic",
                "mid-model",
                max_complexity=3,
                input_cost_per_mtok=4,
                output_cost_per_mtok=20,
            ),
            Tier(
                "top",
                "anthropic",
                "top-model",
                max_complexity=5,
                input_cost_per_mtok=4,
                output_cost_per_mtok=20,
            ),
        )
    )
