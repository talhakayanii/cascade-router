import itertools

import pytest

from cascade_router import Request, Router, RouterConfig
from cascade_router.types import Completion
from fakes import ScriptedProvider, down, ok

SIMPLE = Request(prompt="What is the capital of France?")
HARD = Request(
    prompt="Design and implement a rate limiter, analyze the trade-offs and prove correctness."
)


def make_router(config: RouterConfig, **providers: ScriptedProvider) -> Router:
    ticks = itertools.count(step=0.25)
    return Router(config, providers=providers, clock=lambda: next(ticks))


def test_simple_request_served_locally(config: RouterConfig) -> None:
    local = ScriptedProvider([ok("Paris")])
    result = make_router(config, local=local).route(SIMPLE)

    assert result.ok
    assert result.text == "Paris"
    assert result.tier == "local"
    assert result.escalations == 0
    assert result.cost_usd == 0
    assert result.latency_ms == pytest.approx(250)


def test_hard_request_skips_local(config: RouterConfig) -> None:
    local = ScriptedProvider([])
    top = ScriptedProvider([ok("plan")])
    result = make_router(config, local=local, top=top).route(HARD)

    assert result.tier == "top"
    assert local.requests == []


def test_failed_verification_escalates(config: RouterConfig) -> None:
    local = ScriptedProvider([Completion(text="", model="small")])
    mid = ScriptedProvider([ok("Paris", tokens=1000)])
    result = make_router(config, local=local, mid=mid).route(SIMPLE)

    assert result.tier == "mid"
    assert result.escalations == 1
    first = result.attempts[0]
    assert not first.passed
    assert first.failures == ("non_empty: empty response",)
    assert result.cost_usd == pytest.approx((1000 * 4 + 1000 * 20) / 1_000_000)


def test_provider_error_escalates(config: RouterConfig) -> None:
    local = ScriptedProvider([down()])
    mid = ScriptedProvider([ok()])
    result = make_router(config, local=local, mid=mid).route(SIMPLE)

    assert result.tier == "mid"
    assert result.attempts[0].error == "connection refused"


def test_schema_failure_escalates_with_reason(config: RouterConfig) -> None:
    request = Request(
        prompt="Extract the city from: I live in Lahore.",
        json_schema={"type": "object", "required": ["city"]},
    )
    local = ScriptedProvider([ok("Lahore")])
    mid = ScriptedProvider([ok('{"city": "Lahore"}')])
    result = make_router(config, local=local, mid=mid).route(request)

    assert result.tier == "mid"
    assert result.attempts[0].failures[0].startswith("json_schema: invalid JSON")


def test_private_request_never_reaches_cloud(config: RouterConfig) -> None:
    request = Request(prompt="Reply to ayesha@example.com about the invoice. " + HARD.prompt)
    local = ScriptedProvider([ok("", model="small")])
    mid = ScriptedProvider([])
    top = ScriptedProvider([])
    result = make_router(config, local=local, mid=mid, top=top).route(request)

    assert not result.ok
    assert result.assessment.private
    assert [a.tier for a in result.attempts] == ["local"]
    assert mid.requests == top.requests == []


def test_all_tiers_failing_returns_trace(config: RouterConfig) -> None:
    providers = {name: ScriptedProvider([down()]) for name in ("local", "mid", "top")}
    result = make_router(config, **providers).route(SIMPLE)

    assert not result.ok
    assert result.text is None
    assert result.tier is None
    assert [a.tier for a in result.attempts] == ["local", "mid", "top"]


def test_no_allowed_tier(config: RouterConfig) -> None:
    cloud_only = RouterConfig(tiers=config.tiers[1:])
    result = Router(cloud_only).route(Request(prompt="hi", private=True))
    assert not result.ok
    assert result.attempts == ()


def test_explain_does_not_call_providers(config: RouterConfig) -> None:
    local = ScriptedProvider([])
    assessment, plan = make_router(config, local=local).explain(SIMPLE)
    assert assessment.complexity == 1
    assert [t.name for t in plan] == ["local", "mid", "top"]
    assert local.requests == []
