import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from cascade_router.policy import Tier
from cascade_router.providers import (
    AnthropicProvider,
    OpenAICompatibleProvider,
    ProviderError,
    build_provider,
)
from cascade_router.providers.anthropic import FALLBACK_BETA
from cascade_router.types import Request


def openai_client(handler: Any) -> httpx.Client:
    return httpx.Client(base_url="http://local/v1", transport=httpx.MockTransport(handler))


def test_openai_compatible_parses_response() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["path"] = req.url.path
        seen["body"] = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "model": "qwen",
                "choices": [{"message": {"content": "Paris"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    provider = OpenAICompatibleProvider("qwen", client=openai_client(handler))
    result = provider.complete(Request(prompt="Capital of France?", system="Be brief."))

    assert result.text == "Paris"
    assert result.usage.input_tokens == 12
    assert result.stop_reason == "stop"
    assert seen["path"] == "/v1/chat/completions"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "Be brief."}


def test_openai_compatible_adds_json_instruction() -> None:
    seen: dict[str, Any] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    provider = OpenAICompatibleProvider("qwen", client=openai_client(handler))
    provider.complete(Request(prompt="x", json_schema={"type": "object"}))
    assert "JSON Schema" in seen["body"]["messages"][0]["content"]


@pytest.mark.parametrize(
    "response",
    [httpx.Response(500, text="boom"), httpx.Response(200, json={"choices": []})],
)
def test_openai_compatible_errors_become_provider_errors(response: httpx.Response) -> None:
    provider = OpenAICompatibleProvider("qwen", client=openai_client(lambda _: response))
    with pytest.raises(ProviderError):
        provider.complete(Request(prompt="x"))


def test_openai_compatible_connection_error() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=req)

    provider = OpenAICompatibleProvider("qwen", client=openai_client(handler))
    with pytest.raises(ProviderError, match="refused"):
        provider.complete(Request(prompt="x"))


class FakeAnthropic:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **params: Any) -> Any:
        self.calls.append(params)
        return SimpleNamespace(
            model=params["model"],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=20, output_tokens=5),
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="Hello"),
            ],
        )


def test_anthropic_request_shape() -> None:
    fake = FakeAnthropic()
    provider = AnthropicProvider("claude-opus-5-5", effort="low", client=fake)
    result = provider.complete(
        Request(prompt="hi", system="sys", json_schema={"type": "object"}, max_tokens=100)
    )

    params = fake.calls[0]
    assert params["betas"] == [FALLBACK_BETA]
    assert params["fallbacks"] == "default"
    assert params["system"] == "sys"
    assert params["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert result.text == "Hello"
    assert result.usage.output_tokens == 5


def test_anthropic_omits_output_config_when_unused() -> None:
    fake = FakeAnthropic()
    AnthropicProvider(client=fake).complete(Request(prompt="hi"))
    assert "output_config" not in fake.calls[0]
    assert "system" not in fake.calls[0]


def test_build_provider_from_tier() -> None:
    local = build_provider(
        Tier("l", "openai_compatible", "qwen", options={"base_url": "http://x/v1"})
    )
    assert isinstance(local, OpenAICompatibleProvider)
    cloud = build_provider(Tier("c", "anthropic", "claude-opus-5-5", options={"effort": "high"}))
    assert isinstance(cloud, AnthropicProvider)
    assert cloud.effort == "high"
