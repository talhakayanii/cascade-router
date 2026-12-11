"""Provider for Claude through the official Anthropic SDK."""

from __future__ import annotations

from typing import Any

import anthropic

from cascade_router.providers.base import ProviderError
from cascade_router.types import Completion, Request, Usage

# Server-side refusal fallback: if the model declines, the API re-runs the
# request on Anthropic's recommended fallback model inside the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str | None = None,
        timeout: float | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self._timeout = timeout
        self._client = client

    @property
    def client(self) -> Any:
        # Created on first use so configs can be loaded and explained without credentials.
        if self._client is None:
            if self._timeout is None:
                self._client = anthropic.Anthropic()
            else:
                self._client = anthropic.Anthropic(timeout=self._timeout)
        return self._client

    def _params(self, request: Request) -> dict[str, Any]:
        output_config: dict[str, Any] = {}
        if self.effort:
            output_config["effort"] = self.effort
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": request.json_schema}

        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "messages": [{"role": "user", "content": request.prompt}],
            "betas": [FALLBACK_BETA],
            "fallbacks": "default",
        }
        if request.system:
            params["system"] = request.system
        if output_config:
            params["output_config"] = output_config
        return params

    def complete(self, request: Request) -> Completion:
        try:
            response = self.client.beta.messages.create(**self._params(request))
        except anthropic.APIError as exc:
            raise ProviderError(f"{self.model}: {exc}") from exc

        text = "".join(block.text for block in response.content if block.type == "text")
        return Completion(
            text=text,
            model=response.model,
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
            stop_reason=response.stop_reason,
        )
