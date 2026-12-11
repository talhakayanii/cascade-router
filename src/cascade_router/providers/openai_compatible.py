"""Provider for local servers that speak the OpenAI chat completions protocol.

Works with ``mlx_lm.server``, Ollama, LM Studio, llama.cpp server and vLLM.
"""

from __future__ import annotations

from typing import Any

import httpx

from cascade_router.providers.base import ProviderError, json_instruction
from cascade_router.types import Completion, Request, Usage


class OpenAICompatibleProvider:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8080/v1",
        api_key: str | None = None,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout
        )

    def _messages(self, request: Request) -> list[dict[str, str]]:
        system_parts = [p for p in (request.system,) if p]
        if request.json_schema is not None:
            system_parts.append(json_instruction(request.json_schema))
        messages = (
            [{"role": "system", "content": "\n\n".join(system_parts)}] if system_parts else []
        )
        messages.append({"role": "user", "content": request.prompt})
        return messages

    def complete(self, request: Request) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(request),
            "max_tokens": request.max_tokens,
        }
        try:
            response = self._client.post("/chat/completions", json=payload)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.model}: {exc}") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(f"{self.model}: malformed response ({exc!r})") from exc

        usage = data.get("usage") or {}
        return Completion(
            text=text,
            model=data.get("model", self.model),
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens", 0)),
                output_tokens=int(usage.get("completion_tokens", 0)),
            ),
            stop_reason=choice.get("finish_reason"),
        )
