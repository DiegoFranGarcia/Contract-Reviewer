"""
FoundryLocalLLMClient — runs entirely on your machine via Microsoft Foundry
Local. No API key, no rate limits, no daily quota, no network dependency
once a model is loaded — sidesteps every problem Groq/Cerebras hit.

Unlike Groq/Cerebras, Foundry Local's HTTP port is chosen at service-start
time (a random ephemeral port by default), so there's no fixed BASE_URL to
hardcode as a class attribute the way GroqLLMClient/CerebrasLLMClient do.
Set FOUNDRY_LOCAL_BASE_URL to whatever the currently-running service is
actually listening on — `foundry model list` prints it on startup, e.g.:

    export FOUNDRY_LOCAL_BASE_URL=http://127.0.0.1:62985/v1

The model must already be loaded in the running Foundry Local service for
chat calls to succeed. Check what's currently loaded:

    curl $FOUNDRY_LOCAL_BASE_URL/models

Only models with "toolCalling": true in that output work with Redline's
agent loop.
"""

from __future__ import annotations

import os

from agent_pack.openai_compat import OpenAICompatibleLLMClient


class FoundryLocalLLMClient(OpenAICompatibleLLMClient):
    """Drop-in replacement for LLMClient, backed by a local Foundry Local
    service instead of a cloud provider. Overrides __init__ entirely
    (rather than using the class-attribute BASE_URL pattern the base class
    expects) since the URL is dynamic, but reuses chat() unchanged — that
    method only depends on self._client / self._model already being set.
    """

    PROVIDER_NAME = "Foundry Local"
    DEFAULT_MODEL = "qwen2.5-0.5b-instruct-generic-gpu:4"

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Foundry Local's endpoint is OpenAI-compatible and uses the "
                "openai package: pip install openai"
            ) from exc

        base_url = os.environ.get("FOUNDRY_LOCAL_BASE_URL")
        if not base_url:
            raise RuntimeError(
                "FOUNDRY_LOCAL_BASE_URL not set. Run `foundry model list` to see the "
                "current service URL (the port is random each time the service "
                "starts), then:\n"
                "  export FOUNDRY_LOCAL_BASE_URL=http://127.0.0.1:<port>/v1"
            )

        self._client = OpenAI(api_key=api_key or "not-needed", base_url=base_url)
        self._model = model or os.environ.get("FOUNDRY_LOCAL_MODEL") or self.DEFAULT_MODEL