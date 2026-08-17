"""
Thin wrapper around the Anthropic Messages API.

Kept deliberately small — just enough to drive a tool-use loop. Requires
ANTHROPIC_API_KEY to be set in the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_MODEL = "claude-sonnet-4-6"


@dataclass
class ChatResponse:
    stop_reason: str
    content: list[dict]   # raw content blocks (text + tool_use)
    text: str             # concatenated text blocks, for convenience

    def to_assistant_message(self) -> dict:
        return {"role": "assistant", "content": self.content}


class LLMClient:
    """Wraps anthropic.Anthropic() for the agent's tool-use loop."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "The anthropic package is required to run: pip install anthropic"
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY not set. Export it before running:\n"
                "  export ANTHROPIC_API_KEY=sk-ant-..."
            )
        self._client = anthropic.Anthropic(api_key=key)
        self._model = model

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 2000,
    ) -> ChatResponse:
        kwargs: dict = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        response = self._client.messages.create(**kwargs)

        content_blocks = [block.model_dump() for block in response.content]
        text = "".join(
            block["text"] for block in content_blocks if block.get("type") == "text"
        )

        return ChatResponse(
            stop_reason=response.stop_reason or "end_turn",
            content=content_blocks,
            text=text,
        )