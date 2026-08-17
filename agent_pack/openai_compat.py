"""
Shared logic for any OpenAI-compatible free-provider adapter (Groq,
Cerebras, etc). Translates between our internal Anthropic-shaped message
format (used throughout agent.py/tools.py) and OpenAI's Chat Completions
format, in both directions.

See groq_llm.py / cerebras_llm.py for the actual client classes — this
module holds only the format translation and a generic base class so
adding a third provider later is a ~15-line subclass, not a copy-paste.
"""

from __future__ import annotations

import json
import logging
import os

from agent_pack.llm import ChatResponse

logger = logging.getLogger(__name__)


def to_openai_tools(tools: list[dict]) -> list[dict]:
    """Anthropic tool schema {name, description, input_schema} ->
    OpenAI tool schema {type: function, function: {name, description, parameters}}."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Our internal history is built from Anthropic-shaped ChatResponse
    objects (see llm.py / agent.py): assistant messages carry a list of
    content blocks (text / tool_use), and tool results come back as a user
    message whose content is a list of {type: tool_result, tool_use_id,
    content} dicts. Convert all of that into OpenAI's flatter shape.
    """
    result: list[dict] = [{"role": "system", "content": system}]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if isinstance(content, str):
            result.append({"role": role, "content": content})
            continue

        if role == "user":
            for block in content:
                if block.get("type") == "tool_result":
                    result.append(
                        {
                            "role": "tool",
                            "tool_call_id": block["tool_use_id"],
                            "content": str(block["content"]),
                        }
                    )
            continue

        if role == "assistant":
            text_parts = [b["text"] for b in content if b.get("type") == "text"]
            tool_calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b["input"]),
                    },
                }
                for b in content
                if b.get("type") == "tool_use"
            ]
            assistant_msg: dict = {"role": "assistant", "content": "".join(text_parts) or None}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            result.append(assistant_msg)
            continue

    return result


def from_openai_response(response) -> ChatResponse:
    """OpenAI-shaped ChatCompletion -> our Anthropic-flavored ChatResponse."""
    choice = response.choices[0]
    message = choice.message

    content_blocks: list[dict] = []
    if message.content:
        content_blocks.append({"type": "text", "text": message.content})

    for tool_call in (message.tool_calls or []):
        try:
            parsed_input = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            parsed_input = {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tool_call.id,
                "name": tool_call.function.name,
                "input": parsed_input,
            }
        )

    stop_reason = "tool_use" if message.tool_calls else "end_turn"
    text = message.content or ""

    return ChatResponse(stop_reason=stop_reason, content=content_blocks, text=text)


class OpenAICompatibleLLMClient:
    """Generic base for any free, OpenAI-compatible provider. Subclasses set
    the four class attributes below; everything else (translation, retry,
    the actual chat() call) is shared.
    """

    PROVIDER_NAME: str = "provider"
    BASE_URL: str = ""
    ENV_VAR: str = ""
    DEFAULT_MODEL: str = ""
    SIGNUP_URL: str = ""
    KEY_PREFIX_HINT: str = "..."

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                f"{self.PROVIDER_NAME}'s API is OpenAI-compatible and uses the "
                "openai package: pip install openai"
            ) from exc

        key = api_key or os.environ.get(self.ENV_VAR)
        if not key:
            raise RuntimeError(
                f"{self.ENV_VAR} not set. Get a free key (no credit card) at "
                f"{self.SIGNUP_URL}, then:\n"
                f"  export {self.ENV_VAR}={self.KEY_PREFIX_HINT}"
            )
        self._client = OpenAI(api_key=key, base_url=self.BASE_URL)
        self._model = model or self.DEFAULT_MODEL

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 2000,
    ) -> ChatResponse:
        openai_messages = to_openai_messages(system, messages)
        kwargs: dict = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": openai_messages,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)

        from openai import BadRequestError

        try:
            response = self._client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if "tool_use_failed" in str(exc):
                logger.warning("%s tool_use_failed, retrying once: %s", self.PROVIDER_NAME, exc)
                response = self._client.chat.completions.create(**kwargs)
            else:
                raise

        return from_openai_response(response)
