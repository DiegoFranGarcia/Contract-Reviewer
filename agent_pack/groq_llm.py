"""
GroqLLMClient — free alternative to LLMClient, same interface, zero changes
needed anywhere else in the codebase.

All the actual translation logic (Anthropic-shape <-> OpenAI-shape) and the
retry-on-malformed-tool-call handling live in openai_compat.py, shared with
CerebrasLLMClient. This file just supplies Groq's specific base URL, env
var, and default model.

Get a free key (no credit card) at https://console.groq.com/keys
Free tier: ~100,000 tokens/day per model (see console.groq.com/settings/limits).
"""

from __future__ import annotations

from agent_pack.openai_compat import (
    OpenAICompatibleLLMClient,
    from_openai_response as _from_openai_response,
    to_openai_messages as _to_openai_messages,
    to_openai_tools as _to_openai_tools,
)

__all__ = ["GroqLLMClient", "_to_openai_tools", "_to_openai_messages", "_from_openai_response"]


class GroqLLMClient(OpenAICompatibleLLMClient):
    """Drop-in replacement for LLMClient, backed by Groq's free API instead
    of Anthropic's paid one. Reads GROQ_API_KEY from the environment.
    """

    PROVIDER_NAME = "Groq"
    BASE_URL = "https://api.groq.com/openai/v1"
    ENV_VAR = "GROQ_API_KEY"
    DEFAULT_MODEL = "llama-3.3-70b-versatile"
    SIGNUP_URL = "https://console.groq.com/keys"
    KEY_PREFIX_HINT = "gsk_..."