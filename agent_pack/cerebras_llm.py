"""
CerebrasLLMClient — free alternative to LLMClient/GroqLLMClient, same
interface, zero changes needed anywhere else in the codebase.

Why Cerebras over Groq for this project: same no-credit-card free tier
shape, but a much larger daily budget (~1,000,000 tokens/day vs Groq's
~100,000), and the default model here (gpt-oss-120b, OpenAI's own
open-weight model) tends to be more reliable at structured tool calling
than Llama 3.3 — fewer of the malformed <function=...> tool-call errors
seen on Groq.

Get a free key (no credit card) at https://cloud.cerebras.ai
"""

from __future__ import annotations

from agent_pack.openai_compat import OpenAICompatibleLLMClient


class CerebrasLLMClient(OpenAICompatibleLLMClient):
    """Drop-in replacement for LLMClient, backed by Cerebras's free API.
    Reads CEREBRAS_API_KEY from the environment.
    """

    PROVIDER_NAME = "Cerebras"
    BASE_URL = "https://api.cerebras.ai/v1"
    ENV_VAR = "CEREBRAS_API_KEY"
    DEFAULT_MODEL = "zai-glm-4.7"
    SIGNUP_URL = "https://cloud.cerebras.ai"
    KEY_PREFIX_HINT = "csk-..."