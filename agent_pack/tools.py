"""
Tools available to the agent during per-clause review.

Three tools, deliberately minimal:
  - search_reference: look up jurisdiction/industry context when uncertain
  - ask_user: pause and ask a clarifying question instead of guessing
  - flag_clause: record the final assessment for the clause under review

This mirrors the FORGE pattern: the agent decides which tools to call and
when, and the loop ends when flag_clause is called (the equivalent of
complete_handoff).
"""

from __future__ import annotations

import logging

import requests

logger = logging.getLogger(__name__)

TOOLS: list[dict[str, object]] = [
    {
        "name": "search_reference",
        "description": (
            "Search the web for context needed to judge this clause — e.g. "
            "'is a 60-day notice period standard for month-to-month leases in "
            "California'. Use this when you are uncertain whether a term is "
            "standard or unusual, rather than guessing."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ask_user",
        "description": (
            "Ask the user a clarifying question when the clause's risk genuinely "
            "depends on context you don't have — e.g. their jurisdiction, their "
            "industry, or a fact only they know. Do not use this for things you "
            "could reasonably look up with search_reference instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question to ask"},
            },
            "required": ["question"],
        },
    },
    {
        "name": "flag_clause",
        "description": (
            "Record your final assessment of this clause. Call this exactly once, "
            "as your last action for this clause."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "risk": {
                    "type": "string",
                    "enum": ["standard", "unusual", "risky"],
                    "description": "standard = boilerplate/normal, unusual = non-standard but not necessarily harmful, risky = meaningfully disadvantageous to the user",
                },
                "plain_english": {
                    "type": "string",
                    "description": "What this clause actually means for the user, in plain language",
                },
                "reasoning": {
                    "type": "string",
                    "description": "Why you assessed it at this risk level",
                },
            },
            "required": ["risk", "plain_english", "reasoning"],
        },
    },
]


def search_reference(query: str) -> str:
    """Lightweight web search using DuckDuckGo's HTML endpoint (no API key required).

    This is a rough default for the PoC — swap in a real search API
    (Brave Search, Serper, etc.) for production use.
    """
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (PoC)"},
            timeout=10,
        )
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: search failed: {exc}"

    # Very rough extraction — good enough for a PoC, not production-grade parsing.
    import re

    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
    clean = [re.sub(r"<[^>]+>", "", s).strip() for s in snippets[:3]]
    clean = [s for s in clean if s]

    if not clean:
        return f"No results found for: {query}"
    return "\n".join(f"- {s}" for s in clean)


def ask_user(question: str) -> str:
    """Pause the loop and get a real answer from the person running the review.

    CLI-only — blocks on input(). The web app uses ask_user_noninteractive
    instead, since an HTTP request has no terminal to pause on.
    """
    print(f"\n[App needs clarification] {question}")
    answer = input("> ").strip()
    return answer or "(no answer provided)"


def ask_user_noninteractive(question: str) -> str:
    """Web-app variant: nothing to block on, so hand the question back to the
    model immediately and let it give its best assessment while flagging that
    context was missing. The question itself is preserved on the Finding
    (see agent.py) so the person reviewing the report can answer it themselves.
    """
    return (
        "No user is available to answer right now. Give your best assessment "
        "using the information you have, and be clear in your reasoning about "
        "what additional context would change the answer."
    )