"""
Tests for RedlineAgent using a fake LLMClient — no network/API key required.

Run with: python -m pytest tests/ -v
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_pack.agent import RedlineAgent
from agent_pack.llm import ChatResponse
from agent_pack.models import RiskLevel


class FakeLLMClient:
    """Replays a scripted sequence of ChatResponse objects, one per .chat() call."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, system, messages, tools=None, max_tokens=2000):
        self.calls.append({"system": system, "messages": messages, "tools": tools})
        if not self._responses:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        return self._responses.pop(0)


def text_response(text: str) -> ChatResponse:
    return ChatResponse(stop_reason="end_turn", content=[{"type": "text", "text": text}], text=text)


def tool_use_response(name: str, inputs: dict, tool_id: str = "tool_1") -> ChatResponse:
    block = {"type": "tool_use", "id": tool_id, "name": name, "input": inputs}
    return ChatResponse(stop_reason="tool_use", content=[block], text="")


def test_extract_clauses_parses_json_array():
    fake_json = json.dumps([
        {"id": "C1", "heading": "Termination", "text": "Landlord may terminate at any time."},
        {"id": "C2", "heading": "Rent", "text": "Rent is $2400/month."},
    ])
    llm = FakeLLMClient([text_response(fake_json)])
    agent = RedlineAgent(llm=llm)

    clauses = agent.extract_clauses("some contract text")

    assert len(clauses) == 2
    assert clauses[0].id == "C1"
    assert clauses[0].heading == "Termination"


def test_extract_clauses_handles_markdown_fences():
    fake_json = "```json\n" + json.dumps([{"id": "C1", "heading": "X", "text": "Y"}]) + "\n```"
    llm = FakeLLMClient([text_response(fake_json)])
    agent = RedlineAgent(llm=llm)

    clauses = agent.extract_clauses("some contract text")

    assert len(clauses) == 1


def test_review_clause_direct_flag_no_tools_needed():
    """Agent is confident immediately and flags without searching or asking."""
    from agent_pack.models import Clause

    response = tool_use_response(
        "flag_clause",
        {"risk": "risky", "plain_english": "Landlord can end this with almost no notice.",
         "reasoning": "3-day notice is far below typical 30-day minimums."},
    )
    llm = FakeLLMClient([response])
    agent = RedlineAgent(llm=llm)

    clause = Clause(id="C3", heading="Termination", text="Landlord may terminate with 3 days notice.")
    finding = agent.review_clause(clause)

    assert finding.risk == RiskLevel.RISKY
    assert finding.needs_context is False
    assert "3-day" in finding.reasoning or "3-day" in finding.reasoning  # sanity


def test_review_clause_asks_user_then_flags():
    """Agent asks a clarifying question before committing to an assessment (interactive/CLI mode)."""
    from unittest.mock import patch
    from agent_pack.models import Clause

    ask_response = tool_use_response("ask_user", {"question": "What state is this property in?"}, tool_id="t1")
    flag_response = tool_use_response(
        "flag_clause",
        {"risk": "unusual", "plain_english": "Depends on state law.", "reasoning": "State-specific."},
        tool_id="t2",
    )
    llm = FakeLLMClient([ask_response, flag_response])
    agent = RedlineAgent(llm=llm, interactive=True)

    clause = Clause(id="C1", heading="Notice Period", text="60 days notice required.")

    with patch("agent_pack.agent.ask_user", return_value="California"):
        finding = agent.review_clause(clause)

    assert finding.needs_context is True
    assert finding.question == "What state is this property in?"
    assert finding.clarification == "California"
    assert finding.risk == RiskLevel.UNUSUAL


def test_review_clause_noninteractive_asks_but_doesnt_block():
    """Web-app mode: agent asks, gets a non-blocking stub, still flags — question is preserved for the UI."""
    from agent_pack.models import Clause

    ask_response = tool_use_response("ask_user", {"question": "What state is this property in?"}, tool_id="t1")
    flag_response = tool_use_response(
        "flag_clause",
        {"risk": "unusual", "plain_english": "Depends on state law.", "reasoning": "State-specific."},
        tool_id="t2",
    )
    llm = FakeLLMClient([ask_response, flag_response])
    agent = RedlineAgent(llm=llm, interactive=False)

    clause = Clause(id="C1", heading="Notice Period", text="60 days notice required.")
    finding = agent.review_clause(clause)

    assert finding.needs_context is True
    assert finding.question == "What state is this property in?"
    assert finding.clarification is None  # nothing to block on in web mode
    assert finding.risk == RiskLevel.UNUSUAL


def test_review_clause_falls_back_after_max_turns():
    """If flag_clause is never called, the agent doesn't hang forever."""
    from agent_pack.models import Clause
    from agent_pack.agent import MAX_TURNS_PER_CLAUSE

    # Always returns a search tool call, never flags — should hit the turn cap.
    responses = [tool_use_response("search_reference", {"query": "x"}, tool_id=f"t{i}")
                 for i in range(MAX_TURNS_PER_CLAUSE)]
    llm = FakeLLMClient(responses)
    agent = RedlineAgent(llm=llm)

    from unittest.mock import patch
    clause = Clause(id="C9", heading="Whatever", text="text")
    with patch("agent_pack.agent.search_reference", return_value="no results"):
        finding = agent.review_clause(clause)

    assert finding.risk == RiskLevel.UNUSUAL
    assert "manually" in finding.plain_english.lower()


def test_review_clause_carries_clause_text_through():
    """The Finding must carry the original clause text — the web UI displays it."""
    from agent_pack.models import Clause

    response = tool_use_response(
        "flag_clause",
        {"risk": "standard", "plain_english": "Normal.", "reasoning": "Nothing unusual."},
    )
    llm = FakeLLMClient([response])
    agent = RedlineAgent(llm=llm, interactive=False)

    clause = Clause(id="C4", heading="Rent", text="Tenant shall pay $2,400 per month.")
    finding = agent.review_clause(clause)

    assert finding.clause_text == "Tenant shall pay $2,400 per month."


def test_report_to_dict_matches_frontend_contract():
    """Report.to_dict() / Finding.to_dict() are what app.py returns as JSON —
    verify the exact keys static/app.js reads (clause_id, heading, clause_text,
    risk, plain_english, reasoning, question, clarification)."""
    from agent_pack.models import Finding, Report

    finding = Finding(
        clause_id="C1", heading="Termination", clause_text="3 days notice.",
        risk=RiskLevel.RISKY, plain_english="Short notice.", reasoning="Below norm.",
        needs_context=True, question="Which state?", clarification=None,
    )
    report = Report(document_name="lease.txt", document_type="Residential lease",
                     top_concerns=["Watch the termination clause."], findings=[finding])

    data = report.to_dict()

    assert data["document_name"] == "lease.txt"
    assert data["document_type"] == "Residential lease"
    assert data["top_concerns"] == ["Watch the termination clause."]
    f = data["findings"][0]
    for key in ("clause_id", "heading", "clause_text", "risk", "plain_english",
                "reasoning", "needs_context", "question", "clarification"):
        assert key in f, f"missing key expected by static/app.js: {key}"
    assert f["risk"] == "risky"  # enum serialized to its string value, not RiskLevel.RISKY


def test_synthesize_returns_list():
    from agent_pack.models import Finding

    findings = [
        Finding(clause_id="C1", heading="Termination", clause_text="Landlord may terminate anytime.",
                risk=RiskLevel.RISKY,
                plain_english="Bad for tenant.", reasoning="short notice"),
    ]
    llm = FakeLLMClient([text_response(json.dumps(["Watch out for the termination clause."]))])
    agent = RedlineAgent(llm=llm)

    concerns = agent.synthesize(findings)

    assert concerns == ["Watch out for the termination clause."]