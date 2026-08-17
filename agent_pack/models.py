"""
Data models — a contract review agent.

A document is broken into Clauses. Each Clause gets reviewed and produces
a Finding (risk level + plain-English explanation). The full set of
Findings is assembled into a Report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RiskLevel(str, Enum):
    STANDARD = "standard"   # boilerplate, matches known-normal terms
    UNUSUAL = "unusual"     # non-standard but not necessarily harmful
    RISKY = "risky"         # meaningfully disadvantageous to the user


@dataclass
class Clause:
    """A single extracted clause/section from the document."""

    id: str                 # short id, e.g. "C1", "C2"
    heading: str            # section heading or short label, e.g. "Termination"
    text: str                # the clause's raw text


@dataclass
class Finding:
    """The agent's assessment of a single clause."""

    clause_id: str
    heading: str
    clause_text: str          # original clause wording, carried through for display
    risk: RiskLevel
    plain_english: str       # what this actually means for the user
    reasoning: str           # why the agent assessed it this way
    needs_context: bool = False   # True if the agent asked a clarifying question
    question: str | None = None       # the question the agent asked, if any
    clarification: str | None = None  # the user's answer, if one was given

    def to_dict(self) -> dict:
        return {
            "clause_id": self.clause_id,
            "heading": self.heading,
            "clause_text": self.clause_text,
            "risk": self.risk.value,
            "plain_english": self.plain_english,
            "reasoning": self.reasoning,
            "needs_context": self.needs_context,
            "question": self.question,
            "clarification": self.clarification,
        }


@dataclass
class Report:
    """Final output of a review."""

    document_name: str
    document_type: str = ""
    top_concerns: list[str] = field(default_factory=list)  # 2-4 headline items
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "document_name": self.document_name,
            "document_type": self.document_type,
            "top_concerns": self.top_concerns,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        lines: list[str] = [f"# Review — {self.document_name}", ""]

        if self.top_concerns:
            lines.append("## What Actually Matters")
            for concern in self.top_concerns:
                lines.append(f"- {concern}")
            lines.append("")

        lines.append("## Clause-by-Clause")
        risk_order = {RiskLevel.RISKY: 0, RiskLevel.UNUSUAL: 1, RiskLevel.STANDARD: 2}
        for f in sorted(self.findings, key=lambda f: risk_order[f.risk]):
            badge = {
                RiskLevel.RISKY: "🔴 RISKY",
                RiskLevel.UNUSUAL: "🟡 UNUSUAL",
                RiskLevel.STANDARD: "🟢 STANDARD",
            }[f.risk]
            lines.append(f"### {f.heading} [{badge}]")
            lines.append(f"**What it means:** {f.plain_english}")
            lines.append(f"**Why:** {f.reasoning}")
            if f.question and not f.clarification:
                lines.append(f"**Agent had a question here:** {f.question}")
            if f.clarification:
                lines.append(f"**Context you provided:** {f.clarification}")
            lines.append("")

        return "\n".join(lines)