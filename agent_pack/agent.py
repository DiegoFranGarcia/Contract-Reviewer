"""
RedlineAgent — reviews a contract in three phases.

  PHASE 1 — EXTRACT:   single structured call, splits the document into clauses.
  PHASE 2 — REVIEW:    per-clause tool-use loop (search / ask / flag), one
                        Finding per clause. This is the genuinely agentic part —
                        the model decides whether it needs to search or ask
                        before it's willing to commit to a risk rating.
  PHASE 3 — SYNTHESIZE: single structured call, picks 2-4 headline concerns
                        out of all the findings for the top of the report.
"""

from __future__ import annotations

import json
import logging
import re

from agent_pack.llm import ChatResponse, LLMClient
from agent_pack.models import Clause, Finding, Report, RiskLevel
from agent_pack.tools import TOOLS, ask_user, ask_user_noninteractive, search_reference

logger = logging.getLogger(__name__)

MAX_TURNS_PER_CLAUSE = 6

_EXTRACT_SYSTEM_PROMPT = """\
You split a contract into its constituent clauses/sections.

Respond with ONLY a JSON array, no prose, no markdown fences. Each element:
  {"id": "C1", "heading": "short label e.g. Termination", "text": "the clause's full text"}

Rules:
- Preserve the original wording of each clause exactly — do not paraphrase.
- Split at natural section/paragraph boundaries. A clause should be one coherent
  provision (e.g. one section of a lease), not a single sentence and not the
  whole document.
- Skip pure boilerplate with no substantive content (page numbers, signatures
  blocks with no terms) — but include anything with an actual obligation,
  right, or condition.
- If a document type/context hint is given, use it to calibrate what counts
  as "standard" for this kind of document.\
"""

_REVIEW_SYSTEM_PROMPT = """\
You are Redline — a contract review agent. You are reviewing ONE clause at a
time from a larger contract. Your job is to assess how risky or unusual this
clause is for the person who would be signing it (assume you are advising the
signer, not the drafter).

You have three tools:
  - search_reference: use when you're uncertain whether a term is standard for
    this type of contract/jurisdiction, and a quick lookup would resolve it.
  - ask_user: use when the risk genuinely depends on something only the user
    knows (their jurisdiction, their situation) — not as a substitute for
    search_reference.
  - flag_clause: call this exactly once, as your final action, with your
    assessment.

Rules:
- Don't call flag_clause until you're actually confident in the assessment.
  If you're uncertain, search or ask first.
- risk="risky" means genuinely disadvantageous to the signer — not just
  unfamiliar phrasing. Reserve it for real substance: one-sided termination
  rights, unusual liability shifts, hidden fees, auto-renewal traps, etc.
- risk="unusual" for things that deviate from typical terms but aren't
  necessarily harmful.
- risk="standard" for ordinary boilerplate.
- plain_english should be one or two sentences a non-lawyer would understand.\
"""

_SYNTHESIZE_SYSTEM_PROMPT = """\
Given a full set of clause-by-clause findings for a contract, pick the 2-4
findings that actually matter most to the signer — the things they should
read even if they skip everything else. Prioritize "risky" findings, but a
cluster of "unusual" findings pointing the same direction can also matter.

Respond with ONLY a JSON array of short strings (1-2 sentences each), no
prose, no markdown fences. If nothing is genuinely concerning, return an
array with a single reassuring sentence saying so.\
"""


class RedlineAgent:
    def __init__(self, llm: LLMClient | None = None, interactive: bool = True) -> None:
        """
        Args:
            llm:         LLMClient instance. Created fresh (reads ANTHROPIC_API_KEY) if omitted.
            interactive: True for the CLI (ask_user blocks on real terminal input).
                         False for the web app (no terminal to pause on — the
                         agent gives its best assessment and the question is
                         surfaced on the Finding for the person to answer later).
        """
        self._llm = llm or LLMClient()
        self._interactive = interactive

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def review(self, document_name: str, document_text: str, document_type: str = "") -> Report:
        logger.info("Extracting clauses from %s", document_name)
        clauses = self.extract_clauses(document_text, document_type=document_type)
        logger.info("Extracted %d clauses", len(clauses))

        findings: list[Finding] = []
        for clause in clauses:
            logger.info("Reviewing clause %s: %s", clause.id, clause.heading)
            findings.append(self.review_clause(clause, document_type=document_type))

        top_concerns = self.synthesize(findings)

        return Report(
            document_name=document_name,
            document_type=document_type,
            top_concerns=top_concerns,
            findings=findings,
        )

    # ------------------------------------------------------------------
    # Phase 1 — extract
    # ------------------------------------------------------------------
    MAX_EXTRACT_RETRIES = 3

    def extract_clauses(self, document_text: str, document_type: str = "") -> list[Clause]:
        type_hint = f"Document type: {document_type}\n\n" if document_type.strip() else ""
        base_message = type_hint + document_text

        last_error: Exception | None = None
        for attempt in range(1, self.MAX_EXTRACT_RETRIES + 1):
            retry_note = (
                f"\n\nYour previous response could not be parsed as JSON: {last_error}. "
                "Respond with ONLY the JSON array — no prose, no markdown fences, "
                "no labels like '[C1]' before the JSON. Start your response with '[' "
                "and end it with ']'."
                if last_error
                else ""
            )
            response = self._llm.chat(
                system=_EXTRACT_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": base_message + retry_note}],
                max_tokens=4000,
            )
            raw = response.text.strip()
            match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
            json_text = match.group(1).strip() if match else raw

            try:
                data = json.loads(json_text)
                return [Clause(id=c["id"], heading=c["heading"], text=c["text"]) for c in data]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                last_error = exc
                logger.warning(
                    "Extraction attempt %d/%d failed to parse: %s",
                    attempt, self.MAX_EXTRACT_RETRIES, exc,
                )

        raise ValueError(
            f"Failed to parse clause extraction output after {self.MAX_EXTRACT_RETRIES} attempts. "
            f"Last error: {last_error}\nRaw: {raw[:500]}"
        )
    # ------------------------------------------------------------------
    # Phase 2 — per-clause review loop
    # ------------------------------------------------------------------

    def review_clause(self, clause: Clause, document_type: str = "") -> Finding:
        type_line = f"Document type: {document_type}\n\n" if document_type.strip() else ""
        messages: list[dict] = [
            {
                "role": "user",
                "content": (
                    f"{type_line}Clause {clause.id} — {clause.heading}\n\n{clause.text}\n\n"
                    "Assess this clause."
                ),
            }
        ]

        finding_data: dict | None = None
        needs_context = False
        pending_question: str | None = None
        clarification: str | None = None
        llm_error: str | None = None

        for turn in range(MAX_TURNS_PER_CLAUSE):
            
            try:
                response: ChatResponse = self._llm.chat(
                system=_REVIEW_SYSTEM_PROMPT,
                messages=list(messages),
                tools=TOOLS,
                )
            except Exception as exc:
                logger.warning("Clause %s: LLM call failed on turn %d: %s", clause.id, turn + 1, exc)
                llm_error = str(exc)
                break
            messages.append(response.to_assistant_message())

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.get("type") != "tool_use":
                    continue
                name = block["name"]
                inputs = block["input"]
                tool_use_id = block["id"]

                if name == "search_reference":
                    result = search_reference(str(inputs.get("query", "")))
                elif name == "ask_user":
                    question = str(inputs.get("question", ""))
                    needs_context = True
                    pending_question = question
                    if self._interactive:
                        result = ask_user(question)
                        clarification = result
                    else:
                        result = ask_user_noninteractive(question)
                elif name == "flag_clause":
                    finding_data = inputs
                    result = "OK: recorded."
                else:
                    result = f"ERROR: unknown tool {name}"

                tool_results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": result}
                )

            messages.append({"role": "user", "content": tool_results})

            if finding_data is not None:
                break

        if finding_data is None:
            if llm_error:
                reasoning = f"Assessment failed due to a provider error: {llm_error}"
            else:
                logger.warning(
                    "Clause %s: flag_clause never called (hit max turns) — defaulting to UNUSUAL", clause.id
                )
                reasoning = "Agent did not reach a conclusion within the turn limit."
            finding_data = {
                "risk": "unusual",
                "plain_english": "Could not be fully assessed automatically — review manually.",
                "reasoning": reasoning,
            }

        return Finding(
            clause_id=clause.id,
            heading=clause.heading,
            clause_text=clause.text,
            risk=RiskLevel(finding_data["risk"]),
            plain_english=finding_data["plain_english"],
            reasoning=finding_data["reasoning"],
            needs_context=needs_context,
            question=pending_question,
            clarification=clarification,
        )

    # ------------------------------------------------------------------
    # Phase 3 — synthesize
    # ------------------------------------------------------------------

    def synthesize(self, findings: list[Finding]) -> list[str]:
        findings_text = "\n".join(
            f"- [{f.risk.value}] {f.heading}: {f.plain_english}" for f in findings
        )
        try:
            response = self._llm.chat(
                system=_SYNTHESIZE_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": findings_text}],
                max_tokens=1000,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Synthesis LLM call failed, falling back to heuristic summary: %s", exc)
            return _heuristic_top_concerns(findings)

        raw = response.text.strip()
        match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
        json_text = match.group(1).strip() if match else raw
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            logger.warning("Failed to parse synthesis output, falling back to raw text")
            return [raw]


def _heuristic_top_concerns(findings: list[Finding]) -> list[str]:
    """Fallback used when the synthesis LLM call itself fails (e.g. rate
    limit). No model call needed — the findings are already computed, so
    just surface the riskiest ones directly rather than losing the report.
    """
    risky = [f for f in findings if f.risk == RiskLevel.RISKY]
    unusual = [f for f in findings if f.risk == RiskLevel.UNUSUAL]

    if risky:
        concerns = [f"{f.heading}: {f.plain_english}" for f in risky[:4]]
        if len(risky) > 4:
            concerns.append(f"...and {len(risky) - 4} more risky clause(s) — see below.")
        return concerns

    if unusual:
        return [f"{f.heading}: {f.plain_english}" for f in unusual[:3]]

    return ["No significant concerns found in this document."]