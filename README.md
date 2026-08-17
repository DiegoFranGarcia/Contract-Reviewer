# Redline

An agentic contract review web app. Drop in a lease, freelance agreement,
offer letter, or ToS, tell it what kind of document it is, and the agent
reads it clause by clause, decides for itself when it needs to search for
context or ask a clarifying question, and produces a plain-English redline —
one colored stripe per clause, right down the margin.

Built as a PoC on agentic AI, separate from my day job. 
Reuses agent-design patterns I work with professionally
— a tool-use loop, verify-before-committing, ask instead of assume,
graceful degradation on failure — applied to a new domain with none of that
platform's code or infrastructure.

## Why this counts as "agentic" and not just an LLM call

The middle phase (clause review) is a real loop, not a single prompt:

1. The model is handed one clause and three tools: `search_reference`,
   `ask_user`, `flag_clause`.
2. It decides on its own whether it's confident enough to flag the clause
   immediately, or whether it needs to search for jurisdiction/industry
   context first, or ask something only the user would know.
3. It can chain multiple tool calls before it's willing to commit.
4. The loop only ends when the model calls `flag_clause` — the same "must
   explicitly signal done" pattern as an agent completing a handoff.

If `flag_clause` is never reached — the model runs out of turns, or the
provider itself fails mid-review — the clause is marked for manual review
with the real reason attached, rather than silently guessing or crashing
the whole document.

In the web app, `ask_user` can't block on a terminal, so it hands the
question back to the model immediately and lets it give its best assessment
— but the question itself is preserved and shown on the clause card, so you
can see exactly where the agent felt it was missing context.

## Setup

```bash
pip install -r requirements.txt
```

**LLM provider — pick one:**

- **Groq (free, default, no credit card).** Get a key at
  [console.groq.com/keys](https://console.groq.com/keys), then:
```bash
  export GROQ_API_KEY=gsk_...
```
- **Anthropic (paid, requires funded Console credits).** Get a key at
  [console.anthropic.com](https://console.anthropic.com), then:
```bash
  export ANTHROPIC_API_KEY=sk-ant-...
  export LLM_PROVIDER=anthropic
```
  (Groq is used by default if `LLM_PROVIDER` isn't set.)

## Run the web app

```bash
python3 -m uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` — drop in `sample_contracts/demo_lease_long.txt`
(or the shorter `sample_lease.txt`) to try it against a real document.

## Run the CLI instead

```bash
python3 -m agent_pack.cli sample_contracts/demo_lease_long.txt -v
# or, to use Anthropic instead of the free default:
python3 -m agent_pack.cli sample_contracts/demo_lease_long.txt --provider anthropic -v
```

Produces `demo_lease_long.review.md`. Unlike the web app, the CLI's
`ask_user` really does pause and wait for your answer in the terminal.

Run tests with:

```bash
python3 tests/run_tests.py
```

## Resilience — what happens when the model misbehaves

Free-tier open models are noisier than a frontier model at structured tool
calling. Two layers of defense, both exercised for real against Groq:

- **Retry once** inside `GroqLLMClient.chat()` — Llama 3.3 occasionally
  emits a malformed tool call instead of a real structured one (a known
  quirk), which Groq's API rejects with `400 tool_use_failed`. That's model
  sampling noise, not a real error — retried once before giving up.
- **Per-clause fallback** in `agent.py` — if a clause's LLM call still fails
  after the retry (or anything else goes wrong mid-loop), that one clause is
  marked "Could not be fully assessed automatically — review manually" with
  the actual error in its reasoning, and the rest of the document still
  gets reviewed normally. One bad clause doesn't take down the whole report.
- `app.py` also catches any unexpected failure at the request level and
  returns a real error message instead of an opaque 500.

## What's actually been verified vs. what needs a real run

All 14 unit tests pass against scripted fake LLM responses — no API key
needed. Verified end-to-end against the real Groq API, including catching
and fixing a real `tool_use_failed` crash that only showed up under live
model behavior (fixed by the retry + fallback logic above, not by hiding
the error).

## Known rough edges (PoC, not production)

- `search_reference` scrapes DuckDuckGo's HTML endpoint with a regex — good
  enough to demonstrate the agent deciding to search, not a real search API
  integration. Swap in Brave Search/Serper for anything real.
- Clause extraction is a single structured call, not itself a loop — fine
  for a lease-length document, would need chunking for something much
  longer.
- No auth, no persistence, no rate limiting — meant to run on localhost for
  a demo, not to be deployed publicly as-is.
- 5 MB upload cap and .txt/.pdf only, enforced both client- and server-side.
- Free-tier providers (Groq) are noisier than paid frontier models at
  strict structured output — the resilience layer above exists specifically
  because of this tradeoff.