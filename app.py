"""
Redline web app — FastAPI backend.

Serves the static frontend and exposes POST /api/review, which runs the
RedlineAgent (non-interactive mode — see agent_pack/tools.py) against an
uploaded document and returns the report as JSON.

Run locally:
    export ANTHROPIC_API_KEY=sk-ant-...
    pip install -r requirements.txt
    uvicorn app:app --reload
Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
import os

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from agent_pack.agent import RedlineAgent
from agent_pack.llm import LLMClient
from agent_pack.groq_llm import GroqLLMClient
from agent_pack.cerebras_llm import CerebrasLLMClient
from agent_pack.foundry_local_llm import FoundryLocalLLMClient

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("agent_pack.app")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Redline")

# Permissive CORS for local dev — this is a PoC meant to run on localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB — plenty for a lease/ToS, keeps the demo safe
ALLOWED_EXTENSIONS = {".txt", ".pdf"}


def _extract_text(filename: str, raw: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise HTTPException(500, "Server is missing pypdf — pip install pypdf") from exc
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unexpected failure reviewing %s", file.filename)
            raise HTTPException(502, f"The review failed unexpectedly: {exc}") from exc
    # .txt (and anything else we accept) — decode as text
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _make_llm_client():
    """Picks the LLM provider based on LLM_PROVIDER env var.
    'cerebras' (free, no card, ~1M tokens/day, default), 'groq' (free, no
    card, ~100k tokens/day), or 'anthropic' (paid Console credits).
    """
    provider = os.environ.get("LLM_PROVIDER", "cerebras").lower()
    if provider == "anthropic":
        return LLMClient()
    if provider == "groq":
        return GroqLLMClient()
    if provider == "cerebras":
        return CerebrasLLMClient()
    if provider == "foundry-local":
        return FoundryLocalLLMClient()
    raise HTTPException(500, f"Unknown LLM_PROVIDER '{provider}' — use 'cerebras', 'groq', or 'anthropic'.")

@app.post("/api/review")
async def review_document(
    file: UploadFile = File(...),
    document_type: str = Form(default=""),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{suffix}'. Upload a .txt or .pdf.")

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(400, "File too large — 5 MB limit for this PoC.")
    if not raw:
        raise HTTPException(400, "Uploaded file is empty.")

    text = _extract_text(file.filename or "document", raw)
    if not text.strip():
        raise HTTPException(400, "Could not extract any text from this file.")

    try:
        llm = _make_llm_client()
    except RuntimeError as exc:
        # Most likely the relevant API key isn't set on the server.
        raise HTTPException(500, str(exc)) from exc

    agent = RedlineAgent(llm=llm, interactive=False)

    try:
        logger.info("Reviewing %s (%s)", file.filename, document_type or "type not specified")
        report = agent.review(
            document_name=file.filename or "document",
            document_text=text,
            document_type=document_type,
        )
    except ValueError as exc:
        # Extraction/synthesis JSON parsing failure — surface it plainly rather
        # than a raw 500, since this is the failure mode most likely to happen
        # against a real model on a messy document.
        raise HTTPException(502, f"The agent had trouble parsing this document: {exc}") from exc

    return JSONResponse(report.to_dict())


@app.get("/api/health")
async def health():
    return {"status": "ok"}


# Serve the frontend last so /api/* routes above take priority.
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")