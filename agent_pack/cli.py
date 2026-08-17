"""
CLI entrypoint for Redline.

Usage:
    python -m agent_pack.cli path/to/contract.txt
    python -m agent_pack.cli path/to/contract.pdf --out review.md
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from agent_pack.agent import RedlineAgent
from agent_pack.llm import LLMClient


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "Reading PDFs requires pypdf: pip install pypdf"
            ) from exc
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Redline — agentic contract review")
    parser.add_argument("document", type=Path, help="Path to a .txt or .pdf contract")
    parser.add_argument("--out", type=Path, default=None, help="Output markdown path (default: <document>.review.md)")
    parser.add_argument("--model", type=str, default=None, help="Override the default model")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show progress logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
    )

    if not args.document.exists():
        print(f"File not found: {args.document}", file=sys.stderr)
        sys.exit(1)

    text = read_document(args.document)
    if not text.strip():
        print("Document appears to be empty or unreadable.", file=sys.stderr)
        sys.exit(1)

    llm = LLMClient(model=args.model) if args.model else LLMClient()
    agent = RedlineAgent(llm=llm)

    print(f"Reviewing {args.document.name}...")
    report = agent.review(document_name=args.document.name, document_text=text)

    out_path = args.out or args.document.with_suffix(".review.md")
    out_path.write_text(report.to_markdown(), encoding="utf-8")

    print(f"\nDone. {len(report.findings)} clauses reviewed.")
    risky = sum(1 for f in report.findings if f.risk.value == "risky")
    unusual = sum(1 for f in report.findings if f.risk.value == "unusual")
    print(f"  {risky} risky, {unusual} unusual, {len(report.findings) - risky - unusual} standard")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()