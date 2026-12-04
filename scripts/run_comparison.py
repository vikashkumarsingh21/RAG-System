"""
Run a document-specific question through both RAG (grounded) and No-RAG
(zero-context) modes, print both outputs alongside retrieved chunks, and
save a formatted Markdown comparison report.

Usage:
    python scripts/run_comparison.py
    python scripts/run_comparison.py --question "Your question" --top-k 4
    python scripts/run_comparison.py --output docs/comparison_report.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rag_engine import generate_answer
from backend.retriever import retrieve_chunks

DEFAULT_QUESTION = (
    "According to the indexed documents, what exact values does the Transformer "
    "base model use for h, d_k, and d_v in Multi-Head Attention, and what does "
    "RFC 8259 Section 4 state about duplicate names in a JSON object?"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "comparison_report.md"


def format_markdown_report(
    question: str,
    top_k: int,
    rag_res,
    no_rag_res,
) -> str:
    """Format the comparison output as a clean Markdown document."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# With RAG vs. Without RAG — Comparison Report",
        "",
        f"- **Generated**: {timestamp}",
        f"- **Question**: `{question}`",
        f"- **Top-K**: `{top_k}`",
        f"- **RAG Provider / Model**: `{rag_res.provider}` / `{rag_res.model}` ({rag_res.latency_ms} ms)",
        f"- **No-RAG Provider / Model**: `{no_rag_res.provider}` / `{no_rag_res.model}` ({no_rag_res.latency_ms} ms)",
        "",
        "## 1. With RAG (Grounded in Retrieved Chunks)",
        "",
        rag_res.answer,
        "",
        "## 2. Without RAG (Zero Document Context)",
        "",
        no_rag_res.answer,
        "",
        "## 3. Retrieved Chunks Passed to Prompt",
        "",
    ]
    for rank, c in enumerate(rag_res.chunks, start=1):
        loc = f"Page {c.page}" if c.page > 0 else c.section
        lines.extend(
            [
                f"### [{rank}] `{c.source}` ({loc}, chunk #{c.chunk_index}, sim={c.similarity:.4f}, {c.token_count} tokens)",
                "",
                "```text",
                c.text,
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare RAG vs. No-RAG responses on a document-specific question."
    )
    parser.add_argument("--question", type=str, default=DEFAULT_QUESTION)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    chunks = retrieve_chunks(args.question, top_k=args.top_k)
    if not chunks:
        print(
            "No chunks found in ./backend/chroma_db.\n"
            "Run `python backend/fetch_sample_docs.py` and `python backend/ingest.py` first.",
            file=sys.stderr,
        )
        return 1

    rag_res = generate_answer(
        question=args.question,
        mode="rag",
        top_k=args.top_k,
        pre_retrieved_chunks=chunks,
    )
    no_rag_res = generate_answer(
        question=args.question,
        mode="no_rag",
        top_k=args.top_k,
    )

    print("=" * 72)
    print(f"QUESTION: {args.question}")
    print("=" * 72)
    print(f"\n[WITH RAG | {rag_res.provider}/{rag_res.model} | {rag_res.latency_ms} ms]")
    print("-" * 72)
    print(rag_res.answer)

    print(f"\n[WITHOUT RAG | {no_rag_res.provider}/{no_rag_res.model} | {no_rag_res.latency_ms} ms]")
    print("-" * 72)
    print(no_rag_res.answer)

    print("\n[RETRIEVED CHUNKS]")
    print("-" * 72)
    for rank, c in enumerate(rag_res.chunks, start=1):
        loc = f"p. {c.page}" if c.page > 0 else c.section
        preview = c.text.replace("\n", " ")[:220]
        print(f"[{rank}] {c.source} ({loc}) | sim={c.similarity:.4f} | {preview}...")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = format_markdown_report(args.question, args.top_k, rag_res, no_rag_res)
    args.output.write_text(report, encoding="utf-8")
    print(f"\nSaved formatted comparison report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
