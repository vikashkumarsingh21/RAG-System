"""
Download 3 real, public-domain / open-access documents into ./data/docs/
covering PDF, Markdown, and plain text formats (~60 pages total).

Usage:
    python backend/fetch_sample_docs.py
    python backend/fetch_sample_docs.py --force
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "docs"

SAMPLE_DOCUMENTS = [
    {
        "filename": "attention_is_all_you_need.pdf",
        "url": "https://arxiv.org/pdf/1706.03762",
        "description": "Vaswani et al. (2017) — Attention Is All You Need (15-page open-access PDF)",
        "min_bytes": 100_000,
    },
    {
        "filename": "elements_of_style.txt",
        "url": "https://www.gutenberg.org/cache/epub/37134/pg37134.txt",
        "description": "William Strunk Jr. — The Elements of Style (Project Gutenberg public-domain TXT)",
        "min_bytes": 20_000,
    },
    {
        "filename": "rfc8259_json_spec.txt",
        "url": "https://www.rfc-editor.org/rfc/rfc8259.txt",
        "description": "IETF RFC 8259 — The JSON Data Interchange Format (16-page open standard TXT)",
        "min_bytes": 15_000,
    },
    {
        "filename": "fastapi_readme.md",
        "url": "https://raw.githubusercontent.com/fastapi/fastapi/master/README.md",
        "description": "FastAPI Documentation Overview (MIT-licensed Markdown)",
        "min_bytes": 10_000,
    },
]


def fetch_documents(docs_dir: Path, force: bool = False) -> int:
    """Download sample documents into docs_dir. Returns number of files downloaded or present."""
    docs_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "EditorialRAG-CorpusFetcher/1.0"}
    ready_count = 0

    with httpx.Client(timeout=30.0, follow_redirects=True, headers=headers) as client:
        for doc in SAMPLE_DOCUMENTS:
            target = docs_dir / doc["filename"]
            if target.exists() and not force and target.stat().st_size >= doc["min_bytes"]:
                print(f"[skip] {doc['filename']} already exists ({target.stat().st_size:,} bytes)")
                ready_count += 1
                continue

            print(f"[fetch] {doc['description']}")
            print(f"        URL: {doc['url']}")
            try:
                response = client.get(doc["url"])
                response.raise_for_status()
            except httpx.HTTPError as exc:
                print(f"[error] Failed to download {doc['filename']}: {exc}", file=sys.stderr)
                continue

            content = response.content
            if len(content) < doc["min_bytes"]:
                print(
                    f"[warn] Downloaded {doc['filename']} is smaller than expected "
                    f"({len(content):,} bytes < {doc['min_bytes']:,} bytes).",
                    file=sys.stderr,
                )

            target.write_bytes(content)
            print(f"[saved] {target} ({len(content):,} bytes)")
            ready_count += 1

    return ready_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch public-domain and open-access sample documents into ./data/docs/."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_DOCS_DIR,
        help=f"Destination directory (default: {DEFAULT_DOCS_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist.",
    )
    args = parser.parse_args()

    ready = fetch_documents(args.docs_dir, force=args.force)
    print(f"\nCorpus ready: {ready}/{len(SAMPLE_DOCUMENTS)} sample documents in {args.docs_dir}")
    return 0 if ready > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
