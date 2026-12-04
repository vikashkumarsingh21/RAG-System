"""
Retrieve top-k relevant chunks from the local ChromaDB store at ./backend/chroma_db.

Usage (CLI test mode):
    python backend/retriever.py --query "How does scaled dot-product attention work?" --top-k 4
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "backend" / "chroma_db"
DEFAULT_COLLECTION = "rag_documents"


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its text, similarity/distance score, and metadata."""

    chunk_id: str
    text: str
    distance: float
    similarity: float
    source: str
    file_type: str
    page: int
    section: str
    chunk_index: int
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_embedding_function():
    from chromadb.utils import embedding_functions

    try:
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        return embedding_functions.DefaultEmbeddingFunction()


def _get_collection(chroma_dir: Path, collection_name: str):
    if not chroma_dir.exists():
        return None
    import chromadb

    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        return client.get_collection(
            name=collection_name,
            embedding_function=_get_embedding_function(),
        )
    except Exception:
        return None


def retrieve_chunks(
    query: str,
    top_k: int = 4,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> list[RetrievedChunk]:
    """Embed query and retrieve top-k chunks with scores and metadata."""
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return []

    collection = _get_collection(chroma_dir, collection_name)
    if collection is None:
        return []

    total_count = collection.count()
    if total_count == 0:
        return []

    n_results = min(top_k, total_count)
    results = collection.query(
        query_texts=[cleaned_query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    retrieved: list[RetrievedChunk] = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        meta = meta or {}
        distance = float(dist)
        similarity = max(0.0, min(1.0, 1.0 - distance))
        retrieved.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=text or "",
                distance=round(distance, 4),
                similarity=round(similarity, 4),
                source=str(meta.get("source", "unknown")),
                file_type=str(meta.get("file_type", "unknown")),
                page=int(meta.get("page", 0) or 0),
                section=str(meta.get("section", "")),
                chunk_index=int(meta.get("chunk_index", 0) or 0),
                token_count=int(meta.get("token_count", 0) or 0),
            )
        )
    return retrieved


def get_collection_summary(
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> dict[str, Any]:
    """Return indexed document and chunk counts from ChromaDB."""
    collection = _get_collection(chroma_dir, collection_name)
    if collection is None:
        return {
            "chroma_exists": chroma_dir.exists(),
            "collection": collection_name,
            "doc_count": 0,
            "chunk_count": 0,
            "documents": [],
        }

    total_chunks = collection.count()
    if total_chunks == 0:
        return {
            "chroma_exists": True,
            "collection": collection_name,
            "doc_count": 0,
            "chunk_count": 0,
            "documents": [],
        }

    data = collection.get(include=["metadatas"])
    by_source: dict[str, dict[str, Any]] = {}
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        source = str(meta.get("source", "unknown"))
        entry = by_source.setdefault(
            source,
            {
                "source": source,
                "file_type": str(meta.get("file_type", "unknown")),
                "chunk_count": 0,
                "total_tokens": 0,
            },
        )
        entry["chunk_count"] += 1
        entry["total_tokens"] += int(meta.get("token_count", 0) or 0)

    documents = sorted(by_source.values(), key=lambda d: d["source"].lower())
    return {
        "chroma_exists": True,
        "collection": collection_name,
        "doc_count": len(documents),
        "chunk_count": total_chunks,
        "documents": documents,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="CLI test mode for ChromaDB chunk retrieval."
    )
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Search query to embed and match against indexed chunks.",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    args = parser.parse_args()

    chunks = retrieve_chunks(
        query=args.query,
        top_k=args.top_k,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
    )
    if not chunks:
        print(
            f"No chunks retrieved from {args.chroma_dir} (collection '{args.collection}'). "
            "Run `python backend/ingest.py` first.",
            file=sys.stderr,
        )
        return 1

    print("=" * 72)
    print(f"QUERY: {args.query}")
    print(f"TOP-{len(chunks)} RETRIEVED CHUNKS")
    print("=" * 72)
    for rank, c in enumerate(chunks, start=1):
        loc = f"page {c.page}" if c.page > 0 else f"section '{c.section}'"
        preview = c.text.replace("\n", " ")[:320]
        print(
            f"\n[{rank}] {c.source} ({loc}, chunk #{c.chunk_index}, {c.token_count} tok) "
            f"| similarity={c.similarity:.4f} | distance={c.distance:.4f}"
        )
        print(f"    {preview}{'...' if len(c.text) > 320 else ''}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
