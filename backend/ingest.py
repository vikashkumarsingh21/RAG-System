"""
Ingest PDF, Markdown, and plain text documents from ./data/docs/,
chunk them at ~500 tokens (~100 tokens overlap) while preserving
source, page/section, and chunk_index metadata, and persist
embeddings in a local ChromaDB store at ./backend/chroma_db.

Usage:
    python backend/ingest.py
    python backend/ingest.py --dry-run
    python backend/ingest.py --reset
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import sys
from typing import Iterable

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS_DIR = PROJECT_ROOT / "data" / "docs"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "backend" / "chroma_db"
DEFAULT_COLLECTION = "rag_documents"
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}

TARGET_TOKENS = 500
MAX_TOKENS = 750
MIN_TOKENS = 250
OVERLAP_TOKENS = 100

_ENCODING = None
_ENCODING_CHECKED = False


def _get_encoding():
    """Lazy-load tiktoken cl100k_base if cached/reachable, else return None."""
    global _ENCODING, _ENCODING_CHECKED
    if _ENCODING_CHECKED:
        return _ENCODING
    _ENCODING_CHECKED = True
    try:
        import tiktoken

        _ENCODING = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _ENCODING = None
    return _ENCODING


@dataclass
class DocumentUnit:
    """A raw extracted page (PDF) or section (Markdown/TXT) before chunking."""

    text: str
    source: str
    file_type: str
    page: int
    section: str


@dataclass
class TextChunk:
    """A token-bounded chunk with provenance metadata."""

    chunk_id: str
    text: str
    source: str
    file_type: str
    page: int
    section: str
    chunk_index: int
    token_count: int


def count_tokens(text: str) -> int:
    """Return exact cl100k_base token count, or a calibrated word-based estimate offline."""
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text, disallowed_special=()))
    words = len(re.findall(r"\S+", text))
    return max(1, int(round(words * 1.33))) if words else 0


def normalize_text(text: str) -> str:
    """Clean control characters and collapse excessive blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: Path, docs_dir: Path) -> list[DocumentUnit]:
    """Extract text page-by-page from a PDF file."""
    reader = PdfReader(str(path))
    rel_source = path.relative_to(docs_dir).as_posix()
    units: list[DocumentUnit] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = normalize_text(raw_text)
        if not cleaned:
            continue
        units.append(
            DocumentUnit(
                text=cleaned,
                source=rel_source,
                file_type="pdf",
                page=idx,
                section=f"Page {idx}",
            )
        )
    return units


def load_markdown_or_text(path: Path, docs_dir: Path) -> list[DocumentUnit]:
    """Load Markdown or plain text, splitting on headings to preserve section metadata."""
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    cleaned = normalize_text(raw_text)
    if not cleaned:
        return []

    rel_source = path.relative_to(docs_dir).as_posix()
    ext = path.suffix.lower().lstrip(".")
    heading_pattern = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
    rfc_section_pattern = re.compile(r"^(\d+(?:\.\d+)*\.\s+[A-Z][^\n]{2,80})$")

    units: list[DocumentUnit] = []
    current_section = "Introduction"
    current_lines: list[str] = []

    for line in cleaned.split("\n"):
        md_match = heading_pattern.match(line)
        rfc_match = rfc_section_pattern.match(line) if ext == "txt" else None
        if md_match or rfc_match:
            body = normalize_text("\n".join(current_lines))
            if body:
                units.append(
                    DocumentUnit(
                        text=body,
                        source=rel_source,
                        file_type=ext,
                        page=0,
                        section=current_section,
                    )
                )
            current_section = (
                md_match.group(2).strip() if md_match else rfc_match.group(1).strip()
            )
            current_lines = [line]
        else:
            current_lines.append(line)

    trailing = normalize_text("\n".join(current_lines))
    if trailing:
        units.append(
            DocumentUnit(
                text=trailing,
                source=rel_source,
                file_type=ext,
                page=0,
                section=current_section,
            )
        )
    return units


def load_corpus(docs_dir: Path) -> list[DocumentUnit]:
    """Discover and load all supported files under docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(
        p
        for p in docs_dir.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    all_units: list[DocumentUnit] = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            all_units.extend(load_pdf(path, docs_dir))
        else:
            all_units.extend(load_markdown_or_text(path, docs_dir))
    return all_units


def _split_oversized_unit(text: str, max_tokens: int) -> list[str]:
    """Split a paragraph or sentence that exceeds max_tokens on clean boundaries."""
    if count_tokens(text) <= max_tokens:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        parts: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for sent in sentences:
            sent_tokens = count_tokens(sent)
            if sent_tokens > max_tokens:
                if buf:
                    parts.append(" ".join(buf))
                    buf = []
                    buf_tokens = 0
                parts.extend(_split_by_tokens(sent, max_tokens))
            elif buf_tokens + sent_tokens > max_tokens and buf:
                parts.append(" ".join(buf))
                buf = [sent]
                buf_tokens = sent_tokens
            else:
                buf.append(sent)
                buf_tokens += sent_tokens
        if buf:
            parts.append(" ".join(buf))
        return parts

    return _split_by_tokens(text, max_tokens)


def _split_by_tokens(text: str, max_tokens: int) -> list[str]:
    """Fallback token-level split for unbroken strings."""
    enc = _get_encoding()
    if enc is not None:
        tokens = enc.encode(text, disallowed_special=())
        slices: list[str] = []
        for start in range(0, len(tokens), max_tokens):
            chunk_tokens = tokens[start : start + max_tokens]
            slices.append(enc.decode(chunk_tokens).strip())
        return [s for s in slices if s]

    words = text.split()
    words_per_slice = max(1, int(max_tokens / 1.33))
    return [
        " ".join(words[i : i + words_per_slice]).strip()
        for i in range(0, len(words), words_per_slice)
        if words[i : i + words_per_slice]
    ]


def _take_overlap_tail(segments: list[str], overlap_tokens: int) -> list[str]:
    """Select trailing segments totaling at most overlap_tokens for chunk overlap."""
    if overlap_tokens <= 0 or not segments:
        return []
    enc = _get_encoding()
    tail: list[str] = []
    total = 0
    for seg in reversed(segments):
        seg_tokens = count_tokens(seg)
        if total + seg_tokens > overlap_tokens and tail:
            break
        if seg_tokens > overlap_tokens and not tail:
            if enc is not None:
                tokens = enc.encode(seg, disallowed_special=())
                tail_text = enc.decode(tokens[-overlap_tokens:]).strip()
            else:
                words = seg.split()
                keep_words = max(1, int(overlap_tokens / 1.33))
                tail_text = " ".join(words[-keep_words:]).strip()
            if tail_text:
                tail.append(tail_text)
            break
        tail.append(seg)
        total += seg_tokens
        if total >= overlap_tokens:
            break
    tail.reverse()
    return tail


def chunk_units(
    units: Iterable[DocumentUnit],
    target_tokens: int = TARGET_TOKENS,
    max_tokens: int = MAX_TOKENS,
    min_tokens: int = MIN_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[TextChunk]:
    """Chunk DocumentUnits into overlapping, token-calibrated TextChunks."""
    chunks: list[TextChunk] = []
    per_source_counter: dict[str, int] = {}

    for unit in units:
        raw_paragraphs = [p.strip() for p in unit.text.split("\n\n") if p.strip()]
        segments: list[str] = []
        for para in raw_paragraphs:
            segments.extend(_split_oversized_unit(para, max_tokens=max_tokens))

        if not segments:
            continue

        unit_chunks: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for seg in segments:
            seg_tokens = count_tokens(seg)
            would_exceed_target = current_tokens + seg_tokens > target_tokens
            would_exceed_max = current_tokens + seg_tokens > max_tokens

            if current and (would_exceed_max or (would_exceed_target and current_tokens >= min_tokens)):
                unit_chunks.append("\n\n".join(current))
                overlap = _take_overlap_tail(current, overlap_tokens)
                current = overlap + [seg]
                current_tokens = count_tokens("\n\n".join(current))
            else:
                current.append(seg)
                current_tokens = count_tokens("\n\n".join(current))

        if current:
            trailing_text = "\n\n".join(current)
            trailing_tokens = count_tokens(trailing_text)
            if (
                unit_chunks
                and trailing_tokens < min_tokens // 2
                and count_tokens(unit_chunks[-1]) + trailing_tokens <= max_tokens
            ):
                unit_chunks[-1] = f"{unit_chunks[-1]}\n\n{trailing_text}"
            else:
                unit_chunks.append(trailing_text)

        for chunk_text in unit_chunks:
            idx = per_source_counter.get(unit.source, 0)
            per_source_counter[unit.source] = idx + 1
            digest = hashlib.sha1(f"{unit.source}:{idx}".encode("utf-8")).hexdigest()[:12]
            chunks.append(
                TextChunk(
                    chunk_id=f"{digest}_{idx}",
                    text=chunk_text,
                    source=unit.source,
                    file_type=unit.file_type,
                    page=unit.page,
                    section=unit.section,
                    chunk_index=idx,
                    token_count=count_tokens(chunk_text),
                )
            )

    return chunks


def persist_to_chromadb(
    chunks: list[TextChunk],
    chroma_dir: Path,
    collection_name: str,
    reset: bool = False,
    batch_size: int = 100,
) -> int:
    """Embed and persist chunks into a local ChromaDB collection."""
    import chromadb
    from chromadb.utils import embedding_functions

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    try:
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception:
        embed_fn = embedding_functions.DefaultEmbeddingFunction()

    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "source": c.source,
                    "file_type": c.file_type,
                    "page": c.page,
                    "section": c.section,
                    "chunk_index": c.chunk_index,
                    "token_count": c.token_count,
                }
                for c in batch
            ],
        )

    return collection.count()


def print_stats_and_samples(chunks: list[TextChunk], sample_count: int = 4) -> None:
    """Print corpus statistics and representative chunks for manual boundary inspection."""
    if not chunks:
        print("No chunks generated.")
        return

    token_counts = [c.token_count for c in chunks]
    by_source: dict[str, int] = {}
    for c in chunks:
        by_source[c.source] = by_source.get(c.source, 0) + 1

    print("=" * 72)
    print("INGESTION & CHUNKING SUMMARY")
    print("=" * 72)
    print(f"Total documents : {len(by_source)}")
    print(f"Total chunks    : {len(chunks)}")
    print(
        f"Token stats     : min={min(token_counts)}, "
        f"avg={sum(token_counts) / len(token_counts):.1f}, "
        f"max={max(token_counts)}"
    )
    print("\nChunks per source:")
    for src, count in sorted(by_source.items()):
        print(f"  - {src}: {count} chunks")

    print("\n" + "-" * 72)
    print("SAMPLE CHUNKS (Boundary Inspection)")
    print("-" * 72)
    step = max(1, len(chunks) // sample_count)
    samples = [chunks[i] for i in range(0, len(chunks), step)][:sample_count]
    for c in samples:
        loc = f"page {c.page}" if c.page > 0 else f"section '{c.section}'"
        preview = c.text.replace("\n", " ")
        head = preview[:220]
        tail = preview[-180:] if len(preview) > 220 else ""
        print(
            f"\n[Chunk #{c.chunk_index} | {c.source} | {loc} | {c.token_count} tokens]"
        )
        print(f"  START: {head}...")
        if tail:
            print(f"  END  : ...{tail}")
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingest documents from ./data/docs/ into local ChromaDB."
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    parser.add_argument("--overlap-tokens", type=int, default=OVERLAP_TOKENS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load, chunk, and print stats without writing to ChromaDB.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the ChromaDB collection before upserting.",
    )
    args = parser.parse_args()

    units = load_corpus(args.docs_dir)
    if not units:
        print(
            f"No supported documents (.pdf, .md, .txt) found in {args.docs_dir}.\n"
            "Run `python backend/fetch_sample_docs.py` first or add your own files.",
            file=sys.stderr,
        )
        return 1

    chunks = chunk_units(
        units,
        target_tokens=args.target_tokens,
        overlap_tokens=args.overlap_tokens,
    )
    print_stats_and_samples(chunks)

    if args.dry_run:
        print("\n[dry-run] Skipped ChromaDB persistence.")
        return 0

    total_stored = persist_to_chromadb(
        chunks,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        reset=args.reset,
    )
    print(
        f"\nPersisted {len(chunks)} chunks to ChromaDB at {args.chroma_dir} "
        f"(collection '{args.collection}', total records: {total_stored})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
