"""
FastAPI backend for the Editorial RAG workspace.

Run locally:
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
from pydantic import BaseModel, Field

from backend.ingest import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_DOCS_DIR,
    chunk_units,
    load_corpus,
    persist_to_chromadb,
)
from backend.rag_engine import generate_answer, resolve_llm_config
from backend.retriever import get_collection_summary, retrieve_chunks

app = FastAPI(
    title="Editorial RAG API",
    version="1.0.0",
    description="Grounded retrieval-augmented generation API backed by ChromaDB.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer.")
    top_k: int = Field(default=4, ge=1, le=20, description="Number of chunks to retrieve.")
    mode: Literal["rag", "no_rag", "compare"] = Field(
        default="rag",
        description="rag (grounded), no_rag (zero context), or compare (both).",
    )


class IngestRequest(BaseModel):
    reset: bool = Field(
        default=True,
        description="Reset the ChromaDB collection before re-indexing ./data/docs/.",
    )


@app.get("/api/health")
def health() -> dict[str, Any]:
    summary = get_collection_summary()
    provider, _, model = resolve_llm_config()
    return {
        "status": "ok",
        "chroma_exists": summary["chroma_exists"],
        "collection": summary["collection"],
        "doc_count": summary["doc_count"],
        "chunk_count": summary["chunk_count"],
        "llm_provider": provider,
        "llm_model": model,
        "llm_configured": provider != "none",
    }


@app.get("/api/docs-summary")
def docs_summary() -> dict[str, Any]:
    summary = get_collection_summary()
    docs_dir_files = (
        sorted(
            p.relative_to(DEFAULT_DOCS_DIR).as_posix()
            for p in DEFAULT_DOCS_DIR.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in {".pdf", ".md", ".txt"}
        )
        if DEFAULT_DOCS_DIR.exists()
        else []
    )
    return {
        "doc_count": summary["doc_count"],
        "chunk_count": summary["chunk_count"],
        "documents": summary["documents"],
        "source_files_on_disk": docs_dir_files,
    }


@app.post("/api/ingest")
def ingest_corpus(payload: IngestRequest | None = None) -> dict[str, Any]:
    reset = payload.reset if payload is not None else True
    try:
        units = load_corpus(DEFAULT_DOCS_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not units:
        raise HTTPException(
            status_code=400,
            detail=f"No supported documents (.pdf, .md, .txt) found in {DEFAULT_DOCS_DIR}.",
        )

    chunks = chunk_units(units)
    total_stored = persist_to_chromadb(
        chunks,
        chroma_dir=Path(DEFAULT_CHROMA_DIR),
        collection_name=DEFAULT_COLLECTION,
        reset=reset,
    )
    summary = get_collection_summary()
    return {
        "status": "indexed",
        "doc_count": summary["doc_count"],
        "chunk_count": total_stored,
        "documents": summary["documents"],
    }


@app.post("/api/query")
def query_rag(payload: QueryRequest) -> dict[str, Any]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        if payload.mode == "compare":
            chunks = retrieve_chunks(question, top_k=payload.top_k)
            rag_res = generate_answer(
                question=question,
                mode="rag",
                top_k=payload.top_k,
                pre_retrieved_chunks=chunks,
            )
            no_rag_res = generate_answer(
                question=question,
                mode="no_rag",
                top_k=payload.top_k,
            )
            return {
                "question": question,
                "mode": "compare",
                "top_k": payload.top_k,
                "rag": {
                    "answer": rag_res.answer,
                    "provider": rag_res.provider,
                    "model": rag_res.model,
                    "latency_ms": rag_res.latency_ms,
                },
                "no_rag": {
                    "answer": no_rag_res.answer,
                    "provider": no_rag_res.provider,
                    "model": no_rag_res.model,
                    "latency_ms": no_rag_res.latency_ms,
                },
                "chunks": [c.to_dict() for c in rag_res.chunks],
            }

        result = generate_answer(
            question=question,
            mode=payload.mode,
            top_k=payload.top_k,
        )
        return {
            "question": question,
            "mode": result.mode,
            "top_k": payload.top_k,
            "answer": result.answer,
            "provider": result.provider,
            "model": result.model,
            "latency_ms": result.latency_ms,
            "chunks": [c.to_dict() for c in result.chunks],
        }
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream LLM API error ({exc.response.status_code}): {exc.response.text[:300]}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}") from exc
