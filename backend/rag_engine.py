"""
RAG and No-RAG generation engine supporting Gemini and OpenAI providers.

Modes:
    - "rag": Injects only the retrieved chunks with strict grounding and citation rules.
    - "no_rag": Calls the same LLM directly with only the user question and zero document context.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import time
from typing import Literal

from dotenv import load_dotenv
import httpx

from backend.retriever import RetrievedChunk, retrieve_chunks

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

RAG_SYSTEM_PROMPT = """You are a precise research assistant answering questions strictly from the provided source excerpts.

Rules:
1. Answer ONLY using facts explicitly stated in the provided Context Excerpts.
2. Cite your sources inline using bracketed numbers like [1] or [2] matching the excerpt numbers.
3. If the provided excerpts do not contain enough information to answer the question, state clearly: "The indexed documents do not contain sufficient information to answer this question."
4. Do not fabricate citations, page numbers, or external facts."""

NO_RAG_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question directly and concisely."
)


@dataclass
class GenerationResult:
    """Output of a single RAG or No-RAG generation call."""

    mode: Literal["rag", "no_rag"]
    answer: str
    provider: str
    model: str
    latency_ms: int
    chunks: list[RetrievedChunk]


def resolve_llm_config() -> tuple[str, str, str]:
    """Return (provider, api_key, model) based on environment variables."""
    preferred = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    openai_model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL

    if preferred == "gemini":
        return ("gemini", gemini_key, gemini_model) if gemini_key else ("none", "", "unconfigured")
    if preferred == "openai":
        return ("openai", openai_key, openai_model) if openai_key else ("none", "", "unconfigured")

    if gemini_key:
        return ("gemini", gemini_key, gemini_model)
    if openai_key:
        return ("openai", openai_key, openai_model)
    return ("none", "", "unconfigured")


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        loc = f"Page {chunk.page}" if chunk.page > 0 else f"Section: {chunk.section}"
        blocks.append(
            f"[{idx}] Source: {chunk.source} | {loc} | Chunk #{chunk.chunk_index}\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _call_gemini(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts") or []
    return "".join(part.get("text", "") for part in parts).strip()


def _call_openai(api_key: str, model: str, system_prompt: str, user_prompt: str) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI returned no choices: {data}")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def _extractive_fallback(question: str, chunks: list[RetrievedChunk], mode: str) -> str:
    """Provide a transparent local response when no LLM API key is configured."""
    if mode == "no_rag":
        return (
            "[No LLM API key configured] Add GEMINI_API_KEY or OPENAI_API_KEY to .env "
            "to generate an ungrounded baseline answer."
        )
    if not chunks:
        return (
            "No matching chunks were found in ChromaDB. "
            "Run `python backend/ingest.py` or add documents to ./data/docs/."
        )
    lines = [
        "[Extractive fallback — set GEMINI_API_KEY or OPENAI_API_KEY in .env for synthesized answers]",
        f"Top retrieved passages for: \"{question}\"",
        "",
    ]
    for idx, c in enumerate(chunks, start=1):
        loc = f"p. {c.page}" if c.page > 0 else c.section
        snippet = c.text.replace("\n", " ")[:280].strip()
        lines.append(f"[{idx}] {c.source} ({loc}, sim={c.similarity:.2f}): {snippet}...")
    return "\n".join(lines)


def generate_answer(
    question: str,
    mode: Literal["rag", "no_rag"] = "rag",
    top_k: int = 4,
    pre_retrieved_chunks: list[RetrievedChunk] | None = None,
) -> GenerationResult:
    """Generate an answer in either 'rag' (grounded) or 'no_rag' (context-free) mode."""
    start = time.perf_counter()
    provider, api_key, model = resolve_llm_config()

    if mode == "rag":
        chunks = (
            pre_retrieved_chunks
            if pre_retrieved_chunks is not None
            else retrieve_chunks(question, top_k=top_k)
        )
        if not chunks:
            elapsed = int((time.perf_counter() - start) * 1000)
            return GenerationResult(
                mode="rag",
                answer=(
                    "The indexed documents do not contain sufficient information to answer "
                    "this question (no matching chunks were retrieved)."
                ),
                provider=provider,
                model=model,
                latency_ms=elapsed,
                chunks=[],
            )

        context_text = _format_context(chunks)
        system_prompt = RAG_SYSTEM_PROMPT
        user_prompt = (
            f"Context Excerpts:\n\n{context_text}\n\n"
            f"Question: {question}\n\n"
            "Answer strictly from the Context Excerpts above and cite sources inline (e.g., [1]):"
        )
    else:
        chunks = []
        system_prompt = NO_RAG_SYSTEM_PROMPT
        user_prompt = question

    if provider == "gemini":
        answer = _call_gemini(api_key, model, system_prompt, user_prompt)
    elif provider == "openai":
        answer = _call_openai(api_key, model, system_prompt, user_prompt)
    else:
        provider = "extractive_fallback"
        model = "local-extractive"
        answer = _extractive_fallback(question, chunks, mode)

    elapsed = int((time.perf_counter() - start) * 1000)
    return GenerationResult(
        mode=mode,
        answer=answer,
        provider=provider,
        model=model,
        latency_ms=elapsed,
        chunks=chunks,
    )
