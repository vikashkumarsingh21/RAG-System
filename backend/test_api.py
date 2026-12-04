"""
Verification script for FastAPI endpoints in backend/main.py.

Usage:
    python backend/test_api.py
"""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.main import app
from backend.retriever import RetrievedChunk


def run_verification() -> None:
    client = TestClient(app)

    # 1. Health endpoint
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200, f"Health failed: {health_resp.text}"
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    print(f"[PASS] GET /api/health -> {health_data}")

    # 2. Docs summary endpoint
    summary_resp = client.get("/api/docs-summary")
    assert summary_resp.status_code == 200, f"Docs summary failed: {summary_resp.text}"
    summary_data = summary_resp.json()
    assert "doc_count" in summary_data and "chunk_count" in summary_data
    print(f"[PASS] GET /api/docs-summary -> doc_count={summary_data['doc_count']}, chunk_count={summary_data['chunk_count']}")

    # 3. Query endpoint (rag, no_rag, compare) with deterministic mock chunks
    sample_chunks = [
        RetrievedChunk(
            chunk_id="test_0",
            text="Scaled dot-product attention computes softmax(QK^T / sqrt(d_k))V.",
            distance=0.12,
            similarity=0.88,
            source="attention_is_all_you_need.pdf",
            file_type="pdf",
            page=4,
            section="Page 4",
            chunk_index=5,
            token_count=18,
        )
    ]

    with patch("backend.rag_engine.retrieve_chunks", return_value=sample_chunks), patch(
        "backend.main.retrieve_chunks", return_value=sample_chunks
    ):
        rag_resp = client.post(
            "/api/query",
            json={"question": "How is scaled dot-product attention computed?", "top_k": 4, "mode": "rag"},
        )
        assert rag_resp.status_code == 200, f"RAG query failed: {rag_resp.text}"
        rag_data = rag_resp.json()
        assert rag_data["mode"] == "rag"
        assert len(rag_data["chunks"]) == 1
        print(f"[PASS] POST /api/query (mode=rag) -> provider={rag_data['provider']}, chunks={len(rag_data['chunks'])}")

        no_rag_resp = client.post(
            "/api/query",
            json={"question": "How is scaled dot-product attention computed?", "mode": "no_rag"},
        )
        assert no_rag_resp.status_code == 200, f"No-RAG query failed: {no_rag_resp.text}"
        no_rag_data = no_rag_resp.json()
        assert no_rag_data["mode"] == "no_rag"
        assert no_rag_data["chunks"] == []
        print(f"[PASS] POST /api/query (mode=no_rag) -> provider={no_rag_data['provider']}, chunks=0")

        cmp_resp = client.post(
            "/api/query",
            json={"question": "How is scaled dot-product attention computed?", "top_k": 4, "mode": "compare"},
        )
        assert cmp_resp.status_code == 200, f"Compare query failed: {cmp_resp.text}"
        cmp_data = cmp_resp.json()
        assert cmp_data["mode"] == "compare"
        assert "rag" in cmp_data and "no_rag" in cmp_data and len(cmp_data["chunks"]) == 1
        print(f"[PASS] POST /api/query (mode=compare) -> rag + no_rag returned with {len(cmp_data['chunks'])} chunk(s)")

    print("\nAll Step 2 API verification checks passed.")


if __name__ == "__main__":
    run_verification()
