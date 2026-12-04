# Grounded RAG Workbench

A full-stack Retrieval-Augmented Generation (RAG) system with a **Python FastAPI + ChromaDB** backend and a **React + Vite + Tailwind CSS** frontend styled in an editorial print-index aesthetic.

---

## Project Structure

```text
.
├── backend/
│   ├── __init__.py
│   ├── fetch_sample_docs.py   # Downloads 4 public-domain / open-access docs
│   ├── ingest.py              # Loads PDF/MD/TXT, chunks (~500 tok), persists to ChromaDB
│   ├── retriever.py           # Embeds queries & retrieves top-k chunks + CLI test mode
│   ├── rag_engine.py          # Grounded ("rag") & context-free ("no_rag") generation
│   ├── main.py                # FastAPI endpoints (/api/query, /api/ingest, /api/health, /api/docs-summary)
│   ├── test_api.py            # FastAPI TestClient verification suite
│   └── requirements.txt
├── data/
│   └── docs/                  # Drop .pdf, .md, or .txt files here
├── frontend/
│   ├── src/
│   │   ├── App.tsx            # Editorial side-by-side RAG vs. No-RAG workbench
│   │   ├── api.ts             # Typed API client
│   │   └── types.ts
│   └── vite.config.ts         # Proxies /api -> http://127.0.0.1:8000
├── scripts/
│   └── run_comparison.py      # Runs a doc-specific question in RAG vs. No-RAG and saves Markdown report
├── .env.example
└── .gitignore
```

---

## Setup & Running Locally

### 1. Environment Variables
Copy `.env.example` to `.env` at the repository root and configure your preferred LLM provider:

```bash
cp .env.example .env
```

```env
LLM_PROVIDER=auto            # "auto" | "gemini" | "openai"
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-2.5-flash
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
```

> **Note:** If neither `GEMINI_API_KEY` nor `OPENAI_API_KEY` is set, `rag_engine.py` transparently falls back to a local extractive summary for `mode="rag"` so retrieval and UI workflows can still be tested offline.

### 2. Backend Setup & Corpus Ingestion
```bash
pip install -r backend/requirements.txt

# 1. Fetch 4 real public-domain / open-access documents (~60+ pages across PDF, TXT, MD)
python backend/fetch_sample_docs.py

# 2. Preview chunking boundaries & token stats without writing to ChromaDB
python backend/ingest.py --dry-run

# 3. Embed and persist chunks into ./backend/chroma_db
python backend/ingest.py

# 4. (Optional) Test retrieval directly from the CLI
python backend/retriever.py --query "How does scaled dot-product attention work?" --top-k 4

# 5. Start the FastAPI server
uvicorn backend.main:app --reload --port 8000
```

### 3. Frontend Setup
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies all `/api/*` requests to `http://127.0.0.1:8000`.

---

## Chunking Strategy & Design Rationale

Implemented in [`backend/ingest.py`](backend/ingest.py):

- **Target Size (`500` tokens, clamped `250–750` tokens)**:
  - Measured using `tiktoken` (`cl100k_base`) with a calibrated word-based fallback (`words * 1.33`) when running offline.
  - 500 tokens is large enough to preserve complete technical arguments or RFC clauses while small enough that top-4 retrieval (`~2,000` tokens total) fits comfortably in prompt context with high signal-to-noise ratio.
- **Overlap (`100` tokens)**:
  - Carries trailing paragraphs/sentences from the end of one chunk into the start of the next so definitions, equations, or cross-sentence references straddling a boundary are not lost.
- **Hierarchical Boundary Splitting**:
  - Splits on paragraph breaks (`\n\n`) first, then sentence boundaries (`[.!?]\s+`), and only falls back to raw token slicing for unbroken strings. Tiny trailing fragments (`< 125` tokens) are merged into the preceding chunk when within `750` tokens.
- **Preserved Provenance Metadata**:
  - Every chunk stores `source` (relative filename), `file_type` (`pdf` | `md` | `txt`), `page` (1-indexed for PDFs), `section` (tracked from Markdown headings or RFC section numbers), `chunk_index`, and `token_count`.

---

## With RAG vs. Without RAG

The core purpose of this workbench is to compare **grounded retrieval** (`mode="rag"`) against **ungrounded model recall** (`mode="no_rag"`) on the exact same question and LLM.

### How the Two Modes Differ
| Aspect | With RAG (`mode="rag"`) | Without RAG (`mode="no_rag"`) |
| --- | --- | --- |
| **Context Provided** | Only top-$k$ chunks retrieved from `./backend/chroma_db` | Zero document context (question only) |
| **System Prompt** | Strict grounding: answer *only* from excerpts, cite `[1]`, `[2]`, or abstain if insufficient | Standard helpful assistant prompt |
| **Failure Mode** | Bounded by retrieval recall; abstains when facts are absent | May hallucinate exact numbers, conflate model variants, or guess section rules |

### Reproducing the Comparison Report
Run [`scripts/run_comparison.py`](scripts/run_comparison.py) after ingesting the corpus:

```bash
python scripts/run_comparison.py
```

Default document-specific question tested by the script:
> *"According to the indexed documents, what exact values does the Transformer base model use for h, d_k, and d_v in Multi-Head Attention, and what does RFC 8259 Section 4 state about duplicate names in a JSON object?"*

What the comparison demonstrates:
1. **Retrieved Chunks**: ChromaDB returns the exact `attention_is_all_you_need.pdf` passage (Section 3.2.2, `h = 8`, `d_k = d_v = d_model / h = 64`) and the `rfc8259_json_spec.txt` Section 4 passage (*"The names within an object SHOULD be unique"* and interoperability warnings about duplicate keys).
2. **With RAG (Grounded)**: Answers directly from those retrieved passages with inline `[1]`, `[2]` citations linked to exact source files and pages/sections.
3. **Without RAG (No Context)**: Relies purely on parametric memory with no provenance, no page/section verification, and no ability to reflect custom or updated files added to `./data/docs/`.

The script prints both outputs and saves a full Markdown report (question, both answers, latencies, and exact retrieved chunks) to `docs/comparison_report.md`.

---

## Verification Commands

```bash
# Backend endpoint checks (FastAPI TestClient)
python backend/test_api.py

# Frontend TypeScript + Vite production build
cd frontend && npm run build
```
