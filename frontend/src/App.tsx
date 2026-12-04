import { useCallback, useEffect, useState } from "react";
import { fetchDocsSummary, fetchHealth, runQuery, triggerIngest } from "./api";
import type {
  AnswerBlock,
  DocsSummaryResponse,
  HealthResponse,
  QueryMode,
  QueryResponse,
  RetrievedChunk,
} from "./types";

const PRESET_QUESTIONS: { label: string; question: string }[] = [
  {
    label: "Attention (PDF)",
    question:
      "How is scaled dot-product attention computed, and why is it scaled by 1/sqrt(d_k)?",
  },
  {
    label: "Elements of Style (TXT)",
    question:
      "What does William Strunk advise about omitting needless words and using the active voice?",
  },
  {
    label: "RFC 8259 JSON (TXT)",
    question:
      "What does RFC 8259 specify regarding duplicate names in JSON objects and character encoding?",
  },
];

function renderAnswerWithCitations(
  text: string,
  chunkCount: number,
  onCiteClick: (rank: number) => void
) {
  if (!chunkCount) {
    return <p className="whitespace-pre-wrap leading-7 text-ink">{text}</p>;
  }

  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="whitespace-pre-wrap leading-7 text-ink">
      {parts.map((part, i) => {
        const match = /^\[(\d+)\]$/.exec(part);
        if (match) {
          const rank = Number(match[1]);
          if (rank >= 1 && rank <= chunkCount) {
            return (
              <button
                key={i}
                type="button"
                onClick={() => onCiteClick(rank)}
                className="mx-0.5 inline-flex items-center border border-accent bg-subtle px-1.5 py-0.5 font-mono text-xs font-medium text-accent hover:bg-accent hover:text-card"
                title={`Inspect retrieved chunk [${rank}]`}
              >
                {part}
              </button>
            );
          }
        }
        return <span key={i}>{part}</span>;
      })}
    </p>
  );
}

function AnswerCard({
  title,
  badge,
  isGrounded,
  block,
  chunkCount,
  onCiteClick,
}: {
  title: string;
  badge: string;
  isGrounded: boolean;
  block: AnswerBlock;
  chunkCount: number;
  onCiteClick: (rank: number) => void;
}) {
  return (
    <article className="flex flex-col border border-hairline bg-card">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-subtle px-4 py-3">
        <div className="flex items-center gap-2.5">
          <span
            className={`border px-2 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider ${
              isGrounded
                ? "border-accent bg-accent text-card"
                : "border-hairline bg-card text-muted"
            }`}
          >
            {badge}
          </span>
          <h2 className="font-serif text-lg font-semibold text-ink">{title}</h2>
        </div>
        <div className="flex items-center gap-3 font-mono text-xs text-muted">
          <span>{block.model}</span>
          <span aria-hidden="true">·</span>
          <span>{block.latency_ms} ms</span>
        </div>
      </div>

      <div className="p-5 text-[15px]">
        {renderAnswerWithCitations(
          block.answer,
          isGrounded ? chunkCount : 0,
          onCiteClick
        )}
      </div>
    </article>
  );
}

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<DocsSummaryResponse | null>(null);
  const [question, setQuestion] = useState<string>(PRESET_QUESTIONS[0].question);
  const [topK, setTopK] = useState<number>(4);
  const [mode, setMode] = useState<QueryMode>("compare");

  const [result, setResult] = useState<QueryResponse | null>(null);
  const [isQuerying, setIsQuerying] = useState<boolean>(false);
  const [isIngesting, setIsIngesting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [statusNotice, setStatusNotice] = useState<string | null>(null);

  const [chunksExpanded, setChunksExpanded] = useState<boolean>(true);
  const [highlightedRank, setHighlightedRank] = useState<number | null>(null);

  const loadCorpusStatus = useCallback(async () => {
    try {
      const [h, s] = await Promise.all([fetchHealth(), fetchDocsSummary()]);
      setHealth(h);
      setSummary(s);
    } catch (err) {
      setError(
        err instanceof Error
          ? `Backend unreachable: ${err.message}`
          : "Unable to reach FastAPI backend."
      );
    }
  }, []);

  useEffect(() => {
    void loadCorpusStatus();
  }, [loadCorpusStatus]);

  async function handleIngest() {
    setError(null);
    setStatusNotice(null);
    setIsIngesting(true);
    try {
      const res = await triggerIngest(true);
      setStatusNotice(
        `Indexed ${res.doc_count} document(s) into ${res.chunk_count} chunks.`
      );
      await loadCorpusStatus();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Re-ingestion failed.");
    } finally {
      setIsIngesting(false);
    }
  }

  async function handleSubmit(e?: React.FormEvent) {
    if (e) e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setError("Please enter a question.");
      return;
    }

    setError(null);
    setStatusNotice(null);
    setHighlightedRank(null);
    setIsQuerying(true);
    try {
      const res = await runQuery(trimmed, topK, mode);
      setResult(res);
      if (res.chunks.length > 0) {
        setChunksExpanded(true);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setIsQuerying(false);
    }
  }

  function handleCiteClick(rank: number) {
    setChunksExpanded(true);
    setHighlightedRank(rank);
    const el = document.getElementById(`chunk-card-${rank}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  const chunks: RetrievedChunk[] = result?.chunks ?? [];

  return (
    <div className="min-h-screen bg-paper text-ink">
      {/* Top Editorial Header */}
      <header className="border-b border-hairline bg-card">
        <div className="mx-auto flex max-w-6xl flex-col gap-4 px-5 py-5 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex items-center gap-2.5">
              <span className="inline-block h-2.5 w-2.5 bg-accent" aria-hidden="true" />
              <span className="font-mono text-xs uppercase tracking-widest text-muted">
                Local Corpus Reference
              </span>
            </div>
            <h1 className="mt-1 font-serif text-2xl font-semibold tracking-tight text-ink sm:text-3xl">
              Grounded RAG Workbench
            </h1>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-4 border border-hairline bg-paper px-3.5 py-2 font-mono text-xs">
              <div>
                <span className="text-muted">DOCS </span>
                <span className="font-semibold text-ink">
                  {summary?.doc_count ?? health?.doc_count ?? "—"}
                </span>
              </div>
              <span className="text-hairline">|</span>
              <div>
                <span className="text-muted">CHUNKS </span>
                <span className="font-semibold text-ink">
                  {summary?.chunk_count ?? health?.chunk_count ?? "—"}
                </span>
              </div>
              <span className="text-hairline">|</span>
              <div>
                <span className="text-muted">LLM </span>
                <span className="font-semibold text-ink">
                  {health?.llm_configured
                    ? `${health.llm_provider}`
                    : "extractive"}
                </span>
              </div>
            </div>

            <button
              type="button"
              onClick={handleIngest}
              disabled={isIngesting}
              className="border border-ink bg-card px-4 py-2 font-mono text-xs font-medium uppercase tracking-wider text-ink hover:bg-subtle disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isIngesting ? "Indexing..." : "Re-index Corpus"}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-6 px-5 py-7">
        {/* Notices / Errors */}
        {error && (
          <div
            role="alert"
            className="border border-red-800 bg-card px-4 py-3 font-mono text-xs text-red-900"
          >
            [ERROR] {error}
          </div>
        )}
        {statusNotice && (
          <div className="border border-accent bg-card px-4 py-3 font-mono text-xs text-accent">
            [INDEXED] {statusNotice}
          </div>
        )}

        {/* Query Workspace */}
        <section className="border border-hairline bg-card p-5">
          <form onSubmit={handleSubmit} className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label
                htmlFor="question-input"
                className="font-mono text-xs font-semibold uppercase tracking-wider text-muted"
              >
                Query &amp; Retrieval Parameters
              </label>

              {/* Quick Presets */}
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 font-mono text-[11px] uppercase tracking-wider text-muted">
                  Presets:
                </span>
                {PRESET_QUESTIONS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => setQuestion(preset.question)}
                    className="border border-hairline bg-paper px-2.5 py-1 font-mono text-[11px] text-ink hover:border-accent hover:text-accent"
                  >
                    {preset.label}
                  </button>
                ))}
              </div>
            </div>

            <textarea
              id="question-input"
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleSubmit();
                }
              }}
              placeholder="Ask a question grounded in ./data/docs/..."
              className="w-full resize-y border border-hairline bg-paper px-3.5 py-2.5 text-[15px] leading-6 text-ink placeholder:text-muted focus:border-accent focus:outline-none"
            />

            <div className="flex flex-wrap items-center justify-between gap-4 border-t border-hairline pt-4">
              <div className="flex flex-wrap items-center gap-4">
                {/* Mode Selector */}
                <div className="flex items-center border border-hairline bg-paper">
                  {(
                    [
                      { value: "compare", label: "Compare: RAG vs. No RAG" },
                      { value: "rag", label: "RAG Only" },
                      { value: "no_rag", label: "No RAG" },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setMode(opt.value)}
                      className={`px-3 py-1.5 font-mono text-xs transition-none ${
                        mode === opt.value
                          ? "bg-ink font-semibold text-card"
                          : "text-muted hover:text-ink"
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>

                {/* Top-K Selector */}
                <label className="flex items-center gap-2 font-mono text-xs text-muted">
                  <span>top_k</span>
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="border border-hairline bg-paper px-2.5 py-1.5 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    {[2, 4, 6, 8].map((k) => (
                      <option key={k} value={k}>
                        {k}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <button
                type="submit"
                disabled={isQuerying}
                className="border border-accent bg-accent px-5 py-2 font-mono text-xs font-semibold uppercase tracking-wider text-card hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isQuerying ? "Querying..." : "Run Query"}
              </button>
            </div>
          </form>
        </section>

        {/* Answer Comparison / Single Output */}
        {result && (
          <section className="space-y-6">
            {result.mode === "compare" && result.rag && result.no_rag ? (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <AnswerCard
                  title="With RAG (Grounded)"
                  badge="Grounded"
                  isGrounded={true}
                  block={result.rag}
                  chunkCount={chunks.length}
                  onCiteClick={handleCiteClick}
                />
                <AnswerCard
                  title="Without RAG (No Context)"
                  badge="No Context"
                  isGrounded={false}
                  block={result.no_rag}
                  chunkCount={0}
                  onCiteClick={handleCiteClick}
                />
              </div>
            ) : (
              <AnswerCard
                title={
                  result.mode === "rag"
                    ? "With RAG (Grounded)"
                    : "Without RAG (No Context)"
                }
                badge={result.mode === "rag" ? "Grounded" : "No Context"}
                isGrounded={result.mode === "rag"}
                block={{
                  answer: result.answer || "",
                  provider: result.provider || "unknown",
                  model: result.model || "unknown",
                  latency_ms: result.latency_ms ?? 0,
                }}
                chunkCount={chunks.length}
                onCiteClick={handleCiteClick}
              />
            )}

            {/* Retrieved Chunks Inspector */}
            {result.mode !== "no_rag" && (
              <section className="border border-hairline bg-card">
                <div className="flex items-center justify-between border-b border-hairline bg-subtle px-4 py-3">
                  <div className="flex items-center gap-3">
                    <h3 className="font-serif text-lg font-semibold text-ink">
                      Retrieved Chunks
                    </h3>
                    <span className="border border-hairline bg-card px-2 py-0.5 font-mono text-xs text-muted">
                      {chunks.length} passage{chunks.length === 1 ? "" : "s"}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setChunksExpanded((v) => !v)}
                    className="border border-hairline bg-card px-3 py-1 font-mono text-xs text-ink hover:bg-paper"
                  >
                    {chunksExpanded ? "Collapse" : "Expand"}
                  </button>
                </div>

                {chunksExpanded && (
                  <div className="divide-y divide-hairline">
                    {chunks.length === 0 ? (
                      <div className="p-5 font-mono text-xs text-muted">
                        No chunks retrieved. Make sure documents are indexed via
                        Re-index Corpus.
                      </div>
                    ) : (
                      chunks.map((chunk, idx) => {
                        const rank = idx + 1;
                        const isHighlighted = highlightedRank === rank;
                        const loc =
                          chunk.page > 0
                            ? `p. ${chunk.page}`
                            : chunk.section || "Section";
                        return (
                          <div
                            key={chunk.chunk_id}
                            id={`chunk-card-${rank}`}
                            className={`p-4 ${
                              isHighlighted
                                ? "border-l-4 border-l-accent bg-paper"
                                : "bg-card"
                            }`}
                          >
                            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className="border border-accent bg-subtle px-1.5 py-0.5 font-semibold text-accent">
                                  [{rank}]
                                </span>
                                <span className="font-semibold text-ink">
                                  {chunk.source}
                                </span>
                                <span className="text-muted">({loc})</span>
                                <span className="text-muted">
                                  id:{chunk.chunk_id}
                                </span>
                              </div>
                              <div className="flex items-center gap-3 text-muted">
                                <span>sim {chunk.similarity.toFixed(4)}</span>
                                <span>dist {chunk.distance.toFixed(4)}</span>
                                <span>{chunk.token_count} tok</span>
                              </div>
                            </div>
                            <pre className="whitespace-pre-wrap border border-hairline bg-paper p-3 font-sans text-sm leading-6 text-ink">
                              {chunk.text}
                            </pre>
                          </div>
                        );
                      })
                    )}
                  </div>
                )}
              </section>
            )}
          </section>
        )}

        {/* Indexed Corpus Table */}
        <section className="border border-hairline bg-card">
          <div className="flex items-center justify-between border-b border-hairline bg-subtle px-4 py-2.5">
            <h3 className="font-mono text-xs font-semibold uppercase tracking-wider text-muted">
              Indexed Documents (./data/docs/)
            </h3>
            <span className="font-mono text-xs text-muted">
              ChromaDB: ./backend/chroma_db
            </span>
          </div>

          {summary && summary.documents.length > 0 ? (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-hairline font-mono text-xs uppercase text-muted">
                    <th className="px-4 py-2.5 font-medium">Source File</th>
                    <th className="px-4 py-2.5 font-medium">Type</th>
                    <th className="px-4 py-2.5 font-medium text-right">
                      Chunks
                    </th>
                    <th className="px-4 py-2.5 font-medium text-right">
                      Tokens
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline font-mono text-xs">
                  {summary.documents.map((doc) => (
                    <tr key={doc.source} className="hover:bg-paper">
                      <td className="px-4 py-2.5 font-medium text-ink">
                        {doc.source}
                      </td>
                      <td className="px-4 py-2.5 uppercase text-muted">
                        {doc.file_type}
                      </td>
                      <td className="px-4 py-2.5 text-right text-ink">
                        {doc.chunk_count}
                      </td>
                      <td className="px-4 py-2.5 text-right text-muted">
                        {doc.total_tokens.toLocaleString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="p-4 font-mono text-xs text-muted">
              No chunks indexed yet. Run{" "}
              <code className="bg-subtle px-1.5 py-0.5 text-ink">
                python backend/fetch_sample_docs.py
              </code>{" "}
              and click <strong>Re-index Corpus</strong> (or run{" "}
              <code className="bg-subtle px-1.5 py-0.5 text-ink">
                python backend/ingest.py
              </code>
              ).
            </div>
          )}
        </section>
      </main>
    </div>
  );
}
