import type {
  DocsSummaryResponse,
  HealthResponse,
  IngestResponse,
  QueryMode,
  QueryResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    ...init,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (errBody.detail) detail = errBody.detail;
    } catch {
      // keep HTTP status fallback
    }
    throw new Error(detail);
  }

  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function fetchDocsSummary(): Promise<DocsSummaryResponse> {
  return requestJson<DocsSummaryResponse>("/api/docs-summary");
}

export function triggerIngest(reset = true): Promise<IngestResponse> {
  return requestJson<IngestResponse>("/api/ingest", {
    method: "POST",
    body: JSON.stringify({ reset }),
  });
}

export function runQuery(
  question: string,
  top_k: number,
  mode: QueryMode
): Promise<QueryResponse> {
  return requestJson<QueryResponse>("/api/query", {
    method: "POST",
    body: JSON.stringify({ question, top_k, mode }),
  });
}
