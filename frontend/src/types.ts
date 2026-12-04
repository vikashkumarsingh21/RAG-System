export type QueryMode = "compare" | "rag" | "no_rag";

export interface DocumentStat {
  source: string;
  file_type: string;
  chunk_count: number;
  total_tokens: number;
}

export interface DocsSummaryResponse {
  doc_count: number;
  chunk_count: number;
  documents: DocumentStat[];
  source_files_on_disk: string[];
}

export interface HealthResponse {
  status: string;
  chroma_exists: boolean;
  collection: string;
  doc_count: number;
  chunk_count: number;
  llm_provider: string;
  llm_model: string;
  llm_configured: boolean;
}

export interface RetrievedChunk {
  chunk_id: string;
  text: string;
  distance: number;
  similarity: number;
  source: string;
  file_type: string;
  page: number;
  section: string;
  chunk_index: number;
  token_count: number;
}

export interface AnswerBlock {
  answer: string;
  provider: string;
  model: string;
  latency_ms: number;
}

export interface QueryResponse {
  question: string;
  mode: QueryMode;
  top_k: number;
  answer?: string;
  provider?: string;
  model?: string;
  latency_ms?: number;
  rag?: AnswerBlock;
  no_rag?: AnswerBlock;
  chunks: RetrievedChunk[];
}

export interface IngestResponse {
  status: string;
  doc_count: number;
  chunk_count: number;
  documents: DocumentStat[];
}
