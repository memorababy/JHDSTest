export type RetrievalMode = 'fast' | 'deep';
export type ActiveTab = 'recall' | 'ingest' | 'inspector';

export interface MemoryResultItem {
  rank: number;
  fact: string;
  kind: 'stated' | 'inferred';
  why: string;
  relevance: number;
  matched_by: string[];
  source_id: number;
  source_ids?: number[];
  source_text: string;
  stored_at: string;
}

export interface IngestResponse {
  status: 'ok' | 'error';
  error?: string;
  db_path: string;
  source_id?: number;
  deduplicated?: boolean;
  seen_count?: number;
  chunks_added?: number;
  facts_added?: number;
  entities_added?: number;
  links_added?: number;
  pending_chunks?: number;
  took_ms: number;
  rss_mb?: number;
}

export interface RetrieveResponse {
  status: 'ok' | 'error';
  error?: string;
  db_path: string;
  mode: RetrievalMode;
  results: MemoryResultItem[];
  took_ms: number;
  rss_mb?: number;
}

export interface RememberResponse {
  status: 'ok' | 'error';
  error?: string;
  db_path: string;
  mode: RetrievalMode;
  results: MemoryResultItem[];
  ingest?: IngestResponse;
  took_ms: number;
  rss_mb?: number;
}

export interface DatabaseStats {
  status: 'ok' | 'error' | 'initializing';
  error?: string;
  stage?: string;
  booting?: boolean;
  db_path: string;
  schema_version?: string;
  embedding_model?: string;
  vector_size?: number;
  sources: number;
  chunks: number;
  pending_chunks: number;
  entities: number;
  links: number;
  facts: number;
  rss_mb?: number;
  took_ms: number;
}

export interface InspectData {
  status: 'ok' | 'error' | 'initializing';
  error?: string;
  stage?: string;
  booting?: boolean;
  db_path: string;
  stats: DatabaseStats;
  sources: Array<{ id: number; original_text: string; created_at: string; seen_count: number }>;
  entities: Array<{ id: number; name: string; type: string; aliases: string[] }>;
  links: Array<{ id: number; entity_a: string; entity_b: string; relation: string; weight: number; chunk_id: number; status?: string }>;
  facts: Array<{ id: number; chunk_id: number; source_id: number; statement: string; kind: string; status?: string }>;
  rss_mb?: number;
  took_ms: number;
}
