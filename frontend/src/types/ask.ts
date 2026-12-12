export interface AskRequest {
  question: string;
  conversation_id?: string | null;
  temperature?: number | null;
}

export interface Citation {
  chunk_id: string;
  document_id: string;
  title: string;
  url: string | null;
  snippet: string;
  score: number;
  page_start: number | null;
  page_end: number | null;
  truncated: boolean;
}

export interface AskUsage {
  llm_calls: number;
  answer_chars: number;
  retrieved_chunks: number;
}

export interface AskResponse {
  conversation_id: string;
  answer: string;
  refused: boolean;
  reason: string | null;
  citations: Citation[];
  usage: AskUsage;
  timings: Record<string, number>;
  follow_up_questions: string[];
  conversation_title: string;
  links?: Record<string, unknown>;
}
