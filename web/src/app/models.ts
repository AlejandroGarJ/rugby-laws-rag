export interface Source {
  citation: string;
  refs: string[];
  title: string;
  page: number;
  text: string;
  url: string;
  cited: string[];
  rank: number;
  retrievers: Record<string, number>;
}

export interface AskResponse {
  question: string;
  answer: string;
  abstained: boolean;
  citations: string[];
  sources: Source[];
  search_query: string;
  model: string;
  latency_s: number;
  timings: Record<string, number>;
}

export interface Health {
  status: string;
  model: string;
  collection: string;
  chunks: string;
}

/** A piece of the answer: plain text, bold text or a citation like [9.13]. */
export type Segment =
  | { kind: 'text'; text: string }
  | { kind: 'bold'; text: string }
  | { kind: 'cite'; ref: string; known: boolean };

/** One clause of a source chunk, so the cited ones can be highlighted. */
export interface ClauseLine {
  ref: string | null;
  text: string;
}
