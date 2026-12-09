"""Retrieval: vector search, keyword search, or both fused with RRF.

Why hybrid? They fail in different ways:

* Embeddings match meaning ("tackled player must release the ball" finds a
  question that says "after a tackle, can I keep holding it?") but are weak
  on exact tokens: a law number, "22", "TMO", a rare term.
* Keyword search nails exact terms but misses paraphrases and every question
  asked in a language other than the corpus's.

Reciprocal Rank Fusion merges the two rankings using only positions,
score = sum(1 / (k + rank)), so the two scores (cosine vs ts_rank) never
need to be put on the same scale.
"""

from __future__ import annotations

from dataclasses import dataclass

from .embeddings import Embedder
from .models import Chunk, Retrieved
from .store import Store

MODES = ("hybrid", "vector", "keyword")


def _key(chunk: Chunk) -> tuple:
    return (tuple(chunk.refs), chunk.text[:80])


def rrf(rankings: dict[str, list[Chunk]], k: int = 60) -> list[Retrieved]:
    scores: dict[tuple, float] = {}
    chunks: dict[tuple, Chunk] = {}
    sources: dict[tuple, dict[str, int]] = {}
    for name, ranking in rankings.items():
        for rank, chunk in enumerate(ranking, start=1):
            key = _key(chunk)
            chunks.setdefault(key, chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            sources.setdefault(key, {})[name] = rank
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [
        Retrieved(chunk=chunks[key], score=scores[key], rank=i, sources=sources[key])
        for i, key in enumerate(ordered, start=1)
    ]


@dataclass
class Retriever:
    store: Store
    embedder: Embedder
    collection: str
    lang: str
    mode: str = "hybrid"
    rrf_k: int = 60
    # Each retriever returns more candidates than the final top-k, so that a
    # chunk ranked 8th by one and 2nd by the other can still make the cut.
    candidates: int = 20

    def search(self, query: str, k: int) -> list[Retrieved]:
        return self.search_many([query], k)

    def search_many(self, queries: list[str], k: int) -> list[Retrieved]:
        """Search with several phrasings of the question (e.g. the original and
        an English rewrite) and fuse every ranking with RRF."""
        if self.mode not in MODES:
            raise ValueError(f"Unknown retrieval mode {self.mode!r}; choose from {MODES}")
        rankings: dict[str, list[Chunk]] = {}
        n = max(k, self.candidates)
        for i, query in enumerate(dict.fromkeys(queries)):  # unique, in order
            suffix = "" if i == 0 else f"_{i + 1}"
            if self.mode in ("hybrid", "vector"):
                hits = self.store.vector_search(self.collection, self.embedder.embed_query(query), n)
                rankings["vector" + suffix] = [c for c, _ in hits]
            if self.mode in ("hybrid", "keyword"):
                hits = self.store.keyword_search(self.collection, query, self.lang, n)
                rankings["keyword" + suffix] = [c for c, _ in hits]
        return rrf(rankings, self.rrf_k)[:k]
