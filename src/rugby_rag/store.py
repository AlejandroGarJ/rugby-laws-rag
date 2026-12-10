"""PostgreSQL as the vector store: pgvector for embeddings, built-in full-text
search for keywords, both in the same table.

Why not a dedicated vector database? The corpus is about a thousand chunks.
Postgres already gives transactions, SQL filters and keyword search next to
the vectors, and the free Neon plan hosts it. An exact (brute-force) vector
scan over a thousand rows takes a few milliseconds, so there is no ANN index
yet; an HNSW index is the next step if the corpus grows by orders of
magnitude.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .models import Chunk

# Postgres text-search configurations: stemming and stop words per language.
TS_CONFIG = {"es": "spanish", "en": "english"}

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS collections (
    name            text PRIMARY KEY,
    lang            text NOT NULL,
    strategy        text NOT NULL,
    embedding_model text NOT NULL,
    dim             int  NOT NULL,
    source          text NOT NULL,
    chunk_count     int  NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    collection  text NOT NULL REFERENCES collections(name) ON DELETE CASCADE,
    position    int NOT NULL,
    refs        text[] NOT NULL,
    law         text NOT NULL,
    title       text NOT NULL,
    content     text NOT NULL,
    page        int NOT NULL,
    ts_config   regconfig NOT NULL,
    -- No fixed dimension: each collection may use a different model.
    embedding   vector NOT NULL,
    -- Keyword index, kept in sync by Postgres itself.
    tsv tsvector GENERATED ALWAYS AS (to_tsvector(ts_config, title || ' ' || content)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_collection_idx ON chunks (collection);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


@dataclass
class CollectionInfo:
    name: str
    lang: str
    strategy: str
    embedding_model: str
    dim: int
    source: str
    chunk_count: int


class Store:
    def __init__(self, url: str):
        self.url = url

    def connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.url, autocommit=True, connect_timeout=10)
        # Fails only before init_schema has created the extension.
        with suppress(psycopg.ProgrammingError):
            register_vector(conn)
        return conn

    def init_schema(self) -> None:
        with psycopg.connect(self.url, autocommit=True) as conn:
            conn.execute(SCHEMA)

    def replace_collection(
        self,
        info: CollectionInfo,
        chunks: list[Chunk],
        embeddings: np.ndarray,
    ) -> None:
        """Atomically swap a collection's contents (re-ingest = same result)."""
        if len(chunks) != len(embeddings):
            raise ValueError("one embedding per chunk")
        ts = TS_CONFIG.get(info.lang, "simple")
        with self.connect() as conn, conn.transaction():
            conn.execute("DELETE FROM collections WHERE name = %s", (info.name,))
            conn.execute(
                "INSERT INTO collections (name, lang, strategy, embedding_model, dim, source, chunk_count)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    info.name,
                    info.lang,
                    info.strategy,
                    info.embedding_model,
                    info.dim,
                    info.source,
                    len(chunks),
                ),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (collection, position, refs, law, title, content, page, ts_config, embedding)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    [
                        (info.name, i, c.refs, c.law, c.title, c.text, c.page, ts, emb)
                        for i, (c, emb) in enumerate(zip(chunks, embeddings, strict=True))
                    ],
                )

    def collection(self, name: str) -> CollectionInfo | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT name, lang, strategy, embedding_model, dim, source, chunk_count"
                " FROM collections WHERE name = %s",
                (name,),
            ).fetchone()
        return CollectionInfo(*row) if row else None

    def collections(self) -> list[CollectionInfo]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT name, lang, strategy, embedding_model, dim, source, chunk_count"
                " FROM collections ORDER BY name"
            ).fetchall()
        return [CollectionInfo(*r) for r in rows]

    # --- search -----------------------------------------------------------

    _COLUMNS = "refs, law, title, content, page"

    @staticmethod
    def _chunk(row: tuple) -> Chunk:
        refs, law, title, content, page = row[:5]
        return Chunk(refs=list(refs), law=law, title=title, text=content, page=page)

    def vector_search(self, collection: str, query: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Nearest chunks by cosine similarity."""
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT {self._COLUMNS}, 1 - (embedding <=> %s) AS score FROM chunks"
                " WHERE collection = %s ORDER BY embedding <=> %s LIMIT %s",
                (query, collection, query, k),
            ).fetchall()
        return [(self._chunk(r), float(r[5])) for r in rows]

    def keyword_search(self, collection: str, query: str, lang: str, k: int) -> list[tuple[Chunk, float]]:
        """Full-text search with stemming, ranked by term density (ts_rank_cd).

        plainto_tsquery joins every word with AND, which for a natural
        question ("can a player kick the ball out on the full?") usually
        matches nothing. Swapping AND for OR and letting the ranking reward
        chunks that contain more of the words works much better.
        """
        ts = TS_CONFIG.get(lang, "simple")
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                WITH q AS (
                    SELECT nullif(replace(plainto_tsquery(%s::regconfig, %s)::text, ' & ', ' | '), '')::tsquery AS q
                )
                SELECT {self._COLUMNS}, ts_rank_cd(tsv, q.q, 1) AS score
                FROM chunks, q
                WHERE collection = %s AND q.q IS NOT NULL AND tsv @@ q.q
                ORDER BY score DESC, position
                LIMIT %s
                """,
                (ts, query, collection, k),
            ).fetchall()
        return [(self._chunk(r), float(r[5])) for r in rows]
