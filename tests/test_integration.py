"""End to end against a real PostgreSQL with pgvector (marked `db`)."""

import numpy as np
import pytest

from rugby_rag.embeddings import HashEmbedder
from rugby_rag.ingest import ingest
from rugby_rag.retrieval import Retriever
from rugby_rag.store import Store

pytestmark = pytest.mark.db


@pytest.fixture
def store(database_url, mini_laws):
    s = Store(database_url)
    ingest(s, HashEmbedder(), mini_laws, strategy="clause", name="test__mini")
    yield s
    with s.connect() as conn:
        conn.execute("DELETE FROM collections WHERE name = 'test__mini'")


def search(store, mode, q, k=3):
    return Retriever(store, HashEmbedder(), "test__mini", "en", mode=mode).search(q, k)


def test_collection_metadata(store):
    info = store.collection("test__mini")
    assert info.strategy == "clause" and info.embedding_model == "hash" and info.chunk_count > 5


def test_keyword_search_uses_stemming_and_or(store):
    # "suspended" and "cards" must match "suspended"/"card" in 9.5 even
    # though most words of the question are not in it.
    hits = search(store, "keyword", "how long are players suspended with yellow cards?")
    assert hits[0].chunk.refs == ["9.5"]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_vector_and_hybrid_find_the_clause(store, mode):
    hits = search(store, mode, "yellow card suspended minutes")
    assert "9.5" in [r.chunk.refs[0] for r in hits]


def test_reingest_replaces_rows(store, database_url, mini_laws):
    before = store.collection("test__mini").chunk_count
    ingest(store, HashEmbedder(), mini_laws, strategy="clause", name="test__mini")
    with store.connect() as conn:
        n = conn.execute("SELECT count(*) FROM chunks WHERE collection = 'test__mini'").fetchone()[0]
    assert n == before


def test_vector_search_scores_are_cosine(store):
    q = HashEmbedder().embed_query("A match lasts no longer than 80 minutes")
    (chunk, score), *_ = store.vector_search("test__mini", q, 1)
    assert chunk.refs == ["5.1"] and 0.5 < score <= 1.0 + 1e-6
    assert isinstance(q, np.ndarray)


def test_search_many_fuses_rankings_of_every_query(store):
    r = Retriever(store, HashEmbedder(), "test__mini", "en", mode="hybrid")
    hits = r.search_many(["yellow card", "match lasts 80 minutes"], 4)
    refs = [h.chunk.refs[0] for h in hits]
    assert "9.5" in refs and "5.1" in refs
    assert any(k.endswith("_2") for h in hits for k in h.sources)
