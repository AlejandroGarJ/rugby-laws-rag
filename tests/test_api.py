from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from rugby_rag import api
from rugby_rag.models import Chunk, Retrieved
from rugby_rag.rag import Answer


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    monkeypatch.setattr(api, "answer_cache", api.AnswerCache())


@dataclass
class FakeRAG:
    calls: int = 0

    def ask(self, question):
        self.calls += 1
        chunks = [
            Chunk(["9.1"], "9", "Law 9 › Obstruction", "9.1 ...", 56),
            Chunk(["9.29"], "9", "Law 9 › Cards", "9.29 ...", 60),
        ]
        return Answer(
            question=question,
            answer="Ten minutes [9.29].",
            abstained=False,
            citations=["9.29"],
            invalid_citations=[],
            retrieved=[Retrieved(c, 1.0, i, {"vector": i}) for i, c in enumerate(chunks, start=1)],
            search_query=question,
            model="fake",
            latency_s=0.1,
        )


def test_ask_puts_cited_sources_first(monkeypatch):
    monkeypatch.setattr(api, "get_rag", lambda: FakeRAG())
    r = TestClient(api.app).post("/api/ask", json={"question": "How long is a yellow card?"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] == ["9.29"]
    assert body["sources"][0]["cited"] == ["9.29"]
    assert body["sources"][0]["url"].endswith("#page=60")


def test_rate_limit(monkeypatch):
    monkeypatch.setattr(api, "get_rag", lambda: FakeRAG())
    monkeypatch.setattr(api.get_settings(), "rate_limit_per_hour", 1)
    api.rate_limiter._hits.clear()
    client = TestClient(api.app)
    assert client.post("/api/ask", json={"question": "first question"}).status_code == 200
    assert client.post("/api/ask", json={"question": "second question"}).status_code == 429


def test_question_validation():
    r = TestClient(api.app).post("/api/ask", json={"question": "x"})
    assert r.status_code == 422


def test_repeated_question_is_served_from_cache(monkeypatch):
    rag = FakeRAG()
    monkeypatch.setattr(api, "get_rag", lambda: rag)
    monkeypatch.setattr(api.get_settings(), "rate_limit_per_hour", 1)
    api.rate_limiter._hits.clear()
    client = TestClient(api.app)
    first = client.post("/api/ask", json={"question": "¿Cuánto dura una amarilla?"})
    again = client.post("/api/ask", json={"question": "cuánto dura una  AMARILLA"})
    # Cached answers cost no tokens, so they don't count against the rate limit either.
    assert first.status_code == again.status_code == 200
    assert rag.calls == 1
    assert again.json()["answer"] == first.json()["answer"]
    assert again.json()["question"] == "cuánto dura una  AMARILLA"


def test_health_queries_the_database_once_then_remembers(monkeypatch):
    calls = []

    @dataclass
    class Info:
        chunk_count: int = 259

    class FakeStore:
        def __init__(self, url):
            pass

        def collection(self, name):
            calls.append(name)
            return Info()

    monkeypatch.setattr(api, "Store", FakeStore)
    monkeypatch.setattr(api, "_health", {"at": None, "info": None})
    client = TestClient(api.app)
    assert client.get("/api/health").json()["chunks"] == "259"
    assert client.get("/api/health").status_code == 200
    assert len(calls) == 1  # Render's probes don't keep the database awake
    assert client.get("/api/health?deep=true").status_code == 200
    assert len(calls) == 2
