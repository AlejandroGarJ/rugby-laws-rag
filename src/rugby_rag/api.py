"""HTTP API used by the web interface.

uvicorn rugby_rag.api:app --reload
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import get_settings
from .ingest import LAWS_PDF_URL
from .rag import RAG
from .store import Store


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the embedding model in the background so the first question
    # doesn't pay for it (a free Render instance sleeps when idle).
    def warm_up() -> None:
        with suppress(Exception):
            get_rag().retriever.embedder.embed_query("warm up")

    threading.Thread(target=warm_up, daemon=True).start()
    yield


app = FastAPI(title="Rugby laws RAG", version=__version__, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4200"],  # Angular dev server
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache
def get_rag() -> RAG:
    from .factory import build_rag

    return build_rag()


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class SourceOut(BaseModel):
    citation: str
    refs: list[str]
    title: str
    page: int
    text: str
    url: str
    cited: list[str]  # refs of this chunk that the answer cites
    rank: int
    retrievers: dict[str, int]  # which retriever found it, at which rank


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[str]
    sources: list[SourceOut]
    search_query: str
    model: str
    latency_s: float
    timings: dict[str, float]


def pdf_url(page: int) -> str:
    return f"{LAWS_PDF_URL}#page={page}"


# Render probes the health check every few seconds. Querying the database on
# each probe would keep Neon's free compute awake around the clock (it scales
# to zero after 5 idle minutes) and, right after it has scaled to zero, the
# wake-up can exceed Render's 5-second probe timeout. So a successful check is
# remembered for a while, and `?deep=true` forces a real one.
HEALTH_TTL_S = 15 * 60
_health: dict[str, object] = {"at": None, "info": None}


@app.get("/api/health")
def health(deep: bool = False) -> dict[str, str]:
    s = get_settings()
    at = _health["at"]
    fresh = isinstance(at, float) and time.monotonic() - at < HEALTH_TTL_S
    if deep or not fresh:
        try:
            info = Store(s.database_url).collection(s.collection)
        except Exception as e:
            raise HTTPException(503, f"database unavailable: {type(e).__name__}") from e
        if info is None:
            raise HTTPException(503, f"collection {s.collection!r} not ingested")
        _health.update(at=time.monotonic(), info=info)
    info = _health["info"]
    return {
        "status": "ok",
        "model": s.llm_model,
        "collection": s.collection,
        "chunks": str(getattr(info, "chunk_count", "?")),
    }


class RateLimiter:
    """In-memory sliding window per client IP. Protects a public demo's free LLM quota."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_s: float = 3600) -> float | None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > window_s:
                hits.popleft()
            if len(hits) >= limit:
                return window_s - (now - hits[0])
            hits.append(now)
            return None


rate_limiter = RateLimiter()


class AnswerCache:
    """Small in-memory LRU of answers by normalised question. Demo visitors ask
    the same questions (the examples) again and again; a cached answer costs no
    LLM tokens and comes back instantly."""

    def __init__(self) -> None:
        self._items: OrderedDict[str, tuple[float, AskResponse]] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def key(question: str) -> str:
        return " ".join(question.lower().split()).strip("¿?¡!. ")

    def get(self, question: str, ttl_s: float) -> AskResponse | None:
        k = self.key(question)
        with self._lock:
            hit = self._items.get(k)
            if hit is None or time.monotonic() - hit[0] > ttl_s:
                return None
            self._items.move_to_end(k)
            return hit[1]

    def put(self, question: str, response: AskResponse, size: int) -> None:
        k = self.key(question)
        with self._lock:
            self._items[k] = (time.monotonic(), response)
            self._items.move_to_end(k)
            while len(self._items) > size:
                self._items.popitem(last=False)


answer_cache = AnswerCache()


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    settings = get_settings()
    use_cache = settings.answer_cache_size > 0 and settings.answer_cache_hours > 0
    if use_cache:
        cached = answer_cache.get(body.question, settings.answer_cache_hours * 3600)
        if cached is not None:  # free: does not count against the rate limit
            return cached.model_copy(update={"question": body.question, "latency_s": 0.0})
    limit = settings.rate_limit_per_hour
    if limit > 0:
        wait = rate_limiter.check(_client_ip(request), limit)
        if wait is not None:
            minutes = max(1, round(wait / 60))
            raise HTTPException(
                429, f"This demo allows {limit} questions per hour. Try again in about {minutes} min."
            )
    ans = get_rag().ask(body.question)
    cited = set(ans.citations)
    sources = [
        SourceOut(
            citation=r.chunk.citation,
            refs=r.chunk.refs,
            title=r.chunk.title,
            page=r.chunk.page,
            text=r.chunk.text,
            url=pdf_url(r.chunk.page),
            cited=[ref for ref in r.chunk.refs if ref in cited],
            rank=r.rank,
            retrievers={k.replace("_2", " (rewritten query)"): v for k, v in r.sources.items()},
        )
        for r in ans.retrieved
    ]
    # Cited sources first, then the rest in retrieval order.
    sources.sort(key=lambda s: (not s.cited, s.rank))
    response = AskResponse(
        question=ans.question,
        answer=ans.answer,
        abstained=ans.abstained,
        citations=ans.citations,
        sources=sources,
        search_query=ans.search_query,
        model=ans.model,
        latency_s=ans.latency_s,
        timings=ans.timings,
    )
    if use_cache:
        answer_cache.put(body.question, response, settings.answer_cache_size)
    return response


# In the Docker image the Angular build is copied to ./static and served from
# the same origin as the API. Mounted last so /api routes take precedence.
_static = Path(os.environ.get("STATIC_DIR", "static"))
if _static.is_dir():
    app.mount("/", StaticFiles(directory=_static, html=True), name="web")
