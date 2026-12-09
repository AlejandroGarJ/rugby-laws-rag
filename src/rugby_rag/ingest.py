"""Ingestion: law book -> clauses -> chunks -> embeddings -> Postgres."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import make_chunks
from .embeddings import Embedder
from .models import Chunk
from .parse import load_clauses
from .store import CollectionInfo, Store

# Official PDF of the 2026 Laws of the Game (© World Rugby). It is downloaded
# by `rugby-rag download`, never committed to the repository.
LAWS_PDF_URL = "https://passport.world.rugby/media/soypxfea/2607en-world-rugby-laws-final-compressed.pdf"
DEFAULT_SOURCE = Path("data/laws-2026-en.pdf")


def collection_name(strategy: str, embedding_model: str) -> str:
    return f"{strategy}__{embedding_model.replace('/', '-')}"


@dataclass
class IngestReport:
    collection: str
    clauses: int
    chunks: int
    seconds: float


def build_chunks(source: Path, strategy: str, lang: str = "en") -> list[Chunk]:
    return make_chunks(load_clauses(source), strategy, lang)


def ingest(
    store: Store,
    embedder: Embedder,
    source: Path,
    strategy: str = "law",
    lang: str = "en",
    name: str | None = None,
) -> IngestReport:
    start = time.perf_counter()
    clauses = load_clauses(source)
    chunks = make_chunks(clauses, strategy, lang)
    vectors = embedder.embed_documents([c.embedding_text() for c in chunks])
    name = name or collection_name(strategy, embedder.name)
    store.init_schema()
    store.replace_collection(
        CollectionInfo(name, lang, strategy, embedder.name, embedder.dim, source.name, len(chunks)),
        chunks,
        vectors,
    )
    return IngestReport(name, len(clauses), len(chunks), round(time.perf_counter() - start, 1))


def download(url: str = LAWS_PDF_URL, dest: Path = DEFAULT_SOURCE) -> Path:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for block in r.iter_bytes():
                f.write(block)
    return dest
