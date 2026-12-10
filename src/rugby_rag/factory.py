"""Wires settings, store, embedder and LLM together."""

from __future__ import annotations

from .config import Settings, get_settings
from .embeddings import get_embedder
from .llm import LLMClient, make_llm
from .rag import RAG
from .retrieval import Retriever
from .store import Store


def llm_from_settings(settings: Settings, model: str | None = None) -> LLMClient:
    """The answer model by default. Only that one gets LLM_FALLBACK_MODEL: the
    judge and the rewrite model have their own quotas."""
    return make_llm(
        model or settings.llm_model,
        provider=settings.llm_provider,
        openai_base_url=settings.openai_base_url,
        openai_api_key=settings.openai_api_key,
        ollama_url=settings.ollama_url,
        fallback_model="" if model else settings.llm_fallback_model,
    )


def rewrite_llm_from_settings(settings: Settings) -> LLMClient:
    if not settings.rewrite_model or settings.rewrite_model == settings.llm_model:
        return llm_from_settings(settings)
    return llm_from_settings(settings, settings.rewrite_model)


def build_retriever(
    settings: Settings | None = None, *, collection: str | None = None, mode: str | None = None
) -> Retriever:
    settings = settings or get_settings()
    store = Store(settings.database_url)
    name = collection or settings.collection
    info = store.collection(name)
    if info is None:
        raise LookupError(f"Collection {name!r} not found. Run `rugby-rag ingest` first.")
    return Retriever(
        store=store,
        embedder=get_embedder(info.embedding_model),  # same model as at ingestion
        collection=name,
        lang=info.lang,
        mode=mode or settings.retrieval_mode,
        rrf_k=settings.rrf_k,
    )


def build_rag(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    collection: str | None = None,
    mode: str | None = None,
    rewrite_query: bool | None = None,
) -> RAG:
    settings = settings or get_settings()
    return RAG(
        retriever=build_retriever(settings, collection=collection, mode=mode),
        llm=llm or llm_from_settings(settings),
        rewrite_llm=None if llm else rewrite_llm_from_settings(settings),
        top_k=settings.top_k,
        rewrite_query=settings.rewrite_query if rewrite_query is None else rewrite_query,
    )
