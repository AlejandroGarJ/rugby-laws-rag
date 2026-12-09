"""Settings loaded from environment variables (or a local .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5434/rugby"

    # Which indexed collection answers questions (see `rugby-rag ingest`).
    collection: str = "law__Xenova-multilingual-e5-small"
    # Local embedding model, run on CPU with fastembed (ONNX): free, no API key.
    embedding_model: str = "Xenova/multilingual-e5-small"

    # Retrieval
    retrieval_mode: str = "hybrid"  # hybrid | vector | keyword
    top_k: int = 6  # chunks given to the LLM
    # Ask the LLM for an English, official-terminology version of the question
    # and search with both (one extra, short LLM call per question).
    rewrite_query: bool = True
    rrf_k: int = 60  # Reciprocal Rank Fusion constant (the usual default)

    # Model that writes the answer. With LLM_PROVIDER=auto:
    # "claude-*" -> Anthropic API; other names -> OpenAI-compatible API if
    # OPENAI_BASE_URL is set (e.g. Groq's free tier), otherwise local Ollama.
    llm_model: str = "openai/gpt-oss-120b"
    llm_provider: str = "auto"  # auto | anthropic | openai | ollama
    openai_base_url: str = ""
    openai_api_key: str = ""
    ollama_url: str = "http://localhost:11434"
    # Model used as the judge in `rugby-rag eval --answers`.
    judge_model: str = ""

    # Public deployments: max questions per client IP per hour (0 = no limit).
    rate_limit_per_hour: int = 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
