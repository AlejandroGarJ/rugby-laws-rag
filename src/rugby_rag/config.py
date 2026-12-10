"""Settings loaded from environment variables, or local .env / .env.local files
(`neon env pull` writes .env.local; it overrides .env, the environment wins)."""

from functools import lru_cache
from urllib.parse import urlsplit

from pydantic_settings import BaseSettings, SettingsConfigDict


def _endpoint(url: str) -> tuple[str, str]:
    """Host and database, with Neon's "-pooler" host suffix removed."""
    u = urlsplit(url)
    return (u.hostname or "").replace("-pooler.", ".", 1), u.path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", ".env.local"), extra="ignore")

    # On Neon, DATABASE_URL is the pooled (PgBouncer) connection, for the app's
    # queries, and DATABASE_URL_UNPOOLED the direct one, for schema changes and
    # bulk loads (`rugby-rag ingest`). Without it, everything uses DATABASE_URL.
    database_url: str = "postgresql://rag:rag@localhost:5434/rugby"
    database_url_unpooled: str = ""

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
    # Model for that rewrite ("" = LLM_MODEL). Translating a question is easy:
    # a small model does it, and on Groq it spends a different daily quota.
    rewrite_model: str = ""
    rrf_k: int = 60  # Reciprocal Rank Fusion constant (the usual default)

    # Model that writes the answer. With LLM_PROVIDER=auto:
    # "claude-*" -> Anthropic API; other names -> OpenAI-compatible API if
    # OPENAI_BASE_URL is set (e.g. Groq's free tier), otherwise local Ollama.
    llm_model: str = "openai/gpt-oss-120b"
    llm_provider: str = "auto"  # auto | anthropic | openai | ollama
    openai_base_url: str = ""
    openai_api_key: str = ""
    ollama_url: str = "http://localhost:11434"
    # Used when LLM_MODEL's daily quota runs out (on Groq each model has its own).
    llm_fallback_model: str = ""
    # Model used as the judge in `rugby-rag eval --answers`.
    judge_model: str = ""

    # Public deployments: max questions per client IP per hour (0 = no limit).
    rate_limit_per_hour: int = 0
    # Repeated questions are answered from memory, without the LLM (0 = off).
    answer_cache_size: int = 256
    answer_cache_hours: float = 24

    @property
    def direct_database_url(self) -> str:
        # Ignore an unpooled URL for another database, e.g. a Neon one from
        # .env.local while DATABASE_URL is overridden to a local Postgres.
        unpooled = self.database_url_unpooled
        if unpooled and _endpoint(unpooled) == _endpoint(self.database_url):
            return unpooled
        return self.database_url


@lru_cache
def get_settings() -> Settings:
    return Settings()
