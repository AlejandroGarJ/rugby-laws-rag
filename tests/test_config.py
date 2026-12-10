import pytest

from rugby_rag.config import Settings

POOLED = "postgresql://u:p@ep-x-1-pooler.c-9.eu-central-1.aws.neon.tech/neondb?sslmode=require"
DIRECT = "postgresql://u:p@ep-x-1.c-9.eu-central-1.aws.neon.tech/neondb?sslmode=require"
LOCAL = "postgresql://rag:rag@localhost:5434/rugby"


def settings(url: str, unpooled: str = "") -> Settings:
    return Settings(_env_file=None, database_url=url, database_url_unpooled=unpooled)


@pytest.mark.parametrize(
    ("url", "unpooled", "direct"),
    [
        (POOLED, DIRECT, DIRECT),  # Neon: ingest over the direct connection
        (POOLED, "", POOLED),  # no unpooled URL: use DATABASE_URL
        (LOCAL, DIRECT, LOCAL),  # unpooled URL of another database: ignored
        (POOLED, DIRECT.replace("/neondb", "/other"), POOLED),
    ],
)
def test_direct_database_url(url, unpooled, direct):
    assert settings(url, unpooled).direct_database_url == direct
