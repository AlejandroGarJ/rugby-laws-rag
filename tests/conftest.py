import os
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "mini_laws.txt"


@pytest.fixture
def mini_laws() -> Path:
    return FIXTURE


@pytest.fixture
def database_url() -> str:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    return url
