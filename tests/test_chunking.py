import pytest

from rugby_rag.chunking import make_chunks
from rugby_rag.parse import load_clauses


@pytest.fixture
def clauses(mini_laws):
    return load_clauses(mini_laws)


def test_law_strategy_groups_by_heading(clauses):
    chunks = make_chunks(clauses, "law", "en")
    obstruction = next(c for c in chunks if "9.1" in c.refs)
    assert obstruction.refs == ["9.1", "9.2"]
    assert obstruction.title == "Law 9 · Foul play › Obstruction"
    assert obstruction.text.startswith("9.1 When a player")
    # each definition is its own chunk
    assert any(c.refs == ["Definitions: Advantage"] for c in chunks)


def test_law_strategy_splits_long_sections(clauses):
    chunks = make_chunks(clauses, "law", "en")
    assert all(len(c.text.split()) < 400 for c in chunks)


def test_clause_strategy_one_per_clause(clauses):
    chunks = make_chunks(clauses, "clause", "en")
    assert len(chunks) == len(clauses)
    assert all(len(c.refs) == 1 for c in chunks)


def test_fixed_strategy_records_overlapping_clauses(clauses):
    chunks = make_chunks(clauses, "fixed", "en")
    every_ref = {r for c in chunks for r in c.refs}
    assert every_ref == {c.ref for c in clauses}
    assert all(len(c.text.split()) <= 200 for c in chunks)


def test_embedding_text_includes_breadcrumb(clauses):
    chunk = make_chunks(clauses, "law", "en")[0]
    assert chunk.embedding_text().startswith(chunk.title)


def test_unknown_strategy(clauses):
    with pytest.raises(ValueError):
        make_chunks(clauses, "semantic", "en")


def test_variation_breadcrumb(clauses):
    chunk = next(c for c in make_chunks(clauses, "law", "en") if c.refs == ["Sevens 5.1"])
    assert chunk.title == "Sevens variations › Law 5 · Time"
