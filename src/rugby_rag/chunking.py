"""Turning parsed clauses into chunks.

Three strategies, compared by the benchmark (``rugby-rag eval``):

* ``law``    - clauses that share a heading go together (e.g. all of
  "Obstruction"), split if the group gets long. Follows the structure of the
  document, so a chunk is a self-contained rule.
* ``clause`` - one chunk per numbered clause: the most precise citations, but
  a clause such as "Sanction: penalty" means nothing on its own.
* ``fixed``  - windows of N words with overlap, ignoring structure: the
  usual baseline in RAG tutorials.
"""

from __future__ import annotations

from collections.abc import Iterable

from .models import Chunk, Clause

STRATEGIES = ("law", "clause", "fixed")


def law_label(law: str, lang: str) -> str:
    if law == "Definitions":
        return "Definiciones" if lang == "es" else "Definitions"
    return f"{'Ley' if lang == 'es' else 'Law'} {law}"


def breadcrumb(clause: Clause, lang: str) -> str:
    if clause.heading.endswith(" variation"):
        # "Sevens 9" -> "Sevens variations › Law 9 · Foul play"
        variant, number = clause.law.rsplit(" ", 1)
        return f"{variant} variations › {law_label(number, lang)} · {clause.law_title}"
    parts = [law_label(clause.law, lang)]
    if clause.law_title and clause.law != "Definitions":
        parts[0] += f" · {clause.law_title}"
    if clause.heading:
        parts.append(clause.heading)
    return " › ".join(parts)


def _words(text: str) -> int:
    return len(text.split())


def by_clause(clauses: Iterable[Clause], lang: str) -> list[Chunk]:
    return [
        Chunk(refs=[c.ref], law=c.law, title=breadcrumb(c, lang), text=c.text, page=c.page) for c in clauses
    ]


def by_law(clauses: Iterable[Clause], lang: str, max_words: int = 300) -> list[Chunk]:
    chunks: list[Chunk] = []
    group: list[Clause] = []

    def flush() -> None:
        if group:
            chunks.append(
                Chunk(
                    refs=[c.ref for c in group],
                    law=group[0].law,
                    title=breadcrumb(group[0], lang),
                    text="\n".join(f"{c.ref} {c.text}" for c in group),
                    page=group[0].page,
                )
            )
            group.clear()

    for clause in clauses:
        same_section = group and (group[0].law, group[0].heading) == (clause.law, clause.heading)
        too_long = group and sum(_words(c.text) for c in group) + _words(clause.text) > max_words
        # Glossary entries are independent of each other: one chunk each.
        if not same_section or too_long or clause.law == "Definitions":
            flush()
        group.append(clause)
    flush()
    return chunks


def fixed_size(clauses: list[Clause], lang: str, size: int = 200, overlap: int = 40) -> list[Chunk]:
    """Sliding word windows over the whole text, which ignore headings and laws.

    Each window still records which clauses it overlaps, so that the
    benchmark can score it like the other strategies.
    """
    words: list[tuple[str, Clause]] = []
    for clause in clauses:
        words.extend((w, clause) for w in f"{clause.ref} {clause.text}".split())
    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        window = words[start : start + size]
        if not window:
            break
        owners: list[Clause] = []
        for _, c in window:
            if not owners or owners[-1] is not c:
                owners.append(c)
        first = owners[0]
        chunks.append(
            Chunk(
                refs=[c.ref for c in owners],
                law=first.law,
                title=breadcrumb(first, lang),
                text=" ".join(w for w, _ in window),
                page=first.page,
            )
        )
        if start + size >= len(words):
            break
    return chunks


def make_chunks(clauses: list[Clause], strategy: str, lang: str) -> list[Chunk]:
    if strategy == "law":
        return by_law(clauses, lang)
    if strategy == "clause":
        return by_clause(clauses, lang)
    if strategy == "fixed":
        return fixed_size(clauses, lang)
    raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {STRATEGIES}")
