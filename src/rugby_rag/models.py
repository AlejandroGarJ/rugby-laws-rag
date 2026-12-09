"""Plain data types shared by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Clause:
    """Smallest citable unit of the Laws, as the PDF parser finds it.

    ``ref`` is how a referee would cite it: "9.12" (law 9, clause 12), or
    "Definitions: Advantage" for an entry of the glossary.
    """

    ref: str
    law: str  # "9", or "Definitions"
    law_title: str  # "Juego sucio" / "Foul play"
    heading: str  # sub-heading the clause sits under, e.g. "Obstrucción"
    text: str
    page: int


@dataclass
class Chunk:
    """What gets embedded, indexed and shown to the LLM."""

    refs: list[str]  # every clause the chunk contains, in order
    law: str
    title: str  # breadcrumb: "Ley 9 · Juego sucio › Obstrucción"
    text: str
    page: int
    extra: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Short label used in prompts and in the UI: "9.11–9.13"."""
        if len(self.refs) == 1:
            return self.refs[0]
        return f"{self.refs[0]}–{self.refs[-1]}"

    def embedding_text(self) -> str:
        # The breadcrumb goes in front of the text: "a player must not..."
        # alone does not say it is about obstruction, the heading does.
        return f"{self.title}\n{self.text}"


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    rank: int
    sources: dict[str, int] = field(default_factory=dict)  # retriever -> rank there
