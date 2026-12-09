"""From the World Rugby law book (PDF) to a list of citable clauses.

The book has a regular layout, and the parser leans on it instead of on
generic "split every N characters" logic:

* Every page ends with a footer, "LAWS OF THE GAME RUGBY UNION 2026 57" or
  "56 WORLD RUGBY", followed by a running header with the section name,
  "LAW 9 Foul play". That gives the page number and the law of every line.
* Inside a law, UPPER-CASE lines are headings ("OBSTRUCTION") and clauses
  are numbered "1.", "2."..., restarting in every law. Clause 9.13 is the
  13th numbered clause of law 9, which is how referees cite them.
* Definitions are "Term: meaning" entries; the variations for under-19,
  sevens, 10s and Game-on are "LAW 5: TIME" blocks with the original clause
  and what "Replaced by:" it.
* Diagrams come out of the PDF as stray labels ("Dead-ball line", "10m").
  Lines that wrap inside a paragraph keep a trailing space in the PDF text,
  and labels don't, which is how most of the noise is dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .models import Clause

FOOTER = re.compile(r"^(?:LAWS OF THE GAME RUGBY UNION \d{4} (\d+)|(\d+) WORLD RUGBY)$")
FOOTER_TITLE = re.compile(r"^LAWS OF THE GAME RUGBY UNION \d{4}$")
LAW_HEADER = re.compile(r"^LAW (\d+) (.+)$")
VARIATION_HEADER = re.compile(r"^(UNDER-19|SEVENS|10s|GAME-ON) (?:Law )?[Vv]ariations$")
VARIATION_LAW = re.compile(r"^LAW (\d+): (.+)$")
CLAUSE = re.compile(r"^(\d+)\.\s+(.*)$")
VARIATION_CLAUSE = re.compile(r"^\s*(\d+)\.?\s+(.*)$")
DEFINITION = re.compile(r"^(\d+:\d+|[A-Z0-9‘'“\"][^:]{0,45}?):\s+(.+)$")
HEADING = re.compile(r"^[A-Z][A-Z0-9 ’'&/,()\-–]{2,}$")

VARIATION_NAMES = {"UNDER-19": "Under-19", "SEVENS": "Sevens", "10s": "10s", "GAME-ON": "Game-on"}


@dataclass
class Page:
    number: int
    section: str  # running header: "LAW 9 Foul play", "DEFINITIONS", ...
    lines: list[str]


PDF_ENGINES = ("pdfium", "pypdf")


def pdf_to_text(pdf_path: Path, engine: str = "pdfium") -> str:
    """Plain text of the PDF, one page after another.

    pdfium (Chrome's PDF engine, via pypdfium2) keeps the reading order and
    the spacing of this law book better than pypdf, which splits page
    footers and adds spaces before punctuation; the benchmark workflow checks
    both against the expected clause counts.
    """
    if engine == "pdfium":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(pdf_path))
        return "\n".join(page.get_textpage().get_text_range() for page in pdf)
    if engine == "pypdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
    raise ValueError(f"Unknown PDF engine {engine!r}; choose from {PDF_ENGINES}")


def split_pages(text: str) -> list[Page]:
    """Cut the text at page footers. Two layouts are accepted, depending on
    the PDF-to-text tool: the footer on one line ("56 WORLD RUGBY") or with
    the page number on its own line ("WORLD RUGBY" / "56", or "57" / "LAWS
    OF THE GAME RUGBY UNION 2026"). The running header follows the footer.
    """
    pages: list[Page] = []
    lines = [line.rstrip("\n") for line in text.splitlines()]
    stripped = [line.strip() for line in lines]
    current: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        number, consumed = _footer_at(stripped, i)
        if number is not None:
            section = _last_header(stripped[i + consumed]) if i + consumed < n else ""
            pages.append(Page(number, section, current))
            current = []
            i += consumed + 1
            continue
        current.append(lines[i])
        i += 1
    return pages


HEADER_START = re.compile(
    r"(?=LAW \d+ |DEFINITIONS|UNDER-19 |SEVENS |10s |GAME-ON |PLAYING CHARTER|MATCH OFFICIAL|KEY TO)"
)


def _last_header(line: str) -> str:
    """pdfium sometimes joins two running headers on one line ("LAW 12 Kick-off
    and restart kicks LAW 13 Players on the ground"); the last one is the
    page's own."""
    parts = [p.strip() for p in HEADER_START.split(line) if p.strip()]
    return parts[-1] if parts else line


def _footer_at(lines: list[str], i: int) -> tuple[int | None, int]:
    """(page number, lines used by the footer) if a footer starts at line i."""
    m = FOOTER.match(lines[i])
    if m:
        return int(m.group(1) or m.group(2)), 1
    nxt = lines[i + 1] if i + 1 < len(lines) else ""
    if lines[i] == "WORLD RUGBY" and nxt.isdigit():
        return int(nxt), 2
    if lines[i].isdigit() and FOOTER_TITLE.match(nxt):
        return int(lines[i]), 2
    return None, 0


def _is_heading(line: str) -> bool:
    return bool(HEADING.match(line)) and any(c.isalpha() for c in line) and len(line) < 60


def _ends_paragraph(raw: str) -> bool:
    return not raw.endswith(" ")


def _looks_like_sentence(line: str) -> bool:
    return line.endswith((".", ":", ";", ")")) or line.startswith(("Sanction", "Elite rugby"))


class _Builder:
    """Accumulates the lines of the clause being read."""

    def __init__(self) -> None:
        self.clauses: list[Clause] = []
        self.ref: str | None = None
        self.parts: list[str] = []
        self.meta: tuple[str, str, str, int] = ("", "", "", 0)
        self.open = False  # last line wrapped, so the next one continues it

    def start(self, ref: str, law: str, law_title: str, heading: str, page: int, text: str, raw: str) -> None:
        self.flush()
        self.ref = ref
        self.meta = (law, law_title, heading, page)
        self.parts = [text]
        self.open = not _ends_paragraph(raw)

    def add(self, line: str, raw: str) -> None:
        if self.ref is None:
            return
        # Continuation of a wrapped line, or a new sentence of the same clause
        # ("Sanction: Penalty."). Anything else is a diagram label.
        if (
            self.open
            or _looks_like_sentence(line)
            or re.match(r"^[a-z]\.? |^[ivx]+\. ", line)
            # a wrapped line of several words: prose or a table row, not a label
            or (raw.endswith(" ") and len(line.split()) >= 4)
        ):
            self.parts.append(line)
            self.open = not _ends_paragraph(raw)

    def flush(self) -> None:
        if self.ref is not None:
            law, law_title, heading, page = self.meta
            text = re.sub(r"\s+", " ", " ".join(self.parts)).strip()
            # pypdf puts a space before punctuation: "shoulder-to-shoulder ."
            text = re.sub(r" ([.,;:)])", r"\1", text)
            text = re.sub(r"(\d) \.(\d)", r"\1.\2", text)  # "9 .13" -> "9.13"
            # "...the match.A player sent off" -> missing space in the PDF
            text = re.sub(r"([a-z])\.([A-Z])", r"\1. \2", text)
            if text:
                self.clauses.append(Clause(self.ref, law, law_title, heading, text, page))
        self.ref = None
        self.parts = []
        self.open = False


def parse_laws(text: str, include_variations: bool = True) -> list[Clause]:
    # Hyphens at line breaks come out of the PDF as U+0002 ("team\x02mate");
    # pdfium ends lines with \r\n.
    text = text.replace("\x02", "-").replace("\xa0", " ").replace("\r", "")
    b = _Builder()
    for page in split_pages(text):
        section = page.section
        law_m = LAW_HEADER.match(section)
        var_m = VARIATION_HEADER.match(section)
        if section == "DEFINITIONS" or (section == "" and _has_definitions(page)):
            _parse_definitions(page, b)
        elif law_m:
            _parse_law_page(page, law_m.group(1), law_m.group(2), b)
        elif var_m and include_variations:
            _parse_variation_page(page, VARIATION_NAMES[var_m.group(1)], b)
        else:
            b.flush()
    b.flush()
    return _dedupe(b.clauses)


def _has_definitions(page: Page) -> bool:
    return any(line.strip() == "Definitions" for line in page.lines)


# Per-law state survives page breaks (a clause can continue on the next page).
_law_state: dict[str, str] = {}


def _parse_law_page(page: Page, law: str, title: str, b: _Builder) -> None:
    if _law_state.get("law") != law:
        b.flush()
        _law_state.clear()
        _law_state.update(law=law, heading="", last=0)
    for raw in page.lines:
        line = raw.strip()
        if not line:
            continue
        m = CLAUSE.match(line)
        # Clauses are numbered 1, 2, 3... within a law. A number that breaks
        # the sequence is a table cell or a cross-reference, not a new clause.
        if m and int(m.group(1)) == _law_state["last"] + 1:
            _law_state["last"] = int(m.group(1))
            b.start(f"{law}.{m.group(1)}", law, title, _law_state["heading"], page.number, m.group(2), raw)
        elif line == "PRINCIPLE":
            _law_state["heading"] = "Principle"
            b.start(f"{law} Principle", law, title, "Principle", page.number, "", raw)
            b.open = True
        elif _is_heading(line):
            b.flush()
            _law_state["heading"] = line.capitalize()
        else:
            b.add(line, raw)


def _parse_definitions(page: Page, b: _Builder) -> None:
    for raw in page.lines:
        line = raw.strip()
        if not line or line == "Definitions" or re.fullmatch(r"[A-Z]|0-9", line):
            continue
        m = DEFINITION.match(line)
        if m and not b.open:
            b.start(f"Definitions: {m.group(1)}", "Definitions", "Definitions", "", page.number, line, raw)
        else:
            b.add(line, raw)


def _parse_variation_page(page: Page, variant: str, b: _Builder) -> None:
    if _law_state.get("variant") != variant:
        b.flush()
        _law_state.clear()
        _law_state.update(variant=variant, law="", title="")
    for raw in page.lines:
        line = raw.strip()
        if not line or line in ("Law variations", "Variations", variant.upper()):
            continue
        lm = VARIATION_LAW.match(line)
        if lm:
            b.flush()
            _law_state.update(law=lm.group(1), title=lm.group(2).capitalize())
            continue
        if not _law_state["law"]:
            continue  # preamble ("The laws of the game apply to sevens, subject to...")
        m = VARIATION_CLAUSE.match(raw)
        ref = f"{variant} {_law_state['law']}.{m.group(1)}" if m else None
        if m and ref == b.ref:
            # Same clause: the original text, then "Replaced by:" the new one.
            b.parts.append(m.group(2))
            b.open = not _ends_paragraph(raw)
        elif m:
            b.start(
                ref,
                f"{variant} {_law_state['law']}",
                _law_state["title"],
                f"{variant} variation",
                page.number,
                m.group(2),
                raw,
            )
        else:
            b.add(line, raw)


def _dedupe(clauses: list[Clause]) -> list[Clause]:
    """Merge clauses that got the same ref (e.g. a sub-list numbered 1., 2.)."""
    out: list[Clause] = []
    seen: dict[str, Clause] = {}
    for c in clauses:
        if c.ref in seen:
            seen[c.ref].text += " " + c.text
        else:
            seen[c.ref] = c
            out.append(c)
    return out


def load_clauses(path: Path, include_variations: bool = True, engine: str = "pdfium") -> list[Clause]:
    _law_state.clear()
    text = pdf_to_text(path, engine) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
    return parse_laws(text, include_variations=include_variations)
