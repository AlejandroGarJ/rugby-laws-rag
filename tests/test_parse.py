from rugby_rag.parse import load_clauses, split_pages


def by_ref(path):
    return {c.ref: c for c in load_clauses(path)}


def test_pages_get_number_and_section(mini_laws):
    pages = split_pages(mini_laws.read_text(encoding="utf-8"))
    assert [(p.number, p.section) for p in pages][:3] == [
        (2, "CONTENTS"),
        (3, "DEFINITIONS"),
        (4, "LAW 9 Foul play"),
    ]


def test_clauses_are_numbered_per_law(mini_laws):
    clauses = by_ref(mini_laws)
    assert clauses["9.1"].heading == "Obstruction"
    assert clauses["9.3"].heading == "Dangerous play"
    assert clauses["9.1"].law_title == "Foul play"
    assert clauses["5.1"].text.startswith("A match lasts no longer than 80 minutes")


def test_principle_and_sanction(mini_laws):
    clauses = by_ref(mini_laws)
    assert clauses["9 Principle"].text.startswith("A player who commits foul play")
    assert clauses["9.2"].text.endswith("Sanction: Penalty.")


def test_clause_continues_across_pages(mini_laws):
    c = by_ref(mini_laws)["9.4"]
    assert "so that their head makes contact" in c.text
    assert c.page == 5


def test_diagram_labels_and_table_numbers_are_not_clauses(mini_laws):
    clauses = by_ref(mini_laws)
    assert "Late charging the kicker" not in clauses["9.3"].text
    assert "9.22" not in clauses  # out-of-sequence number = table cell


def test_definitions(mini_laws):
    clauses = by_ref(mini_laws)
    assert clauses["Definitions: 22"].text.startswith("22: The area")
    assert clauses["Definitions: 50:22"].text.endswith("opposition’s 22.")
    assert "infringement by the opposition" in clauses["Definitions: Advantage"].text


def test_variation_keeps_original_and_replacement(mini_laws):
    c = by_ref(mini_laws)["Sevens 5.1"]
    assert "80 minutes" in c.text and "Replaced by: A match lasts 14 minutes" in c.text
    assert c.law == "Sevens 5"


def test_footer_with_page_number_on_its_own_line():
    text = (
        "1. A player must not obstruct .\nWORLD RUGBY\n56\nLAW 9 Foul play\n"
        "2. A player must not retaliate.\n57\nLAWS OF THE GAME RUGBY UNION 2026\nLAW 9 Foul play\n"
    )
    pages = split_pages(text)
    assert [(p.number, p.section) for p in pages] == [(56, "LAW 9 Foul play"), (57, "LAW 9 Foul play")]
    from rugby_rag.parse import parse_laws

    clauses = parse_laws(text)
    assert [(c.ref, c.text, c.page) for c in clauses] == [
        ("9.1", "A player must not obstruct.", 56),
        ("9.2", "A player must not retaliate.", 57),
    ]


def test_joined_running_headers_keep_the_last():
    from rugby_rag.parse import _last_header

    assert _last_header("LAW 12 Kick-off and restart kicks LAW 13 Players on the ground") == (
        "LAW 13 Players on the ground"
    )
    assert _last_header("LAW 15 Ruck LAW 15 Ruck") == "LAW 15 Ruck"
    assert _last_header("SEVENS Law variations") == "SEVENS Law variations"
    assert _last_header("DEFINITIONS") == "DEFINITIONS"
