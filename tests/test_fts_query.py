"""Keyword search: notes with every word first, then notes with any of them.

It used to require EVERY word. Asked in plain language ("which mail provider do
we use for the CRM?") that found nothing at all for 26 of 67 real questions, and
the hybrid search silently ran on vectors alone. Any-word matching alone is no
answer either: it lost 65 of 150 exact identifiers (versions, IPs, file paths)
from the top ten.
"""
import pytest

from brain_mcp.storage.database import BrainDB


@pytest.fixture
def db(tmp_path):
    db = BrainDB(tmp_path / "t.db")
    for name, content in (
        ("mail", "Mailjet is the mail provider for the CRM"),
        ("crm", "The CRM stores leads"),
        ("cat", "Cats sleep all day"),
    ):
        db.upsert_note(path=f"{name}.md", title=name, content=content, content_hash=name,
                       region_idx=0, tags=[], word_count=5, created_at="2026-01-01",
                       modified_at="2026-01-01")
    yield db
    db.close()


def _paths(db, query):
    return [r["path"] for r in db.fts_search(query)]


def test_plain_question_finds_the_note_that_answers_it(db):
    assert _paths(db, "Which mail provider do we use for our CRM?")[0] == "mail.md"


def test_notes_matching_more_words_rank_first(db):
    assert _paths(db, "provider CRM") == ["mail.md", "crm.md"]


def test_no_shared_word_still_finds_nothing(db):
    assert _paths(db, "quantum physics") == []


@pytest.mark.parametrize("query", ["", "   ", "?", "- ? !", '"', '" "'])
def test_query_without_words_finds_nothing_and_does_not_error(db, query, capsys):
    assert _paths(db, query) == []
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("query", [
    'CRM" OR "x', "CRM AND NOT mail", "CRM*", "title:CRM", "NEAR(CRM mail)", "CRM - ?",
])
def test_fts_operators_are_plain_text(db, query, capsys):
    assert "crm.md" in _paths(db, query)
    assert capsys.readouterr().err == ""


def _add(db, path, content):
    db.upsert_note(path=path, title=path, content=content, content_hash=path, region_idx=0,
                   tags=[], word_count=1, created_at="2026-01-01", modified_at="2026-01-01")


@pytest.mark.parametrize("identifier, decoy", [
    ("192.168.1.1", "1 1 1 168 192"),
    ("v1.4.5", "5 4 v1 5 4 v1"),
    ("2026-12-02", "02 12 2026 02 12"),
    ("lib/track.ts", "ts track lib ts track"),
    ("brain_store", "store x brain x store x brain"),
])
@pytest.mark.parametrize("query", ["{}", "What was wrong with {} again?"])
def test_exact_identifier_beats_notes_with_the_same_parts(db, identifier, decoy, query):
    for i in range(12):
        _add(db, f"decoy{i}.md", decoy)
    _add(db, "target.md", f"A long note that mentions {identifier} just once. " + "filler " * 200)
    assert _paths(db, query.format(identifier))[0] == "target.md"


def test_notes_with_every_word_come_before_shorter_partial_matches(db):
    for i in range(12):
        _add(db, f"short{i}.md", "deploy deploy deploy")
    _add(db, "both.md", "deploy " + "filler " * 300 + "rollback")
    assert _paths(db, "deploy rollback")[0] == "both.md"


def test_a_note_is_listed_once_and_the_limit_holds(db):
    rows = [r["path"] for r in db.fts_search("CRM leads mail provider", limit=2)]
    assert len(rows) == len(set(rows)) == 2


@pytest.mark.parametrize("stored, query", [
    ("Die \u00dcbergabe ist fertig", "U\u0308bergabe"),                  # NFD, as macOS writes it
    ("\u0939\u093f\u0928\u094d\u0926\u0940", "\u0939\u093f\u0928\u094d\u0926\u0940"),  # Hindi vowel signs
])
def test_combining_marks_do_not_cut_a_word_apart(db, stored, query):
    _add(db, "marks.md", stored)
    _add(db, "letters.md", "\u0926 x \u0928 x \u0939 x u x bergabe")  # only the fragments
    assert _paths(db, query) == ["marks.md"]
