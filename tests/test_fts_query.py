"""Keyword search matches ANY word of the query, best match first.

It used to require EVERY word. Asked in plain language ("which mail provider do
we use for the CRM?") that found nothing at all for 26 of 67 real questions, and
the hybrid search silently ran on vectors alone.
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
