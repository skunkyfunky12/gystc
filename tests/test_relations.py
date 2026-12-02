# tests/test_relations.py
"""A note can say that it supersedes or contradicts older notes."""
import sqlite3

import pytest

from brain_mcp.indexer.pipeline import index_vault
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB
from brain_mcp.storage.migrations import MIGRATIONS, run_migrations
from brain_mcp.storage.relations import load_relations, parse_relations
from brain_mcp.tools.retrieve import handle_brain_retrieve
from brain_mcp.tools.store import handle_brain_store


class Brain:
    """A vault with its database; the two calls an agent makes."""

    def __init__(self, tmp_path, embedder):
        self.vault = tmp_path / "vault"
        self.vault.mkdir()
        self.db = BrainDB(tmp_path / "test.db")
        self.vectors = VectorStore(dimension=384)
        self.embedder = embedder

    def store(self, title, content="text", **kwargs):
        kwargs.setdefault("region", "Hippocampus")
        return handle_brain_store(self.db, self.vectors, self.embedder, self.vault,
                                  title=title, content=content, **kwargs)

    def search(self, query, **kwargs):
        return handle_brain_retrieve(self.db, self.vectors, self.embedder, query=query,
                                     fts_only=True, **kwargs)

    def text(self, path):
        return (self.vault / path).read_text(encoding="utf-8")

    def reindex(self):
        index_vault(self.db, self.vectors, self.embedder, self.vault, {})


@pytest.fixture
def brain(tmp_path, mock_embedder):
    b = Brain(tmp_path, mock_embedder)
    yield b
    b.db.close()


def paths(results):
    return [r["path"] for r in results]


# --- the lines in the file ---

def test_parse_reads_whole_lines_only():
    text = (
        "Intro, Supersedes: [[not a line of its own]]\n"
        "Supersedes: [[02 Projects/Plan PR #15 [old]]]\r\n"
        "Contradicts: [[Other.md]]  \n"
        "Supersedes: [[02 Projects\\Second]]"
    )
    assert parse_relations(text) == {
        "supersedes": ["02 Projects/Plan PR #15 [old]", "02 Projects/Second"],
        "contradicts": ["Other"],
    }


def test_store_writes_the_line_above_the_region_tag(brain):
    brain.store("Old plan", folder="02 Projects")
    old = brain.text("02 Projects/Old plan.md")
    result = brain.store("New plan", "Body", supersedes=["02 Projects/Old plan.md"])
    assert result["supersedes"] == ["02 Projects/Old plan.md"]
    assert brain.text("New plan.md") == (
        "Body\n\nSupersedes: [[02 Projects/Old plan]]\n\n#brain/hippocampus\n"
    )
    assert brain.text("02 Projects/Old plan.md") == old  # never touched


# --- what may be named ---

def test_target_by_unique_title(brain):
    brain.store("Old plan", folder="02 Projects")
    assert brain.store("New", supersedes=["Old plan"])["supersedes"] == ["02 Projects/Old plan.md"]


@pytest.mark.parametrize("target, reason", [
    ("Missing", "no note"),
    ("Twice", "several notes"),
    ("New", "itself"),
])
def test_a_bad_target_writes_nothing(brain, target, reason):
    brain.store("Twice", folder="a")
    brain.store("Twice", folder="b")
    brain.store("New", "first version")
    before = brain.text("New.md")
    result = brain.store("New", "second version", supersedes=[target])
    assert reason in result["error"]
    assert brain.text("New.md") == before


def test_a_circle_is_refused(brain):
    brain.store("A")
    brain.store("B", supersedes=["A"])
    brain.store("C", supersedes=["B"])
    result = brain.store("A", "changed", supersedes=["C"])
    assert "already supersedes" in result["error"]
    assert "changed" not in brain.text("A.md")


# --- storing the note again ---

def test_relation_survives_an_edit_that_does_not_mention_it(brain):
    brain.store("Old")
    brain.store("New", "one", supersedes=["Old"])
    brain.store("New", "two")
    assert brain.text("New.md").count("Supersedes: [[Old]]") == 1
    assert load_relations(brain.db).current("Old.md") == "New.md"


def test_resending_the_file_text_does_not_repeat_the_line(brain):
    brain.store("Old")
    brain.store("New", "one", supersedes=["Old"])
    brain.store("New", brain.text("New.md"), supersedes=["Old"])
    assert brain.text("New.md").count("Supersedes:") == 1


def test_an_empty_list_takes_the_relation_back(brain):
    brain.store("Old")
    brain.store("New", "one", supersedes=["Old"])
    brain.store("New", "one", supersedes=[])
    assert "Supersedes" not in brain.text("New.md")
    assert load_relations(brain.db).current("Old.md") is None


# --- search ---

def test_successor_comes_right_before_the_note_it_replaces(brain):
    brain.store("Old", "zebra zebra zebra")
    brain.store("Unrelated", "zebra zebra")
    brain.store("New", "zebra among many other words that make it a weaker match", supersedes=["Old"])
    results = brain.search("zebra")
    found = paths(results)
    assert found.index("New.md") == found.index("Old.md") - 1
    assert len(found) == len(set(found)) == 3
    assert next(r for r in results if r["path"] == "Old.md")["superseded_by"] == "New.md"
    assert "superseded_by" not in next(r for r in results if r["path"] == "New.md")


def test_successor_is_fetched_when_the_search_missed_it(brain):
    brain.store("Old", "zebra")
    brain.store("New", "completely different words", supersedes=["Old"])
    results = brain.search("zebra", limit=2)
    assert paths(results) == ["New.md", "Old.md"]
    assert results[0]["match_type"] == "successor"


def test_limit_holds_and_the_current_note_wins(brain):
    brain.store("Old", "zebra")
    brain.store("New", "completely different words", supersedes=["Old"])
    assert paths(brain.search("zebra", limit=1)) == ["New.md"]


def test_region_filter_is_kept(brain):
    brain.store("Old", "zebra", region="Hippocampus")
    brain.store("New", "other", region="Amygdala", supersedes=["Old"])
    results = brain.search("zebra", region="Hippocampus")
    assert paths(results) == ["Old.md"]
    assert results[0]["superseded_by"] == "New.md"


def test_the_note_the_caller_asked_about_is_not_added(brain):
    """file_paths are the caller's context; the result lists other notes."""
    brain.store("Old", "zebra")
    brain.store("New", "other words", supersedes=["Old"])
    results = brain.search("zebra", file_paths=["New.md"])
    assert paths(results) == ["Old.md"]
    assert results[0]["superseded_by"] == "New.md"


def test_a_chain_names_the_newest_note(brain):
    brain.store("A", "zebra")
    brain.store("B", "second", supersedes=["A"])
    brain.store("C", "third", supersedes=["B"])
    results = brain.search("zebra")
    assert paths(results) == ["C.md", "A.md"]
    assert results[1]["superseded_by"] == "C.md"


def test_a_hand_written_circle_changes_nothing(brain):
    (brain.vault / "A.md").write_text("zebra\nSupersedes: [[B]]\n", encoding="utf-8")
    (brain.vault / "B.md").write_text("zebra\nSupersedes: [[A]]\n", encoding="utf-8")
    brain.reindex()
    results = brain.search("zebra")
    assert sorted(paths(results)) == ["A.md", "B.md"]
    assert all("superseded_by" not in r for r in results)


def test_contradiction_is_shown_on_both_sides_and_keeps_the_order(brain):
    brain.store("Claim", "zebra zebra zebra")
    brain.store("Doubt", "zebra plus several other words", contradicts=["Claim"])
    results = brain.search("zebra")
    assert paths(results) == ["Claim.md", "Doubt.md"]
    assert results[0]["contradicts"] == ["Doubt.md"]
    assert results[1]["contradicts"] == ["Claim.md"]


# --- the index follows the files ---

def test_relation_typed_in_an_editor_is_indexed(brain):
    """Obsidian completes a link to the bare title."""
    (brain.vault / "sub").mkdir()
    (brain.vault / "sub" / "Old.md").write_text("zebra", encoding="utf-8")
    (brain.vault / "New.md").write_text("other\n\nSupersedes: [[Old]]\n", encoding="utf-8")
    brain.reindex()
    assert load_relations(brain.db).current("sub/Old.md") == "New.md"


def test_a_bare_title_shared_by_two_notes_supersedes_neither(brain):
    for folder in ("a", "b"):
        (brain.vault / folder).mkdir()
        (brain.vault / folder / "Twice.md").write_text(f"zebra {folder}", encoding="utf-8")
    (brain.vault / "New.md").write_text("other\n\nSupersedes: [[Twice]]\n", encoding="utf-8")
    brain.reindex()
    relations = load_relations(brain.db)
    assert relations.current("a/Twice.md") is None
    assert relations.current("b/Twice.md") is None


def test_deleting_the_successor_frees_the_old_note(brain):
    brain.store("Old", "zebra")
    brain.store("New", "other", supersedes=["Old"])
    (brain.vault / "New.md").unlink()
    brain.reindex()
    assert paths(brain.search("zebra")) == ["Old.md"]
    assert load_relations(brain.db).current("Old.md") is None


def test_upgrade_reads_lines_that_are_already_there(tmp_path):
    """A database from before the table existed may hold notes with such lines:
    their content does not change, so no upsert would ever read them."""
    conn = sqlite3.connect(tmp_path / "old.db")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
    for version, sql in enumerate(MIGRATIONS[:4], start=1):
        conn.executescript(sql)
        conn.execute("INSERT INTO schema_version VALUES (?, '')", (version,))
    conn.execute("INSERT INTO notes (path, title, content, content_hash) VALUES ('Old.md', 'Old', '', 'a')")
    conn.execute("INSERT INTO notes (path, title, content, content_hash) "
                 "VALUES ('New.md', 'New', 'x\nSupersedes: [[Old]]\n', 'b')")
    conn.commit()
    run_migrations(conn)
    conn.close()
    db = BrainDB(tmp_path / "old.db")
    assert load_relations(db).current("Old.md") == "New.md"
    db.close()


# --- the reminder ---

def test_store_names_older_notes_with_nearly_the_same_title(brain):
    for title in ("Demo meedach — Stand 23.11.2026 0615", "Demo moss — Stand 23.11.2026 0800", "Backup plan", "Travel costs"):
        brain.store(title, f"about {title}")
    result = brain.store("Demo meedach — Stand 24.11.2026 1155", "newer")
    assert [n["path"] for n in result["similar_notes"]] == ["Demo meedach — Stand 23.11.2026 0615.md"]
    assert "supersedes" in result["hint"]


def test_no_reminder_for_one_shared_word_or_a_date(brain):
    brain.store("Session 2026-12-01", "a")
    brain.store("2026-12-01", "b")
    assert "similar_notes" not in brain.store("Session 2026-12-02", "c")
    assert "similar_notes" not in brain.store("2026-12-02", "d")


def test_no_reminder_for_a_single_shared_word_however_rare(brain):
    for n in range(18):
        brain.store(f"Demo customer{n}", f"text {n}")
    brain.store("Zulu", "something else")
    assert "similar_notes" not in brain.store("Demo Zulu", "new")


def test_no_reminder_for_notes_already_dealt_with(brain):
    brain.store("Demo meedach Stand 1", "one")
    brain.store("Demo meedach Stand 2", "two", supersedes=["Demo meedach Stand 1"])
    result = brain.store("Demo meedach Stand 3", "three", supersedes=["Demo meedach Stand 2"])
    assert "similar_notes" not in result


def test_no_reminder_for_a_mirrored_copy(brain):
    brain.store("Demo meedach Stand", "same text", folder="a")
    assert "similar_notes" not in brain.store("Demo meedach Stand", "same text", folder="b")
