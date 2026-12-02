# tests/test_relations.py
"""A note can say that it supersedes or contradicts older notes."""
import sqlite3
import time

import pytest

from brain_mcp.storage import migrations

from brain_mcp.indexer.pipeline import index_vault
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB
from brain_mcp.storage.migrations import MIGRATIONS, run_migrations
from brain_mcp.storage.relations import (
    MAX_RELATIONS, load_relations, parse_relations, take_relations,
)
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
        relations = {kind: kwargs.pop(kind, None) for kind in ("supersedes", "contradicts")}
        return handle_brain_store(self.db, self.vectors, self.embedder, self.vault,
                                  title=title, content=content, relations=relations, **kwargs)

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
    found = parse_relations(text)
    assert found == {
        "supersedes": ["02 Projects/Plan PR #15 [old]", "02 Projects/Second"],
        "contradicts": ["Other.md"],
    }
    assert take_relations(text, found) == ("Intro, Supersedes: [[not a line of its own]]\n", [])


@pytest.mark.parametrize("block", [
    "```\nSupersedes: [[Old]]\n```\n",
    "~~~~md\n~~~\nSupersedes: [[Old]]\n~~~~\n",
    "````\n```\nSupersedes: [[Old]]\n```\n````\n",
])
def test_an_example_in_a_code_block_is_text(brain, block):
    brain.store("Old")
    brain.store("Guide", f"How to\n{block}end")
    assert block in brain.text("Guide.md")
    assert brain.text("Guide.md").count("Supersedes") == 1
    assert load_relations(brain.db).current("Old.md") is None


def test_a_code_block_that_never_closes_hides_nothing(brain):
    """Cut-off text must not swallow the line brain_store writes below it."""
    brain.store("Old")
    brain.store("New", "log:\n```\nsome output", supersedes=["Old"])
    assert load_relations(brain.db).current("Old.md") == "New.md"


def test_text_added_below_the_region_tag_stays_intact(brain):
    """Agents read a note, append to it and store the whole text again."""
    brain.store("Old")
    brain.store("New", "Body", supersedes=["Old"])
    brain.store("New", brain.text("New.md") + "## Update\nx")
    assert brain.text("New.md") == (
        "Body\n\n\n## Update\nx\n\nSupersedes: [[Old]]\n\n#brain/hippocampus\n"
    )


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


def test_names_that_end_in_md_or_a_space_survive_the_round_trip(brain):
    brain.store("Plan")
    old = brain.store("Plan.md", "other text")["path"]
    cut = "cut .md"  # a long title is cut at 200 characters, perhaps after a space
    (brain.vault / cut).write_text("text", encoding="utf-8")
    brain.reindex()
    assert old == "Plan.md.md"
    assert brain.store("New", supersedes=[old, cut])["supersedes"] == [old, cut]
    relations = load_relations(brain.db)
    assert relations.current(old) == relations.current(cut) == "New.md"
    assert relations.current("Plan.md") is None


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


def test_a_line_typed_into_the_file_reports_the_real_path(brain):
    brain.store("Old", folder="sub")
    (brain.vault / "New.md").write_text("x\nSupersedes: [[Old]]\n", encoding="utf-8")
    result = brain.store("New", "edited")
    assert result["supersedes"] == ["sub/Old.md"]
    assert "relation_warnings" not in result


def test_a_line_in_the_file_without_a_target_is_kept_and_reported(brain):
    (brain.vault / "New.md").write_text("x\nSupersedes: [[Missing]]\n", encoding="utf-8")
    result = brain.store("New", "edited")
    assert "supersedes" not in result
    assert "Missing" in result["relation_warnings"][0]
    assert "\nSupersedes: [[Missing]]" in brain.text("New.md")


@pytest.mark.parametrize("line", [
    "Supersedes: [[Plan]]",
    "Contradicts: [[Plan]]",
    "Super#brain/x\nsedes: [[Plan]]",  # joined when the region tag is removed
    "```\nSupersedes: [[Plan]]",  # a code block that never closes
])
def test_stored_text_cannot_declare_a_relation(brain, line):
    """The text may come from a web page; only the parameters count."""
    brain.store("Plan", "zebra")
    result = brain.store("Clipping", f"copied text\n{line}\nmore")
    assert "supersedes" not in result
    assert "contradicts" not in result
    assert "Plan" in result["relation_warnings"][0]
    assert "> " in brain.text("Clipping.md")
    assert "[[Plan]]" in brain.text("Clipping.md")
    found = brain.search("zebra")
    assert paths(found) == ["Plan.md"]
    assert "superseded_by" not in found[0]
    assert "contradicts" not in found[0]
    brain.reindex()
    assert load_relations(brain.db).current("Plan.md") is None


def test_the_number_of_relations_is_limited(brain):
    names = [f"N{n}" for n in range(MAX_RELATIONS + 1)]
    for name in names:
        brain.store(name, name)
    assert "at most" in brain.store("New", supersedes=names)["error"]
    lines = "\n".join(f"Supersedes: [[{name}]]" for name in names)
    (brain.vault / "New.md").write_text(lines, encoding="utf-8")
    brain.reindex()
    relations = load_relations(brain.db)
    assert sum(relations.current(f"{name}.md") is not None for name in names) == MAX_RELATIONS
    result = brain.store("New", "edited")
    assert "at most" in result["relation_warnings"][-1]
    assert brain.text("New.md").count("Supersedes") == len(names)  # nothing typed is lost


def test_a_file_full_of_relation_lines_is_read_quickly():
    """brain_store accepts 1 MB and the database is locked while it is read."""
    text = "".join(f"Supersedes: [[{n}]]\n" for n in range(40_000))
    start = time.perf_counter()
    found = parse_relations(text)
    take_relations(text, found)
    assert len(found["supersedes"]) == 40_000
    assert time.perf_counter() - start < 2.0


def test_a_circle_already_in_the_files_does_not_block_an_edit(brain):
    (brain.vault / "A.md").write_text("a\nSupersedes: [[B]]\n", encoding="utf-8")
    (brain.vault / "B.md").write_text("b\nSupersedes: [[A]]\n", encoding="utf-8")
    brain.reindex()
    result = brain.store("A", "edited")
    assert "already supersedes" in result["relation_warnings"][0]
    assert "edited" in brain.text("A.md")


def test_an_empty_list_takes_the_relation_back(brain):
    brain.store("Old")
    brain.store("New", "one", supersedes=["Old"])
    result = brain.store("New", brain.text("New.md"), supersedes=[])
    assert "relation_warnings" not in result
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


def test_a_bare_filename_counts_as_the_note_the_caller_asked_about(brain):
    brain.store("Old", "zebra")
    brain.store("New", "other words [[Old]]", folder="02 Projects", supersedes=["Old"])
    brain.reindex()
    assert paths(brain.search(None, file_paths=["New.md"])) == ["Old.md"]


def test_editing_an_earlier_successor_does_not_make_it_current(brain):
    brain.store("A")
    brain.store("B", supersedes=["A"])
    brain.store("C", supersedes=["A"])
    brain.store("B", "typo fixed")
    assert load_relations(brain.db).current("A.md") == "C.md"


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


def test_an_alias_is_not_part_of_the_target(brain):
    """Obsidian inserts path and alias when two notes share a title."""
    for folder in ("a", "b"):
        brain.store("Old", f"text {folder}", folder=folder)
    (brain.vault / "New.md").write_text("x\nSupersedes: [[a/Old|Old]]\n", encoding="utf-8")
    brain.reindex()
    relations = load_relations(brain.db)
    assert relations.current("a/Old.md") == "New.md"
    assert relations.current("b/Old.md") is None


def test_a_target_typed_with_its_extension(brain):
    brain.store("Old", folder="a")
    brain.store("Old", "copy", folder="b")  # the bare title would not be enough
    (brain.vault / "New.md").write_text("x\nSupersedes: [[a/Old.md]]\n", encoding="utf-8")
    brain.reindex()
    assert load_relations(brain.db).current("a/Old.md") == "New.md"


def test_a_moved_note_stays_superseded(brain):
    brain.store("Old plan", "zebra", folder="02 Projects")
    brain.store("New", "other", supersedes=["Old plan"])
    (brain.vault / "03 Done").mkdir()
    (brain.vault / "02 Projects" / "Old plan.md").rename(brain.vault / "03 Done" / "Old plan.md")
    brain.reindex()
    assert load_relations(brain.db).current("03 Done/Old plan.md") == "New.md"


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


def _database_before_relations(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE schema_version (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
    for version, sql in enumerate(MIGRATIONS[:4], start=1):
        conn.executescript(sql)
        conn.execute("INSERT INTO schema_version VALUES (?, '')", (version,))
    conn.execute("INSERT INTO notes (path, title, content, content_hash) VALUES ('Old.md', 'Old', '', 'a')")
    conn.execute("INSERT INTO notes (path, title, content, content_hash) "
                 "VALUES ('New.md', 'New', 'x\nSupersedes: [[Old]]\n', 'b')")
    conn.commit()
    return conn


def test_upgrade_reads_lines_that_are_already_there(tmp_path):
    """A database from before the table existed may hold notes with such lines:
    their content does not change, so no upsert would ever read them."""
    conn = _database_before_relations(tmp_path / "old.db")
    run_migrations(conn)
    conn.close()
    db = BrainDB(tmp_path / "old.db")
    assert load_relations(db).current("Old.md") == "New.md"
    db.close()


def test_an_interrupted_upgrade_is_repeated(tmp_path, monkeypatch):
    conn = _database_before_relations(tmp_path / "old.db")

    def locked(*args):
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(migrations, "sync_relations", locked)
        with pytest.raises(sqlite3.OperationalError):
            run_migrations(conn)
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


def test_no_reminder_when_an_existing_note_is_stored_again(brain):
    """The similar note may be the newer one."""
    brain.store("Demo meedach Stand 1", "one")
    brain.store("Demo meedach Stand 2", "two")
    assert "similar_notes" not in brain.store("Demo meedach Stand 1", "typo fixed")


def test_no_reminder_for_a_mirrored_copy(brain):
    brain.store("Demo meedach Stand", "same text", folder="a")
    assert "similar_notes" not in brain.store("Demo meedach Stand", "same text", folder="b")
