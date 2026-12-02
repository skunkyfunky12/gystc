"""The vector index and brain.db must agree on which vector belongs to which row.

Measured 2026-12-02 on a real vault: 11,594 of 20,335 vectors (57%) belonged to
no row any more. Two notes with the same title in different folders leaked new
vectors on every single reconcile, and a killed writer leaves the two files out
of step because brain.db commits at once while index.faiss is saved every minute.
"""
import threading
import types

import pytest

from brain_mcp import server
from brain_mcp.indexer.consistency import heal_index
from brain_mcp.indexer.pipeline import index_vault
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB

LONG = "\n".join(f"## Part {i}\n" + f"word{i} " * 120 for i in range(6))


@pytest.fixture
def db(tmp_path):
    db = BrainDB(tmp_path / "t.db")
    yield db
    db.close()


def _stamps(db):
    return [r[0] for r in db.execute(
        "SELECT faiss_idx FROM notes WHERE faiss_idx IS NOT NULL "
        "UNION ALL SELECT faiss_idx FROM chunks WHERE faiss_idx IS NOT NULL").fetchall()]


def _add_note(db, name, faiss_idx=None):
    return db.upsert_note(path=f"{name}.md", title=name, content=name, content_hash=name,
                          region_idx=0, tags=[], word_count=1, created_at="2026-01-01",
                          modified_at="2026-01-01", faiss_idx=faiss_idx)


# --- notes are identified by path, not by title ------------------------------

@pytest.fixture
def twin_vault(tmp_path):
    vault = tmp_path / "vault"
    for folder in ("a", "b"):
        (vault / folder).mkdir(parents=True)
        (vault / folder / "Twin.md").write_text(
            f"{folder} links to [[Target {folder}]]\n{LONG} {folder}", encoding="utf-8")
        (vault / f"Target {folder}.md").write_text("x", encoding="utf-8")
    return vault


def test_same_title_does_not_leak_vectors_on_every_reconcile(db, twin_vault, mock_embedder):
    vectors = VectorStore(384)
    sizes = []
    for _ in range(3):
        index_vault(db, vectors, mock_embedder, twin_vault, {})
        sizes.append(vectors.size)
    assert sizes[0] == sizes[1] == sizes[2] == len(_stamps(db))


def test_each_note_of_the_same_title_keeps_its_own_chunks(db, twin_vault, mock_embedder):
    index_vault(db, VectorStore(384), mock_embedder, twin_vault, {})
    counts = [len(db.get_chunks_for_note(db.get_note_by_path(f"{f}/Twin.md")["id"]))
              for f in ("a", "b")]
    assert counts[0] == counts[1] > 0


def test_each_note_of_the_same_title_keeps_its_own_links(db, twin_vault, mock_embedder):
    index_vault(db, VectorStore(384), mock_embedder, twin_vault, {})
    for folder in ("a", "b"):
        twin = db.get_note_by_path(f"{folder}/Twin.md")["id"]
        target = db.get_note_by_path(f"Target {folder}.md")["id"]
        assert db.get_neighbor_ids(twin) == {target}


def test_renamed_section_updates_the_chunk_heading(db, tmp_path, mock_embedder):
    """Only the body was compared, so the search kept naming the old section."""
    note = tmp_path / "vault" / "n.md"
    note.parent.mkdir()
    note.write_text(LONG, encoding="utf-8")
    vectors = VectorStore(384)
    index_vault(db, vectors, mock_embedder, note.parent, {})
    note.write_text(LONG.replace("## Part 3", "## Renamed"), encoding="utf-8")
    index_vault(db, vectors, mock_embedder, note.parent, {})
    headings = [c["heading"] for c in db.get_chunks_for_note(db.get_note_by_path("n.md")["id"])]
    assert "Renamed" in headings
    assert "Part 3" not in headings


# --- heal_index --------------------------------------------------------------

def _saved(vectors, tmp_path):
    """A store as a fresh writer sees it: read back from disk."""
    vectors.save(tmp_path / "i.faiss")
    return VectorStore.load(tmp_path / "i.faiss")


def test_heal_drops_vectors_no_row_points_to(db, tmp_path, mock_embedder):
    vectors = VectorStore(384)
    kept, dead = vectors.add(mock_embedder.embed(["kept", "dead"]))
    _add_note(db, "kept", faiss_idx=kept)
    vectors = _saved(vectors, tmp_path)
    assert heal_index(db, vectors) == (1, 0)
    assert vectors.reconstruct(kept) is not None
    assert vectors.reconstruct(dead) is None


def test_heal_clears_stamps_whose_vector_is_gone(db, tmp_path, mock_embedder):
    """A writer killed before the next periodic save: the row says 'embedded',
    the vector never reached the disk, and the next new vector would take over
    that id -- search then shows the wrong note."""
    vectors = VectorStore(384)
    first = vectors.add(mock_embedder.embed(["kept"]))[0]
    kept = _add_note(db, "kept", faiss_idx=first)
    lost = _add_note(db, "lost", faiss_idx=first + 1)
    db.replace_chunks(lost, [{"heading": "", "content": "c", "content_hash": "c",
                              "word_count": 1, "chunk_idx": 0}])
    db.set_chunk_faiss_idx(lost, 0, first + 2)
    assert heal_index(db, _saved(vectors, tmp_path)) == (0, 2)
    assert db.get_note_by_id(kept)["faiss_idx"] == first
    assert db.get_note_by_id(lost)["faiss_idx"] is None
    assert db.get_chunks_for_note(lost)[0]["faiss_idx"] is None


def test_heal_distrusts_a_vector_claimed_twice(db, tmp_path, mock_embedder):
    """Nobody can tell which of the two rows the vector was made from."""
    vectors = VectorStore(384)
    shared = vectors.add(mock_embedder.embed(["x"]))[0]
    a, b = _add_note(db, "a", faiss_idx=shared), _add_note(db, "b", faiss_idx=shared)
    vectors = _saved(vectors, tmp_path)
    assert heal_index(db, vectors) == (1, 2)
    assert db.get_note_by_id(a)["faiss_idx"] is db.get_note_by_id(b)["faiss_idx"] is None
    assert vectors.size == 0


def test_heal_recovers_from_a_lost_index_file(db, tmp_path):
    _add_note(db, "a", faiss_idx=0)
    assert heal_index(db, VectorStore.load(tmp_path / "missing.faiss")) == (0, 1)
    assert not db.has_faiss_stamps()


def test_heal_leaves_a_consistent_index_alone(db, tmp_path, mock_embedder):
    vectors = VectorStore(384)
    _add_note(db, "a", faiss_idx=vectors.add(mock_embedder.embed(["a"]))[0])
    vectors = _saved(vectors, tmp_path)
    before = db._conn.total_changes
    assert heal_index(db, vectors) == (0, 0)
    assert db._conn.total_changes == before
    assert not vectors.dirty


def test_heal_spares_a_vector_that_is_about_to_be_stamped(db, tmp_path, mock_embedder):
    """brain_store adds the vector first and stamps the row afterwards; a writer
    taking over in between must not drop it."""
    vectors = _saved(VectorStore(384), tmp_path)
    fresh = vectors.add(mock_embedder.embed(["being stored right now"]))[0]
    assert heal_index(db, vectors) == (0, 0)
    assert vectors.reconstruct(fresh) is not None


# --- only a changed index is written to disk ---------------------------------

def test_store_is_dirty_only_after_a_change(tmp_path, mock_embedder):
    vectors = VectorStore(384)
    assert not vectors.dirty
    ids = vectors.add(mock_embedder.embed(["a"]))
    assert vectors.dirty
    vectors = _saved(vectors, tmp_path)
    assert not vectors.dirty
    vectors.remove([])
    assert not vectors.dirty
    vectors.remove(ids)
    assert vectors.dirty


def test_failed_save_stays_dirty(tmp_path, mock_embedder):
    vectors = VectorStore(384)
    vectors.add(mock_embedder.embed(["a"]))
    with pytest.raises(Exception):
        vectors.save(tmp_path / "no" / "such" / "dir" / "i.faiss")
    assert vectors.dirty
    vectors.save(tmp_path / "i.faiss")
    assert not vectors.dirty


# --- embedding races the watcher ---------------------------------------------

def test_stamping_a_replaced_chunk_reports_the_orphan(db):
    """The note was edited while its old chunks were being embedded: their
    vectors belong to text that no longer exists."""
    note = _add_note(db, "n")
    chunk = {"heading": "", "content": "old", "content_hash": "o", "word_count": 1, "chunk_idx": 0}
    db.replace_chunks(note, [chunk])
    old_row = db.get_chunks_for_note(note)[0]["id"]
    db.replace_chunks(note, [{**chunk, "content": "new", "content_hash": "n"}])
    assert db.stamp_chunks([(old_row, 7)]) == [7]
    assert db.get_chunks_for_note(note)[0]["faiss_idx"] is None


def test_stamping_a_chunk_twice_reports_the_displaced_vector(db):
    note = _add_note(db, "n")
    db.replace_chunks(note, [{"heading": "", "content": "c", "content_hash": "c",
                              "word_count": 1, "chunk_idx": 0}])
    row = db.get_chunks_for_note(note)[0]["id"]
    assert db.stamp_chunks([(row, 7)]) == []
    assert db.stamp_chunks([(row, 8)]) == [7]
    assert db.get_chunks_for_note(note)[0]["faiss_idx"] == 8


# --- every writer path runs the check ------------------------------------------

def _index_with_a_dead_vector(data_dir, mock_embedder):
    vectors = VectorStore(384)
    vectors.add(mock_embedder.embed(["dead"]))
    vectors.save(data_dir / "index.faiss")


@pytest.fixture
def writer_env(tmp_path, monkeypatch, mock_embedder):
    data, vault = tmp_path / "data", tmp_path / "vault"
    data.mkdir()
    (vault / "Archive").mkdir(parents=True)
    (vault / "note.md").write_text("hello", encoding="utf-8")
    (vault / "Archive" / "old.md").write_text("old", encoding="utf-8")
    monkeypatch.setenv("BRAIN_DATA_DIR", str(data))
    monkeypatch.setenv("BRAIN_VAULT_PATH", str(vault))
    (data / "config.json").write_text('{"exclude_dirs": ["Archive"]}', encoding="utf-8")
    monkeypatch.setattr("brain_mcp.indexer.embedder.SentenceTransformerBackend",
                        lambda *a, **k: mock_embedder)
    _index_with_a_dead_vector(data, mock_embedder)
    return data


def test_cli_index_drops_dead_vectors(writer_env, monkeypatch):
    import sys
    from brain_mcp.__main__ import main
    monkeypatch.setattr(sys, "argv", ["brain_mcp", "index"])
    main()
    assert VectorStore.load(writer_env / "index.faiss").size == 1


@pytest.fixture
def saver(tmp_path, mock_embedder, monkeypatch):
    """Runs the periodic saver for five ticks; returns how often it saved."""
    class Counting(VectorStore):
        saves = 0

        def save(self, path):
            super().save(path)
            self.saves += 1

    vectors = Counting(384)
    vectors.add(mock_embedder.embed(["a"]))
    index_path = tmp_path / "i.faiss"
    state = types.SimpleNamespace(
        _shut_done=False, _shutdown_lock=threading.Lock(), is_writer=True, vectors=vectors,
        config=types.SimpleNamespace(index_path=index_path))

    def run(on_tick=lambda n: None):
        ticks = iter(range(5))

        def tick(_seconds):
            n = next(ticks, None)
            if n is None:
                state._shut_done = True
            else:
                on_tick(n)

        monkeypatch.setattr("time.sleep", tick)
        server._periodic_faiss_save(state)
        return vectors.saves

    return types.SimpleNamespace(run=run, index_path=index_path)


def test_periodic_save_skips_an_unchanged_index(saver):
    """A 31 MB index written every minute is 45 GB a day, changed or not."""
    assert saver.run() == 1


def test_periodic_save_restores_a_deleted_index_file(saver):
    """VectorStore.load() in another process deletes a file it cannot read."""
    assert saver.run(on_tick=lambda n: n == 3 and saver.index_path.unlink()) == 2
    assert saver.index_path.exists()


def test_load_can_be_told_to_keep_an_unreadable_file(tmp_path):
    path = tmp_path / "i.faiss"
    path.write_bytes(b"busy")
    with pytest.raises(RuntimeError):
        VectorStore.load(path, delete_corrupt=False)
    assert path.read_bytes() == b"busy"
