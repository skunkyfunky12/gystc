# tests/test_tool_store.py
import random
import re
import time

import pytest

from brain_mcp.storage.database import BrainDB
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.tools.store import _strip_brain_tags, handle_brain_store, sanitize_title


def test_sanitize_title_strips_traversal():
    assert sanitize_title("../../etc/passwd") == "etcpasswd"
    assert sanitize_title("normal title") == "normal title"
    assert sanitize_title("a" * 300) == "a" * 200


def test_sanitize_title_strips_special_chars():
    assert sanitize_title('file:name*bad?"yes"') == "filenamebadyes"


def test_store_creates_file(tmp_path, mock_embedder):
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    result = handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="My Note", content="Hello world content", region="Hippocampus",
        tags=["#test"], folder="",
        watcher=None,
    )
    assert result["path"] == "My Note.md"
    assert (vault / "My Note.md").exists()
    assert "Hello world content" in (vault / "My Note.md").read_text(encoding="utf-8")
    db.close()


def test_store_rechunks_on_update(tmp_path, mock_embedder):
    """Editing a note via brain_store must replace its chunk vectors, not leave
    stale ones (search would otherwise return outdated snippets)."""
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)

    body1 = "## Alpha\n" + ("alpha " * 300) + "\n\n## Beta\n" + ("beta " * 300)
    r1 = handle_brain_store(db, vectors, mock_embedder, vault,
                            title="Doc", content=body1, region="Hippocampus", watcher=None)
    note = db.get_note_by_path(r1["path"])
    chunks1 = db.get_chunks_for_note(note["id"])
    assert len(chunks1) >= 2
    assert {c["heading"] for c in chunks1} >= {"Alpha", "Beta"}
    assert all(c["faiss_idx"] is not None for c in chunks1)

    body2 = "## Gamma\n" + ("gamma " * 300) + "\n\n## Delta\n" + ("delta " * 300)
    handle_brain_store(db, vectors, mock_embedder, vault,
                       title="Doc", content=body2, region="Hippocampus", watcher=None)
    chunks2 = db.get_chunks_for_note(note["id"])
    headings2 = {c["heading"] for c in chunks2}
    assert "Gamma" in headings2
    assert "Alpha" not in headings2  # stale chunks were replaced
    assert all(c["faiss_idx"] is not None for c in chunks2)
    db.close()


def test_store_creates_subfolder(tmp_path, mock_embedder):
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    result = handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="Sub Note", content="In a folder", region=None,
        tags=[], folder="Projects",
        watcher=None,
    )
    assert result["path"] == "Projects/Sub Note.md"
    assert (vault / "Projects" / "Sub Note.md").exists()
    db.close()


def test_store_indexes_note(tmp_path, mock_embedder):
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="Indexed", content="Some searchable content", region=None,
        tags=[], folder="", watcher=None,
    )
    assert vectors.size == 1
    row = db.get_note_by_title("Indexed")
    assert row is not None
    assert row["faiss_idx"] == 0
    db.close()


def test_store_adds_brain_tag(tmp_path, mock_embedder):
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="Tagged", content="Content here", region="Hippocampus",
        tags=[], folder="", watcher=None,
    )
    text = (vault / "Tagged.md").read_text(encoding="utf-8")
    assert "#brain/hippocampus" in text
    db.close()


def test_store_sets_pending_write(tmp_path, mock_embedder):
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    # Use a real BrainWatcher to test pending_writes integration
    from brain_mcp.indexer.watcher import BrainWatcher
    watcher = BrainWatcher(vault, lambda p, e: None)
    handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="Pending", content="Content", region=None,
        tags=[], folder="", watcher=watcher,
    )
    assert len(watcher._pending_writes) == 1
    db.close()


def test_store_invalid_region_returns_error(tmp_path, mock_embedder):
    """REVIEW FIX: Invalid region should error, not silently default."""
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    result = handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="Bad Region", content="Content", region="Nonexistent",
        tags=[], folder="", watcher=None,
    )
    assert "error" in result
    db.close()


def test_store_strips_existing_brain_tag(tmp_path, mock_embedder):
    """REVIEW FIX: Changing region should strip old #brain/ tag."""
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="ReTag", content="Old content\n\n#brain/stammhirn\n",
        region="Hippocampus",
        tags=[], folder="", watcher=None,
    )
    text = (vault / "ReTag.md").read_text(encoding="utf-8")
    assert "#brain/hippocampus" in text
    assert "#brain/stammhirn" not in text
    db.close()


def test_store_sanitized_title_warning(tmp_path, mock_embedder):
    """REVIEW FIX: Warn when title was sanitized."""
    vault = tmp_path / "vault"
    vault.mkdir()
    db = BrainDB(tmp_path / "test.db")
    vectors = VectorStore(dimension=384)
    result = handle_brain_store(
        db, vectors, mock_embedder, vault,
        title="bad:title*here", content="Content",
        region=None, tags=[], folder="", watcher=None,
    )
    assert result.get("title_sanitized") is True
    db.close()


# --------------------------------------------------------------------------
# Tag stripping without the quadratic scan (Sonar S8786)
# --------------------------------------------------------------------------

# The pattern _strip_brain_tags replaced, kept as the oracle for everything but
# line breaks: it glued the text around a tag line together.
_OLD_BRAIN_TAG_RE = re.compile(r'\n*#brain/[\w-]+\n?')


def _without_breaks(text):
    return text.replace("\n", "")


_TAG_CASES = [
    "Old content\n\n#brain/stammhirn\n",
    "a #brain/x b",
    "a\n#brain/x\n#brain/y\nb",
    "#brain/x\n\n\n#brain/y",
    "text\r\n#brain/x\r\n",
    "#brain/ no slug\n\n",
    "\n\n\n",
    "",
    "über\n#brain/präfrontal-cortex\nweiter",
]


@pytest.mark.parametrize("text", _TAG_CASES)
def test_strip_brain_tags_matches_the_old_pattern(text):
    assert _without_breaks(_strip_brain_tags(text)) == _without_breaks(_OLD_BRAIN_TAG_RE.sub("", text))


@pytest.mark.parametrize("text, expected", [
    ("Body\n\n#brain/x\n## Update\n", "Body\n\n## Update\n"),
    ("a\n#brain/x\n#brain/y\nb", "a\n\nb"),
    ("a #brain/x b", "a  b"),
    ("#brain/x\nb", "b"),
])
def test_text_around_a_tag_line_stays_apart(text, expected):
    assert _strip_brain_tags(text) == expected


def test_strip_brain_tags_matches_the_old_pattern_on_random_notes():
    rng = random.Random(20260929)
    pieces = ["\n", "\n\n", "\r\n", "#brain/", "#brain/x", "#brain/a-b\n",
              "word", " ", "#", "brain/"]
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert _without_breaks(_strip_brain_tags(text)) == \
            _without_breaks(_OLD_BRAIN_TAG_RE.sub("", text)), repr(text)


def test_strip_brain_tags_is_linear_in_blank_lines():
    """brain_store accepts 1 MB. The old pattern needed minutes for a note made
    mostly of newlines (0.18 s at 20k, quadratic) -- one call blocked the daemon."""
    text = "x" + "\n" * 1_000_000 + "y"
    start = time.perf_counter()
    assert _strip_brain_tags(text) == text
    assert time.perf_counter() - start < 1.0
