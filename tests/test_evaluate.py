"""`python -m brain_mcp eval`: the fixed search test.

Search quality was never measured before 2026-12: a change to the ranking could
only be judged by feel. These tests pin the measurement itself -- a wrong
yardstick is worse than none.
"""
import json
import sys

import pytest

from brain_mcp.evaluate import (
    Question, compare, evaluate, first_hit_rank, load_questions, summarize,
)
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# --- question file ---------------------------------------------------------

def test_load_questions(tmp_path):
    f = _write(tmp_path / "q.json", [{"q": "where is x?", "expect": ["notes/x"]}])
    assert load_questions(f) == [Question("where is x?", ("notes/x",))]


@pytest.mark.parametrize("bad", [
    {"q": "not a list"},
    [],
    [{"q": "", "expect": ["a"]}],
    [{"q": "a question", "expect": []}],
    [{"q": "a question", "expect": "a-string-not-a-list"}],
    [{"q": "a question", "expect": [""]}],       # "" is a substring of every path
])
def test_load_questions_rejects_what_would_measure_nothing(tmp_path, bad):
    with pytest.raises(ValueError):
        load_questions(_write(tmp_path / "q.json", bad))


# --- scoring ---------------------------------------------------------------

def test_first_hit_rank_is_one_based_and_none_when_missing():
    results = [{"path": "a.md"}, {"path": "dir/b.md"}]
    assert first_hit_rank(results, ("dir/b",)) == 2
    assert first_hit_rank(results, ("zzz",)) is None


def test_summarize_counts_hits_and_mrr():
    s = summarize([1, 4, None, 2])
    assert (s["questions"], s["hit@1"], s["hit@3"], s["hit@5"], s["hit@10"]) == (4, 1, 2, 3, 3)
    assert s["mrr"] == pytest.approx((1 + 0.25 + 0.5) / 4)


def test_evaluate_leaves_out_questions_whose_note_is_not_indexed():
    """A note that was never indexed says nothing about the ranking."""
    qs = [Question("a", ("a.md",)), Question("gone", ("gone.md",))]
    report = evaluate(qs, search=lambda q: [{"path": "a.md"}], indexed_paths=["a.md"])
    assert report["summary"]["questions"] == 1
    assert report["not_indexed"] == ["gone"]
    assert report["ranks"] == {"a": 1}


def test_evaluate_reports_search_errors_instead_of_counting_a_miss():
    with pytest.raises(RuntimeError, match="boom"):
        evaluate([Question("a", ("a.md",))], search=lambda q: [{"error": "boom"}],
                 indexed_paths=["a.md"])


def test_compare_names_lost_and_found_questions():
    diff = compare({"ranks": {"a": 1, "b": 3, "c": None}},
                   {"ranks": {"a": None, "b": 3, "c": 2}})
    assert diff == {"lost": ["a"], "found": ["c"]}


def test_compare_ignores_questions_missing_on_one_side():
    assert compare({"ranks": {"old": 1}}, {"ranks": {"new": None}}) == {"lost": [], "found": []}


# --- CLI -------------------------------------------------------------------

@pytest.fixture
def eval_env(tmp_path, monkeypatch, mock_embedder):
    """A data dir with two indexed notes, and the model swapped for the mock."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("BRAIN_DATA_DIR", str(data))
    monkeypatch.setattr("brain_mcp.indexer.embedder.SentenceTransformerBackend",
                        lambda *a, **k: mock_embedder)
    db, vectors = BrainDB(data / "brain.db"), VectorStore(384)
    for name in ("alpha", "beta"):
        nid = db.upsert_note(path=f"{name}.md", title=name, content=f"{name} text",
                             content_hash=name, region_idx=0, tags=[], word_count=2,
                             created_at="2026-01-01", modified_at="2026-01-01")
        db.set_faiss_idx(nid, vectors.add(mock_embedder.embed([f"{name} text"]))[0])
    vectors.save(data / "index.faiss")
    db.close()
    return data


def _run_cli(monkeypatch, *argv):
    from brain_mcp.__main__ import main
    monkeypatch.setattr(sys, "argv", ["brain_mcp", "eval", *map(str, argv)])
    main()


def test_cli_eval_prints_and_saves(eval_env, tmp_path, monkeypatch, capsys):
    qs = _write(tmp_path / "q.json", [{"q": "alpha", "expect": ["alpha.md"]}])
    out = tmp_path / "run.json"
    _run_cli(monkeypatch, qs, "--save", out)
    assert "hit@1 1/1" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["ranks"] == {"alpha": 1}


def test_cli_eval_fails_when_fewer_notes_are_found_than_in_the_baseline(
        eval_env, tmp_path, monkeypatch, capsys):
    qs = _write(tmp_path / "q.json", [{"q": "unrelatedword", "expect": ["alpha.md"]}])
    base = _write(tmp_path / "base.json", {"ranks": {"unrelatedword": 1}})
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, qs, "--baseline", base)
    assert exc.value.code == 1
    assert "lost" in capsys.readouterr().out


def test_cli_eval_never_deletes_an_index_it_cannot_read(
        eval_env, tmp_path, monkeypatch, capsys):
    """VectorStore.load() deletes an unreadable file. That is right for writers
    and fatal for a command that only measures."""
    index = eval_env / "index.faiss"
    index.write_bytes(b"not an index")
    qs = _write(tmp_path / "q.json", [{"q": "alpha", "expect": ["alpha.md"]}])
    with pytest.raises(SystemExit) as exc:
        _run_cli(monkeypatch, qs)
    assert exc.value.code == 1
    assert index.read_bytes() == b"not an index"
