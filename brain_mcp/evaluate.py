"""Fixed search test: does the search still find the notes it found before?

A question file lists questions together with the note each one should lead to.
The file is yours and lives in ``<data dir>/eval`` (``~/.gystc/eval``), never in
a repository -- real questions name real projects and people:

    [{"q": "which mail provider do we use?", "expect": ["mail-setup"]}]

``expect`` holds path fragments; a question counts as answered by the first
result whose path contains one of them. Run it before and after every change to
the ranking (``python -m brain_mcp eval questions.json``).
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

HIT_LEVELS = (1, 3, 5, 10)


@dataclass(frozen=True)
class Question:
    query: str
    expect: tuple[str, ...]


def _parse_question(item: object) -> Question:
    query = item.get("q") if isinstance(item, dict) else None
    expect = item.get("expect") if isinstance(item, dict) else None
    if not isinstance(query, str) or not query.strip():
        raise ValueError("no text in 'q'")
    # An empty fragment is contained in every path: always rank 1.
    if not isinstance(expect, list) or not expect or not all(
        isinstance(e, str) and e for e in expect
    ):
        raise ValueError("needs 'expect': [\"path fragment\", ...]")
    return Question(query, tuple(expect))


def load_questions(path: Path | str) -> list[Question]:
    """Read a question file; ``ValueError`` on anything that would measure nothing."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: expected a non-empty list of questions")
    questions: dict[str, Question] = {}
    for n, item in enumerate(data, start=1):
        try:
            question = _parse_question(item)
        except ValueError as exc:
            raise ValueError(f"{path}: question {n}: {exc}") from exc
        if question.query in questions:  # reports are keyed by the question text
            raise ValueError(f"{path}: question {n} appears twice: {question.query!r}")
        questions[question.query] = question
    return list(questions.values())


def _matches(path: str, expect: tuple[str, ...]) -> bool:
    return any(fragment in path for fragment in expect)


def first_hit_rank(results: list[dict], expect: tuple[str, ...]) -> int | None:
    """1-based position of the first expected note, or ``None``."""
    for rank, result in enumerate(results, start=1):
        if _matches(result["path"], expect):
            return rank
    return None


def summarize(ranks: Iterable[int | None]) -> dict:
    ranks = list(ranks)
    summary: dict = {"questions": len(ranks)}
    for level in HIT_LEVELS:
        summary[f"hit@{level}"] = sum(1 for r in ranks if r is not None and r <= level)
    summary["mrr"] = sum(1 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0
    return summary


def evaluate(
    questions: list[Question],
    search: Callable[[str], list[dict]],
    indexed_paths: Iterable[str],
) -> dict:
    """Ask every question and return ``{"summary", "ranks", "not_indexed"}``.

    A question whose note is not in the index at all is listed separately: it
    says something about indexing, nothing about the ranking."""
    paths = list(indexed_paths)
    ranks: dict[str, int | None] = {}
    not_indexed: list[str] = []
    for question in questions:
        if not any(_matches(p, question.expect) for p in paths):
            not_indexed.append(question.query)
            continue
        results = search(question.query)
        if results and "error" in results[0]:
            raise RuntimeError(f"search failed for {question.query!r}: {results[0]['error']}")
        ranks[question.query] = first_hit_rank(results, question.expect)
    return {"summary": summarize(ranks.values()), "ranks": ranks, "not_indexed": not_indexed}


def compare(baseline: dict, current: dict) -> dict:
    """Questions answered in only one of two reports (asked in both).

    A note that has left the index since the baseline counts as lost."""
    before = baseline["ranks"]
    after = {**current["ranks"], **dict.fromkeys(current["not_indexed"])}
    shared = [q for q in after if q in before]
    return {
        "lost": [q for q in shared if before[q] is not None and after[q] is None],
        "found": [q for q in shared if before[q] is None and after[q] is not None],
    }
