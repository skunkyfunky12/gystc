# brain_mcp/storage/relations.py
"""What a note says about older notes: it supersedes or contradicts them.

The Markdown file is the source. Each relation is a line of its own::

    Supersedes: [[02 Projects/Old plan]]

``BrainDB.upsert_note`` copies these lines into the ``relations`` table. The
older note is never edited.
"""
from __future__ import annotations

import re
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from brain_mcp.storage.database import BrainDB

SUPERSEDES = "supersedes"
CONTRADICTS = "contradicts"
KINDS = (SUPERSEDES, CONTRADICTS)

_LINE_RE = re.compile(r"^(Supersedes|Contradicts): \[\[(.+)\]\][ \t\r]*(?:\n|\Z)", re.MULTILINE)


def note_key(name: str) -> str:
    """A note path or title as it is written inside ``[[...]]``: no ``.md``."""
    return name.strip().replace("\\", "/").strip("/").removesuffix(".md")


def parse_relations(content: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {kind: [] for kind in KINDS}
    for kind, name in _LINE_RE.findall(content):
        key = note_key(name)
        if key and key not in found[kind.lower()]:
            found[kind.lower()].append(key)
    return found


def strip_relations(content: str) -> str:
    return _LINE_RE.sub("", content)


def format_relations(relations: dict[str, list[str]]) -> str:
    return "\n".join(f"{kind.capitalize()}: [[{key}]]" for kind in KINDS for key in relations[kind])


def sync_relations(conn: sqlite3.Connection, note_id: int, content: str) -> None:
    """Make the table say what the note says. The caller commits."""
    conn.execute("DELETE FROM relations WHERE source_id=?", (note_id,))
    conn.executemany(
        "INSERT INTO relations (source_id, kind, target) VALUES (?, ?, ?)",
        [(note_id, kind, key) for kind, keys in parse_relations(content).items() for key in keys],
    )


def resolve_note(db: BrainDB, name: str) -> str:
    """Path of the one note called *name* (path or title); ``ValueError`` if
    there is none or more than one."""
    key = note_key(name)
    note = db.get_note_by_path(f"{key}.md")
    if note is not None:
        return note["path"]
    paths = [r["path"] for r in db.execute(
        "SELECT path FROM notes WHERE title=? ORDER BY path LIMIT 5", (key,)).fetchall()]
    if not paths:
        raise ValueError(f"no note '{name}'; use a path from brain_retrieve")
    if len(paths) > 1:
        raise ValueError(f"several notes are called '{name}', use a path: {', '.join(paths)}")
    return paths[0]


class Relations:
    """All relations between existing notes, by path."""

    def __init__(self, rows: list[tuple[str, str, str]]):
        """*rows* are ``(kind, source, target)``, the most recent source last."""
        self._successors: dict[str, list[str]] = {}
        self._contradicts: dict[str, set[str]] = {}
        for kind, source, target in rows:
            if kind == SUPERSEDES:
                self._successors.setdefault(target, []).append(source)
            else:
                self._contradicts.setdefault(target, set()).add(source)
                self._contradicts.setdefault(source, set()).add(target)

    def current(self, path: str) -> str | None:
        """The note that holds today in place of *path*, or ``None`` if *path*
        is not superseded or the notes name each other in a circle."""
        seen = [path]
        while successors := self._successors.get(seen[-1]):
            if successors[-1] in seen:
                return None
            seen.append(successors[-1])
        return seen[-1] if len(seen) > 1 else None

    def supersedes(self, newer: str, older: str) -> bool:
        """Does *newer* replace *older*, directly or through other notes?"""
        seen, todo = {older}, [older]
        while todo:
            for successor in self._successors.get(todo.pop(), []):
                if successor == newer:
                    return True
                if successor not in seen:
                    seen.add(successor)
                    todo.append(successor)
        return False

    def contradicts(self, path: str) -> list[str]:
        return sorted(self._contradicts.get(path, ()))


def load_relations(db: BrainDB) -> Relations:
    """A target is a path; a bare title counts if exactly one note has it."""
    rows = db.execute(
        """SELECT r.kind, s.path AS source, t.path AS target
           FROM relations r
           JOIN notes s ON s.id = r.source_id
           JOIN notes t ON t.id = COALESCE(
               (SELECT id FROM notes WHERE path = r.target || '.md'),
               (SELECT CASE WHEN COUNT(*) = 1 THEN MAX(id) END FROM notes WHERE title = r.target))
           WHERE s.id != t.id
           ORDER BY s.modified_at, s.id"""
    ).fetchall()
    return Relations([(r["kind"], r["source"], r["target"]) for r in rows])
