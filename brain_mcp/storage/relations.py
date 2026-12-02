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
# Per note and kind; more lines in a file are ignored.
MAX_RELATIONS = 20

_LINE_RE = re.compile(r"(Supersedes|Contradicts): \[\[(.+)\]\]\s*")
_FENCE_RE = re.compile(r" {0,3}(`{3,}|~{3,})")

# The note a relation means. Literal first, a file may really be called
# "Plan.md.md". A note that was moved is found by its title, if it is the only
# one with it. Takes the prefix of the two values: "r." or ":".
_TARGET_ID = """COALESCE(
    (SELECT id FROM notes WHERE path = {0}target || '.md'),
    (SELECT id FROM notes WHERE path = {0}target),
    (SELECT CASE WHEN COUNT(*) = 1 THEN MAX(id) END FROM notes WHERE title = {0}title))"""


def link_key(path: str) -> str:
    """A note path as it is written inside ``[[...]]``."""
    return path.removesuffix(".md")


def _title_of(key: str) -> str:
    return key.rsplit("/", 1)[-1]


def _read_line(line: str) -> tuple[str, str] | None:
    relation = _LINE_RE.fullmatch(line)
    if relation is None:
        return None
    # Obsidian appends "|alias" when it links to a path.
    key = relation[2].split("|")[0].replace("\\", "/")
    return (relation[1].lower(), key) if key else None


def _relation_lines(lines: list[str]) -> dict[int, tuple[str, str]]:
    """Line number -> ``(kind, key)``. Lines in a code block are text; one that
    never closes is cut-off text, not a block."""
    declared: dict[int, tuple[str, str]] = {}
    fenced: dict[int, tuple[str, str]] = {}
    fence = ""
    for n, line in enumerate(lines):
        mark = _FENCE_RE.match(line)
        if mark and not fence:
            fence = mark[1]
        elif mark and mark[1].startswith(fence) and line.strip() == mark[1]:
            fence = ""
            fenced.clear()
        elif relation := _read_line(line):
            (fenced if fence else declared)[n] = relation
    return declared | fenced


def parse_relations(content: str) -> dict[str, list[str]]:
    found: dict[str, dict[str, None]] = {kind: {} for kind in KINDS}
    for kind, key in _relation_lines(content.splitlines()).values():
        found[kind][key] = None
    return {kind: list(keys) for kind, keys in found.items()}


def take_relations(content: str, known: dict[str, list[str]]) -> tuple[str, list[str]]:
    """*content* without the relation lines in *known*, and the other such lines.

    Those stay in the text as quotes, which declare nothing: what an agent
    stores may be copied from anywhere and must not mark notes as outdated."""
    lines = content.splitlines(keepends=True)
    known_keys = {kind: set(keys) for kind, keys in known.items()}
    unknown = []
    for n, (kind, key) in _relation_lines(lines).items():
        if key in known_keys[kind]:
            lines[n] = ""
        else:
            unknown.append(lines[n].strip())
            lines[n] = f"> {lines[n]}"
    return "".join(lines), unknown


def format_relations(relations: dict[str, list[str]]) -> str:
    return "\n".join(f"{kind.capitalize()}: [[{key}]]" for kind in KINDS for key in relations[kind])


def sync_relations(conn: sqlite3.Connection, note_id: int, content: str) -> None:
    """Make the table say what the note says. The caller commits."""
    conn.execute("DELETE FROM relations WHERE source_id=?", (note_id,))
    conn.executemany(
        "INSERT INTO relations (source_id, kind, target, title) VALUES (?, ?, ?, ?)",
        [(note_id, kind, key, _title_of(key))
         for kind, keys in parse_relations(content).items() for key in keys[:MAX_RELATIONS]],
    )


def resolve_target(db: BrainDB, key: str) -> str | None:
    """Path of the note ``[[key]]`` means, the same way search reads it."""
    row = db.execute(f"SELECT path FROM notes WHERE id = {_TARGET_ID.format(':')}",
                     {"target": key, "title": _title_of(key)}).fetchone()
    return row["path"] if row else None


def resolve_note(db: BrainDB, name: str) -> str:
    """Path of the one note an agent calls *name* (path or title); ``ValueError``
    if there is none or more than one."""
    name = name.strip().replace("\\", "/").strip("/")
    note = db.get_note_by_path(name) or db.get_note_by_path(f"{name}.md")
    if note is not None:
        return note["path"]
    paths = [r["path"] for r in db.execute(
        "SELECT path FROM notes WHERE title IN (?, ?) ORDER BY path LIMIT 5",
        (name, link_key(name))).fetchall()]
    if not paths:
        raise ValueError(f"no note '{name}'; use a path from brain_retrieve")
    if len(paths) > 1:
        raise ValueError(f"several notes are called '{name}', use a path: {', '.join(paths)}")
    return paths[0]


class Relations:
    """All relations between existing notes, by path."""

    def __init__(self, rows: list[tuple[str, str, str]]):
        """*rows* are ``(kind, source, target)``, the newest source last."""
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
    # Ordered by when the successor was written, not edited: a typo fixed in an
    # earlier successor must not make it the current one again.
    rows = db.execute(
        f"""SELECT r.kind, s.path AS source, t.path AS target
            FROM relations r
            JOIN notes s ON s.id = r.source_id
            JOIN notes t ON t.id = {_TARGET_ID.format("r.")}
            WHERE s.id != t.id
            ORDER BY s.created_at, s.id"""
    ).fetchall()
    return Relations([(r["kind"], r["source"], r["target"]) for r in rows])
