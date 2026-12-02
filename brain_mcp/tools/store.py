# brain_mcp/tools/store.py
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, UTC
from pathlib import Path

from typing import TYPE_CHECKING

from brain_mcp.indexer.embedder import EmbeddingBackend
from brain_mcp.indexer.pipeline import reindex_note_chunks
from brain_mcp.indexer.scanner import REGION_TAG_TO_IDX, compute_content_hash
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB
from brain_mcp.storage.relations import (
    KINDS, MAX_RELATIONS, SUPERSEDES, Relations, format_relations, link_key, load_relations,
    parse_relations, resolve_note, resolve_target, take_relations,
)
from brain_mcp.tools.classifier import classify_region
from brain_mcp.tools.recent import REGION_NAMES, resolve_region_idx
from brain_mcp.tools.similar_titles import similar_titles

if TYPE_CHECKING:
    from brain_mcp.indexer.watcher import BrainWatcher

_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_TRAVERSAL = re.compile(r'\.\.[\\/]?')
_BRAIN_TAG_RE = re.compile(r'#brain/[\w-]+\n?')
MAX_CONTENT_SIZE = 1024 * 1024  # 1MB
MAX_TITLE_LEN = 200
MAX_TAGS = 20
MAX_TAG_LEN = 100

IDX_TO_SLUG = {idx: slug for slug, idx in REGION_TAG_TO_IDX.items()}
REGION_NAME_TO_SLUG = {REGION_NAMES[idx]: slug for idx, slug in IDX_TO_SLUG.items()}


# Windows resolves these names to devices no matter the extension or directory,
# so "CON" would ask the OS for the console instead of creating CON.md. Kept as a
# fixed set (Windows only defines these) rather than probing the platform: a
# vault written on macOS is often opened on Windows, so the file must be
# creatable everywhere, not just where it was stored.
_WINDOWS_DEVICE_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"COM{i}" for i in range(1, 10)]
    + [f"LPT{i}" for i in range(1, 10)]
)


def _strip_brain_tags(content: str) -> str:
    """Remove every ``#brain/<slug>`` tag, the blank lines leading up to it and
    one line break after it. Where a tag stood on a line of its own, one blank
    line keeps the text before and after it apart.

    A single pattern (``\\n*#brain/...``) would rescan each run of newlines from
    every position inside it: quadratic, and brain_store accepts 1 MB.
    """
    parts: list[str] = []
    pos = 0
    for match in _BRAIN_TAG_RE.finditer(content):
        before = content[pos:match.start()]
        kept = before.rstrip("\n")
        parts.append(kept)
        if kept and kept != before and match[0].endswith("\n") and match.end() < len(content):
            parts.append("\n\n")
        pos = match.end()
    parts.append(content[pos:])
    return "".join(parts)


def sanitize_title(title: str) -> str:
    title = _TRAVERSAL.sub("", title)
    title = _BAD_CHARS.sub("", title)
    title = title.strip()[:MAX_TITLE_LEN]
    # The device name is whatever precedes the first dot, so "CON.backup" is
    # reserved too. A trailing underscore is enough to make the name ordinary
    # and keeps the title readable.
    stem, dot, rest = title.partition(".")
    if stem.strip().upper() in _WINDOWS_DEVICE_NAMES:
        title = f"{stem}_{dot}{rest}"
    return title


def _relation_problem(known: Relations, kind: str, key: str, path: str | None,
                      rel_path: str) -> str | None:
    if path is None:
        return f"{kind}: no single note matches '{key}'"
    if path == rel_path:
        return f"{kind}: the note cannot name itself"
    if kind == SUPERSEDES and known.supersedes(path, rel_path):
        return (f"{kind}: '{path}' already supersedes '{rel_path}'; "
                "store it with supersedes=[] first")
    return None


def _merge_relations(
    db: BrainDB,
    rel_path: str,
    existing: dict[str, list[str]],
    requested: dict[str, list[str] | None],
) -> tuple[dict[str, list[str]], dict[str, list[str]], list[str]]:
    """``(lines to write, paths they mean, warnings)``.

    ``None`` keeps what the file says, a list replaces it. ``ValueError`` on an
    impossible request; what the file already said only warns, an old mistake
    must not block an edit."""
    known = load_relations(db)
    lines: dict[str, list[str]] = {}
    named: dict[str, list[str]] = {}
    warnings: list[str] = []
    for kind in KINDS:
        names = requested.get(kind)
        if names is None:
            lines[kind] = existing[kind]
        elif len(names) > MAX_RELATIONS:
            raise ValueError(f"{kind}: at most {MAX_RELATIONS} notes")
        else:
            lines[kind] = list(dict.fromkeys(link_key(resolve_note(db, name)) for name in names))

        targets = {key: resolve_target(db, key) for key in lines[kind][:MAX_RELATIONS]}
        problems = {key: problem for key, path in targets.items()
                    if (problem := _relation_problem(known, kind, key, path, rel_path))}
        if problems and names is not None:
            raise ValueError(next(iter(problems.values())))
        named[kind] = [path for key, path in targets.items() if path and key not in problems]
        warnings += problems.values()
        if len(lines[kind]) > MAX_RELATIONS:
            warnings.append(f"{kind}: at most {MAX_RELATIONS} notes, the rest is ignored")
    return lines, named, warnings


def handle_brain_store(
    db: BrainDB,
    vectors: VectorStore,
    embedder: EmbeddingBackend,
    vault_root: Path,
    title: str,
    content: str,
    region: str | None = None,
    region_idx: int | None = None,
    tags: list[str] | None = None,
    folder: str = "",
    watcher: BrainWatcher | None = None,
    persist: bool = True,
    relations: dict[str, list[str] | None] | None = None,
) -> dict:
    """*relations* maps ``supersedes``/``contradicts`` to notes (path or title)."""
    if len(content) > MAX_CONTENT_SIZE:
        return {"error": f"Content exceeds {MAX_CONTENT_SIZE} byte limit"}

    if region_idx is not None and not (0 <= region_idx < 12):
        return {"error": f"region_idx must be 0-11, got {region_idx}"}

    safe_title = sanitize_title(title)
    if not safe_title:
        return {"error": "Title is empty after sanitization"}

    title_was_sanitized = safe_title != title

    tags = (tags or [])[:MAX_TAGS]
    tags = [t[:MAX_TAG_LEN] for t in tags]

    # SECURITY: Reject folder if it contains path traversal attempts
    if _TRAVERSAL.search(folder):
        return {"error": "Path traversal in folder not allowed"}

    folder_clean = folder.strip("/\\")
    target_dir = (vault_root / folder_clean) if folder_clean else vault_root
    target = target_dir / f"{safe_title}.md"

    try:
        resolved = target.resolve()
        if not resolved.is_relative_to(vault_root.resolve()):
            return {"error": "Path escapes vault directory"}
    except (ValueError, OSError):
        return {"error": "Invalid path"}

    # Return error for invalid region instead of silently defaulting
    if region and resolve_region_idx(region) is None:
        return {"error": f"Unknown region: {region}. Use brain_regions(action='list')."}

    if region_idx is not None and 0 <= region_idx < 12:
        r_idx = region_idx
    elif region:
        r_idx = resolve_region_idx(region)  # type: ignore[assignment]
    else:
        rel_path = f"{folder_clean}/{safe_title}.md" if folder_clean else f"{safe_title}.md"
        r_idx = classify_region(safe_title, content, path=rel_path)

    rel_path = target.relative_to(vault_root).as_posix()
    is_new = not target.exists()
    try:
        existing = parse_relations(
            "" if is_new else target.read_text(encoding="utf-8", errors="replace"))
        declared, named, warnings = _merge_relations(db, rel_path, existing, relations or {})
    except (ValueError, OSError) as exc:
        return {"error": f"Nothing written. {exc}"}

    # Tags first: removing one can join two halves into a relation line.
    content, quoted = take_relations(
        _strip_brain_tags(content), {kind: existing[kind] + declared[kind] for kind in KINDS})
    content = content.rstrip()
    if quoted:
        warnings.append(f"{len(quoted)} line(s) in the content were stored as quotes, e.g. "
                        f"'{quoted[0][:200]}'. Only supersedes=[...] and contradicts=[...] count.")
    if any(declared.values()):
        content += f"\n\n{format_relations(declared)}"
    region_slug = REGION_NAME_TO_SLUG.get(REGION_NAMES[r_idx])
    if region_slug:
        content += f"\n\n#brain/{region_slug}\n"

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = target.with_suffix(".md.tmp")

    # Register pending write BEFORE os.replace to prevent watcher race
    if watcher is not None:
        watcher.add_pending_write(str(resolved))

    try:
        tmp_file.write_text(content, encoding="utf-8")
        os.replace(str(tmp_file), str(target))
    except OSError as e:
        return {"error": f"Write failed: {e}"}

    now = datetime.now(UTC)
    content_hash = compute_content_hash(content)
    word_count = len(content.split())

    # Read-only (non-writer) instances write the .md file but never touch
    # brain.db / index.faiss — the single writer instance owns indexing and will
    # pick this file up via its watcher. This prevents coexisting servers from
    # clobbering the shared FAISS index and faiss_idx column.
    indexed = False
    if persist:
        note_id = db.upsert_note(
            path=rel_path, title=safe_title, content=content, content_hash=content_hash,
            region_idx=r_idx, tags=tags, word_count=word_count,
            created_at=now.strftime("%Y-%m-%d"),
            modified_at=now.isoformat(),
        )
        # Detach-then-embed: the surviving stamp (upsert keeps it via COALESCE)
        # points at the OLD content's vector. Detach before embedding so a
        # failed embed leaves the row retryable (faiss_idx IS NULL, picked up
        # by the reconcile) instead of permanently mapped to stale content.
        old = db.clear_faiss_idx(note_id)
        if old is not None:
            vectors.remove([old])

        if embedder.is_ready:
            try:
                vec = embedder.embed([content])
                faiss_ids = vectors.add(vec)
                displaced = db.set_faiss_idx(note_id, faiss_ids[0])
                if displaced is not None:
                    # A racing reconcile pass stamped this note between our
                    # detach and our stamp -- drop the loser, never leak it.
                    vectors.remove([displaced])
                # Refresh chunk vectors too — otherwise search returns stale snippets
                # for this note after every edit.
                reindex_note_chunks(db, vectors, embedder, note_id, safe_title, content)
                indexed = True
            except Exception as exc:
                print(f"Embedding failed for '{title}': {exc}", file=sys.stderr)

    result = {
        "path": rel_path,
        "region": REGION_NAMES[r_idx],
        "region_idx": r_idx,
        "indexed": indexed,
        "word_count": word_count,
    }
    if not persist:
        result["persisted_by"] = "primary"

    result.update({kind: paths for kind, paths in named.items() if paths})
    if warnings:
        result["relation_warnings"] = warnings
    # Only for a new note: one stored again may itself be the older of the two.
    similar = similar_titles(db, rel_path, safe_title, content_hash,
                             skip={path for paths in named.values() for path in paths}) if is_new else []
    if similar:
        result["similar_notes"] = similar
        result["hint"] = ("If this note makes one of similar_notes outdated, store it again with "
                          "supersedes=[path]. Otherwise ignore this.")

    if title_was_sanitized:
        result["title_sanitized"] = True
        result["original_title"] = title
        result["safe_title"] = safe_title

    return result
