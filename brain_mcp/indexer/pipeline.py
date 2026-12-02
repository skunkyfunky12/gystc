# brain_mcp/indexer/pipeline.py
"""Shared indexing pipeline used by server startup and CLI."""
from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

from brain_mcp.indexer.chunker import split_into_chunks
from brain_mcp.indexer.embedder import EmbeddingBackend
from brain_mcp.indexer.scanner import scan_vault
from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB


def index_vault(
    db: BrainDB,
    vectors: VectorStore,
    embedder: EmbeddingBackend,
    vault_path: Path,
    folder_to_region: dict[str, int],
    force: bool = False,
    exclude_dirs: list[str] | None = None,
) -> int:
    """Scan vault, skip unchanged files, upsert notes, embed new/changed, build edges.

    Returns the number of newly embedded notes.
    """
    notes = scan_vault(vault_path, folder_to_region, exclude_dirs=exclude_dirs)
    # Notes are identified by path. A title is only a name: two notes in
    # different folders may share one, and keying by title made them overwrite
    # each other's chunks on every reconcile, leaking the vectors each time.
    path_to_id: dict[str, int] = {}
    to_embed: list[tuple[int, str]] = []

    # Prune notes that vanished from the scan (deleted on disk OR moved into a
    # now-excluded dir). Otherwise a rebuild leaves orphan rows whose stale
    # faiss_idx collide with freshly assigned ids -> corrupt search. Fail-safes:
    # - never prune on an empty scan, so a transient scan glitch can't wipe the
    #   whole brain;
    # - a note absent from the scan whose file still EXISTS on disk (and is not
    #   excluded) was dropped by a transient read error -> keep it and log,
    #   because deleting would CASCADE its version history away.
    scanned_paths = {note["path"] for note in notes}
    if scanned_paths:
        excluded = {d.casefold() for d in (exclude_dirs or [])}
        keep_paths = set(scanned_paths)
        for db_path in db.get_all_note_paths():
            if db_path in keep_paths:
                continue
            parts = Path(db_path).parts
            intentionally_excluded = ".obsidian" in parts or (
                excluded and not excluded.isdisjoint(p.casefold() for p in parts)
            )
            if intentionally_excluded:
                continue  # excluded on purpose -> prune (history is tombstoned)
            try:
                still_on_disk = (vault_path / db_path).exists()
            except OSError as exc:
                print(f"WARNING: reconcile: cannot stat {db_path} ({exc}); keeping note",
                      file=sys.stderr)
                keep_paths.add(db_path)
                continue
            if still_on_disk:
                print(
                    f"WARNING: reconcile: {db_path} missing from scan but still on disk "
                    "(transient read error?); keeping note + version history",
                    file=sys.stderr,
                )
                keep_paths.add(db_path)
        stale_faiss = db.delete_notes_not_in(keep_paths)
        if stale_faiss and not force:
            vectors.remove(stale_faiss)

    if force:
        vectors.reset()
        # The store is empty now: any surviving stamp is stale by definition,
        # and the moment fresh ids get assigned (e.g. the chunks batch succeeds
        # while the notes batch fails) stale stamps collide with them — chunk
        # hits then map to the WRONG note. Clear stamps with the store.
        db.clear_all_faiss_idx()

    for note in notes:
        if not force:
            existing_hash = db.get_content_hash(note["path"])
            if existing_hash == note["content_hash"]:
                row = db.get_note_by_path(note["path"])
                if row:
                    path_to_id[note["path"]] = row["id"]
                    if row["faiss_idx"] is None:
                        to_embed.append((row["id"], note["content"]))
                continue

        note_id = db.upsert_note(
            path=note["path"], title=note["title"], content=note["content"],
            content_hash=note["content_hash"], region_idx=note["region_idx"],
            tags=note["tags"], word_count=note["word_count"],
            created_at=note["created_at"], modified_at=note["modified_at"],
        )
        if not force:
            # Detach-then-embed (BrainDB.clear_faiss_idx): the surviving stamp
            # points at the OLD content's vector. Detach it NOW so a failed
            # embed batch leaves the row retryable (faiss_idx IS NULL) instead
            # of permanently mapped to stale content — the hash is already
            # updated, so later runs would skip it forever. On force the store
            # was reset and stamps bulk-cleared above.
            old = db.clear_faiss_idx(note_id)
            if old is not None:
                vectors.remove([old])
        path_to_id[note["path"]] = note_id
        to_embed.append((note_id, note["content"]))

    if to_embed:
        t0 = time.time()
        texts = [t for _, t in to_embed]
        try:
            vecs = embedder.embed(texts)
            faiss_ids = vectors.add(vecs)
            displaced = db.set_faiss_indices(
                [(note_id, fid) for (note_id, _), fid in zip(to_embed, faiss_ids)]
            )
            # Drop the vectors these stamps displaced (re-embedded notes kept
            # their old vector before -- an orphan leak on every edit). Never
            # on force: reset() already cleared the store and the stale ids
            # may now belong to freshly-added vectors (same guard as below).
            if displaced and not force:
                vectors.remove(displaced)
            elapsed = time.time() - t0
            print(f"Indexed {len(to_embed)} new/changed notes in {elapsed:.1f}s.", file=sys.stderr)
        except Exception as exc:
            print(f"Embedding error during indexing: {exc}", file=sys.stderr)

    # Build edges from backlinks (batched: one commit for the whole set -- the
    # per-edge commit was one WAL fsync PER BACKLINK on every writer startup).
    # A [[link]] names a title; if several notes share it, the last one scanned
    # is the target.
    title_to_id = {note["title"]: path_to_id[note["path"]]
                   for note in notes if note["path"] in path_to_id}
    edge_rows: list[tuple[int, int, str]] = []
    for note in notes:
        src_id = path_to_id.get(note["path"])
        if src_id is None:
            continue
        for bl_title in note.get("backlink_titles", []):
            tgt_id = title_to_id.get(bl_title)
            if tgt_id and src_id != tgt_id:
                edge_rows.append((src_id, tgt_id, bl_title))
    db.upsert_edges(edge_rows)

    # --- Chunking phase ---
    stale_vectors: list[int] = []
    for note in notes:
        note_id = path_to_id.get(note["path"])
        if note_id is None:
            continue
        chunks = split_into_chunks(note["content"], note["title"])
        if not chunks:
            stale_vectors += db.delete_chunks_for_note(note_id)
            continue
        # The hash covers the body only; a renamed section changes the heading.
        existing = [(c["heading"], c["content_hash"]) for c in db.get_chunks_for_note(note_id)]
        if existing != [(c["heading"], c["content_hash"]) for c in chunks]:
            stale_vectors += db.replace_chunks(note_id, chunks)
    # Safe on force too: the stamps were cleared together with the store, so
    # nothing stale can name an id that now belongs to a fresh vector.
    vectors.remove(stale_vectors)

    t0 = time.time()
    try:
        embedded = _embed_chunks(db, vectors, embedder, db.get_unembedded_chunks())
        if embedded:
            print(f"Embedded {embedded} chunks in {time.time() - t0:.1f}s.", file=sys.stderr)
    except Exception as exc:
        # The rows keep faiss_idx NULL, so the next run picks them up.
        print(f"Chunk embedding error: {exc}", file=sys.stderr)

    return len(to_embed)


def _embed_chunks(
    db: BrainDB,
    vectors: VectorStore,
    embedder: EmbeddingBackend,
    rows: list[sqlite3.Row],
) -> int:
    """Embed and stamp chunk rows; returns how many."""
    if not rows:
        return 0
    faiss_ids = vectors.add(embedder.embed([r["content"] for r in rows]))
    vectors.remove(db.stamp_chunks([(r["id"], fid) for r, fid in zip(rows, faiss_ids)]))
    return len(rows)


def reindex_note_chunks(
    db: BrainDB,
    vectors: VectorStore,
    embedder: EmbeddingBackend,
    note_id: int,
    title: str,
    content: str,
) -> None:
    """Refresh ONE note's chunk vectors after an interactive edit (store/rollback).

    Without this, editing a note through brain_store/rollback left its old chunk
    vectors in FAISS, so search kept returning stale snippets for that note.
    """
    chunks = split_into_chunks(content, title)
    if not chunks:
        vectors.remove(db.delete_chunks_for_note(note_id))
        return
    vectors.remove(db.replace_chunks(note_id, chunks))
    _embed_chunks(db, vectors, embedder, db.get_unembedded_chunks(note_id))
