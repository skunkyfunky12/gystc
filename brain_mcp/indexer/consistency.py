"""Bring index.faiss and the faiss_idx stamps in brain.db back into agreement.

The two are written at different times: brain.db commits immediately, the index
is saved about once a minute. A writer killed in between leaves either side
ahead of the other, and nothing in normal operation ever notices.
"""
from __future__ import annotations

import sys
from collections import Counter

from brain_mcp.indexer.vector_store import VectorStore
from brain_mcp.storage.database import BrainDB


def heal_index(db: BrainDB, vectors: VectorStore) -> tuple[int, int]:
    """Writer-only, before any indexing. Returns ``(vectors dropped, rows cleared)``.

    - A vector no row points to is dropped: it can only take a search slot from
      a live one.
    - A stamp without a vector is cleared, so the reconcile embeds the row again.
      Left alone, the next new vector would get that id and search would show the
      wrong note. A lost or corrupt index file is the extreme case: every stamp.
    - A vector claimed by two rows is dropped and both rows are cleared; nobody
      can tell which of them it was made from.
    """
    # Stamps first, vectors second: a vector is always added before its row is
    # stamped, so every stamp read here has its vector in the later snapshot.
    stamps = Counter(db.get_faiss_stamps())
    ambiguous = {fid for fid, rows in stamps.items() if rows > 1}
    bad_stamps = (stamps.keys() - vectors.ids()) | ambiguous
    # Only vectors that came from the file can be dead. One added since may
    # belong to a brain_store call that has not stamped its row yet.
    dead = (vectors.loaded_ids() - stamps.keys()) | ambiguous

    cleared = db.clear_faiss_stamps(bad_stamps)
    vectors.remove(sorted(dead))
    if dead or cleared:
        print(f"index check: dropped {len(dead)} vectors without a note, "
              f"{cleared} notes/chunks will be embedded again", file=sys.stderr)
    return len(dead), cleared
