"""Thread-safe FAISS vector store for semantic search.

Uses IndexIDMap2(IndexFlatIP) for stable ID-based addition and removal,
preventing ghost vectors from deleted/edited notes.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    """Thread-safe FAISS vector store with inner-product similarity.

    Uses IndexIDMap2 wrapping IndexFlatIP so vectors can be added with
    explicit IDs and removed individually -- critical for keeping the
    index consistent when notes are edited or deleted.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dimension = dimension
        base = faiss.IndexFlatIP(dimension)
        self._index: faiss.Index = faiss.IndexIDMap2(base)
        self._lock = threading.RLock()
        self._next_id: int = 0
        # Ids below this came from the index file (see loaded_ids()).
        self._loaded_below: int = 0
        self._dirty = False
        # Set by load() when an existing index file could not be read (it is
        # deleted). Writers run consistency.heal_index() after loading, which
        # clears the stamps that now point nowhere.
        self.corrupted_on_load: bool = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all vectors and reset IDs. Used by force-reindex."""
        with self._lock:
            base = faiss.IndexFlatIP(self._dimension)
            self._index = faiss.IndexIDMap2(base)
            self._next_id = 0
            self._loaded_below = 0
            self._dirty = True

    @property
    def dirty(self) -> bool:
        """True if something changed since the last :meth:`save` / :meth:`load`."""
        with self._lock:
            return self._dirty

    @property
    def size(self) -> int:
        """Number of vectors currently in the index."""
        with self._lock:
            return self._index.ntotal

    @property
    def dimension(self) -> int:
        return self._dimension

    def ids(self) -> set[int]:
        """Ids of all vectors currently in the index."""
        with self._lock:
            return set(faiss.vector_to_array(self._index.id_map).tolist())

    def loaded_ids(self) -> set[int]:
        """Like :meth:`ids`, without the vectors added since :meth:`load`."""
        with self._lock:
            return {i for i in self.ids() if i < self._loaded_below}

    # ------------------------------------------------------------------
    # Core operations
    # ------------------------------------------------------------------

    def add(self, vectors: np.ndarray) -> list[int]:
        """Add vectors and return their assigned IDs.

        Vectors are L2-normalised before insertion so that inner-product
        similarity equals cosine similarity.
        """
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)
        with self._lock:
            ids = list(range(self._next_id, self._next_id + len(vectors)))
            id_array = np.array(ids, dtype=np.int64)
            self._index.add_with_ids(vectors, id_array)
            self._next_id += len(vectors)
            self._dirty = True
            return ids

    def remove(self, ids: list[int]) -> None:
        """Remove vectors by their IDs.

        Safe to call with IDs that are not in the index (FAISS ignores them).
        """
        if not ids:
            return
        with self._lock:
            id_array = np.array(ids, dtype=np.int64)
            self._index.remove_ids(id_array)
            self._dirty = True

    def reconstruct(self, faiss_idx: int) -> np.ndarray | None:
        """Return the stored (normalised) vector for a faiss id, or None if absent.

        Read-only; used by curation to find near-duplicate notes without re-embedding."""
        with self._lock:
            try:
                return np.asarray(self._index.reconstruct(int(faiss_idx)), dtype=np.float32)
            except Exception:
                return None

    def search(
        self, query: np.ndarray, k: int = 10
    ) -> tuple[list[list[float]], list[list[int]]]:
        """Search for the *k* nearest neighbours of each query vector.

        Returns ``(scores, ids)`` where each is a list-of-lists (one
        inner list per query vector).  Empty index returns empty lists.
        """
        query = np.ascontiguousarray(query, dtype=np.float32)
        faiss.normalize_L2(query)

        with self._lock:
            if self._index.ntotal == 0:
                n_queries = query.shape[0]
                return [[] for _ in range(n_queries)], [[] for _ in range(n_queries)]

            # Clamp k to available vectors
            effective_k = min(k, self._index.ntotal)
            scores_raw, ids_raw = self._index.search(query, effective_k)

        # Convert to Python lists, filtering out sentinel -1 entries
        all_scores: list[list[float]] = []
        all_ids: list[list[int]] = []
        for i in range(len(scores_raw)):
            row_scores = []
            row_ids = []
            for j in range(len(ids_raw[i])):
                if ids_raw[i][j] != -1:
                    row_scores.append(float(scores_raw[i][j]))
                    row_ids.append(int(ids_raw[i][j]))
            all_scores.append(row_scores)
            all_ids.append(row_ids)

        return all_scores, all_ids

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> None:
        """Atomically save the index to *path*.

        Writes to a temporary file first, then renames -- so a crash
        mid-write cannot corrupt an existing index file.
        """
        path = Path(path)
        tmp = path.with_suffix(".faiss.tmp")
        with self._lock:
            faiss.write_index(self._index, str(tmp))
            # Cleared under the lock: a change that lands after the snapshot
            # sets it again and is picked up by the next save.
            self._dirty = False
        try:
            os.replace(str(tmp), str(path))
        except OSError:
            with self._lock:
                self._dirty = True
            raise

    @classmethod
    def load(cls, path: Path | str, dimension: int = 384,
             delete_corrupt: bool = True) -> VectorStore:
        """Load an index from *path*, or return an empty store if the file
        does not exist or is corrupted.

        A corrupted file is deleted and flagged via ``corrupted_on_load`` --
        a writer must run ``consistency.heal_index`` before indexing, otherwise
        nothing re-embeds and ids collide. Callers that only read pass
        ``delete_corrupt=False`` and get the error instead."""
        store = cls(dimension=dimension)
        path = Path(path)
        if path.exists():
            try:
                loaded = faiss.read_index(str(path))
                if loaded.d != dimension:
                    raise ValueError(f"Dimension mismatch: file has {loaded.d}, expected {dimension}")
                store._index = loaded
                if store._index.ntotal > 0:
                    stored_ids = faiss.vector_to_array(store._index.id_map)
                    store._next_id = int(stored_ids.max()) + 1
                    store._loaded_below = store._next_id
            except Exception as e:
                if not delete_corrupt:
                    raise
                store.corrupted_on_load = True
                print(
                    f"WARNING: FAISS index corrupted, deleting it: {e}. "
                    "Run `python -m brain_mcp index` to clear stale faiss_idx "
                    "and re-embed, or existing notes stay unsearchable.",
                    file=sys.stderr,
                )
                path.unlink(missing_ok=True)
        return store


def read_index_stats(path: Path | str) -> tuple[int, int] | None:
    """Return ``(ntotal, dimension)`` of the index file at *path*, or ``None``
    if it is missing or unreadable.

    Read-only counterpart to :meth:`VectorStore.load`. ``load()`` DELETES a file
    it cannot read -- and a dimension it did not expect counts as unreadable.
    That is right for the writer paths, which rebuild afterwards, but fatal for
    a caller that only wants a number: the dashboard's /api/stats passed a
    hardcoded 384 and so destroyed the index of every non-384 embedding model
    just by being opened. Display-only callers must use this instead; it never
    writes and never guesses a dimension.
    """
    path = Path(path)
    if not path.exists():
        return None
    try:
        index = faiss.read_index(str(path))
    except Exception as exc:  # faiss raises bare RuntimeError on damaged files
        print(f"read_index_stats: cannot read {path}: {exc}", file=sys.stderr)
        return None
    return int(index.ntotal), int(index.d)
