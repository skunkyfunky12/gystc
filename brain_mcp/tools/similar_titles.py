# brain_mcp/tools/similar_titles.py
"""Older notes a new note may have made outdated, judged by title.

Titles and not vectors: on a vault of 6,259 notes the replaced note was often
nowhere near its successor in the vector space ("Fassung 2, Stand ..." and
"Fassung 2, LIVE ..." ranked 1,523rd), while both titles share their rare words.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

from brain_mcp.storage.database import BrainDB
from brain_mcp.storage.relations import load_relations

# Share of the new title's word weight the older title must contain.
MIN_SHARE = 0.7
# One shared word is a category ("Session ..."), not the same subject.
MIN_SHARED_WORDS = 2
MAX_SIMILAR = 3


def _title_words(title: str) -> set[str]:
    """Words without numbers: dates and times are what differs between versions."""
    words = re.findall(r"\w+", unicodedata.normalize("NFC", title).casefold())
    return {w for w in words if len(w) > 1 and not re.fullmatch(r"[\d_]+", w)}


def similar_titles(db: BrainDB, path: str, title: str, content_hash: str,
                   skip: set[str]) -> list[dict]:
    """Best match first. Leaves out *skip*, superseded notes and exact copies."""
    words = _title_words(title)
    if len(words) < MIN_SHARED_WORDS:
        return []
    others = [(row, _title_words(row["title"])) for row in db.execute(
        "SELECT path, title, content_hash, modified_at FROM notes WHERE path != ?", (path,)).fetchall()]
    used = Counter(w for _, other in others for w in other)
    weight = {w: math.log(1 + (len(others) + 1) / (used[w] + 1)) for w in words}
    total = sum(weight.values())

    relations = load_relations(db)
    found = []
    for row, other in others:
        shared = words & other
        share = sum(weight[w] for w in shared) / total
        if (len(shared) >= MIN_SHARED_WORDS and share >= MIN_SHARE
                and row["path"] not in skip and row["content_hash"] != content_hash
                and relations.current(row["path"]) is None):
            found.append((share, row["modified_at"] or "", row["path"]))
    found.sort(reverse=True)
    return [{"path": p, "modified": modified} for _, modified, p in found[:MAX_SIMILAR]]
