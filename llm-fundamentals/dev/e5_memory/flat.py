"""A causal plugin for ./memory-eval. Only exact input strings can retrieve vectors."""
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
from e5_memory.model import digest, REV


def key(text):
    return sha256(text.encode("utf8")).hexdigest()


class Vectors:
    """Read-only memoization of a frozen, input-only encoder."""
    def __init__(self, path):
        meta = json.loads((path / "meta.json").read_text())
        if meta["revision"] != REV or any(digest(path/f) != h for f,h in meta["files"].items()):
            raise ValueError("unverified embedding cache")
        self.index = json.loads((path/"index.json").read_text())
        self.vectors = np.load(path/"vectors.npy", mmap_mode="r")

    def get(self, text, query=False):
        start, stop = self.index[key(("query: " if query else "passage: ") + text)]
        return self.vectors[start:stop]


@lru_cache(maxsize=1)
def cache(path):
    return Vectors(Path(path))


def rank(ids, scores, owners, k):
    ordered = ids[np.lexsort((ids, -scores))]
    hits = []
    for i in ordered:
        owner = int(owners[i])
        if owner not in hits:
            hits.append(owner)
            if len(hits) == k:
                break
    return hits


def dot(keys, q):
    return np.einsum("ij,j->i", keys, q, dtype=np.float64, optimize=False)


class Flat:
    def __init__(self, bank):
        self.bank = bank
        self.records = []
        self.keys = np.empty((0, 768), dtype=np.float32)
        self.owners = np.empty(0, dtype=np.int64)

    def observe(self, record):
        self.records.append(self.bank.get(record))

    def flush(self):
        # Only visible observations are materialized in this snapshot.
        self.keys = np.concatenate(self.records)
        self.owners = np.repeat(np.arange(1, len(self.records)+1), list(map(len, self.records)))

    def ask(self, question, k):
        q, = self.bank.get(question, True)
        n = len(self.keys)
        hits = rank(np.arange(n), dot(self.keys, q), self.owners, k)
        return dict(ranking=hits, reads=n, candidates=n)


def create(work):
    return Flat(cache(os.environ["E5_CACHE"]))
