"""F616. A single E5 passage above each two existing pairs."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import os

import numpy as np

from .audit import load, require
from .flat import cache, dot, key, rank
from .model import REV, digest
from .pairs import Pairs, select

SEP = 102
OVERLAP = 8


def pack(tokens, row_ids, owners, group):
    """Join only the selected source spans, in their original chronology."""
    pieces = []
    prev = None
    for leaf in sorted(map(int, group)):
        row = tokens[row_ids[leaf]]
        length = int(row[0])
        if not 0 < length <= 120:
            raise ValueError("invalid passage row")
        ids = row[1:length+1]
        if prev is not None:
            if leaf == prev+1 and owners[leaf] == owners[prev]:
                if length <= OVERLAP or not np.array_equal(ids[:OVERLAP], pieces[-1][-OVERLAP:]):
                    raise ValueError("broken overlap")
                ids = ids[OVERLAP:]
            else:
                pieces.append(np.array([SEP], dtype="<u2"))
        pieces.append(ids)
        prev = leaf
    return np.concatenate(pieces, dtype="<u2")


def identifier(ids):
    return sha256(ids.tobytes()).hexdigest()


class Windows(Pairs):
    """Use the F614 order and messages unmodified. Track raw offsets separately."""
    def __init__(self, bank, tokens, arm):
        super().__init__(bank, arm)
        self.tokens = tokens
        self.spans = []

    def observe(self, record):
        super().observe(record)
        self.spans.append(self.bank.index[key("passage: "+record)])

    def passages(self):
        rows = [r for a,b in self.spans for r in range(a,b)]
        require(len(rows) == len(self.keys), "source span count")
        for start in range(0, len(self.order), 4):
            group = self.order[start:start+4]
            yield pack(self.tokens, rows, self.owners, group), group


class Top:
    def __init__(self, short, folder):
        meta = load(folder/"meta.json")
        require(meta["revision"] == REV and meta["short"] == load(short/"meta.json")["files"],
                "wrong source vectors")
        for name, value in meta["files"].items():
            require(digest(folder/name) == value, ("corrupt top cache", name))
        self.tokens = np.load(short/"tokens.npy", mmap_mode="r")
        self.vectors = np.load(folder/"vectors.npy", mmap_mode="r")
        self.index = load(folder/"index.json")

    def lookup(self, ids):
        return self.index[identifier(ids)]


class Quads(Windows):
    def __init__(self, bank, top, arm, width=16):
        super().__init__(bank, top.tokens, arm)
        self.top = top
        self.limit = width
        self.messages = np.empty((0, 768), dtype=np.float32)
        self.minimum = np.empty(0, dtype=np.int64)

    def flush(self):
        super().flush()
        if not self.records:
            return
        indices = [self.top.lookup(ids) for ids, _ in self.passages()]
        self.messages = self.top.vectors[indices]
        self.minimum = np.minimum.reduceat(self.order, np.arange(0, len(self.order), 4))

    def ask(self, question, k):
        q, = self.bank.get(question, True)
        scores = dot(self.messages, q)
        upper = select(scores, self.minimum, self.limit)
        children = (2*upper[:, None]+np.arange(2)).ravel()
        children = children[children < len(self.summaries)]
        pair_scores = dot(self.summaries[children], q)
        active = children[select(pair_scores, self.first[children], self.width)]
        ids = self.leaves(active)
        hits = rank(ids, dot(self.keys[ids], q), self.owners, k)
        return dict(ranking=hits, reads=len(scores)+len(children)+len(ids), candidates=len(ids))


@lru_cache(maxsize=1)
def top_cache(short, folder):
    return Top(Path(short), Path(folder))


def system(arm):
    short = os.environ["E5_CACHE"]
    return Quads(cache(short), top_cache(short, os.environ["ABCD_CACHE"]), arm)
