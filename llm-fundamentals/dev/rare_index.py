"""F360. A capped inverted index over observed IDs and adjacent pairs."""
from collections import Counter, defaultdict
import math
import re

import numpy as np


def alphabet(pieces):
    return tuple(re.search(rb'[a-zA-Z]',v) is not None for v in pieces)


def events(tokens, letters):
    ids = list(map(int,tokens))
    clues = {v for v in ids if letters[v]}
    clues.update(10000+a*10000+b for a,b in zip(ids,ids[1:]) if letters[a] or letters[b])
    return clues


class Rare:
    """Keep frequency and a bounded prefix of each posting list.

    The per-row sets cache deterministic functions of original records.
    Scoring never examines a record until it enters the candidate set.
    """
    def __init__(self, records, letters):
        assert records.ndim == 2 and records.shape[1] == 64 and len(records) >= 4
        self.n = len(records)
        self.cap = (self.n-1).bit_length()
        self.letters = letters
        self.clues = []
        counts = Counter()
        posting = defaultdict(list)
        for i,row in enumerate(records):
            keys = events(row,letters)
            self.clues.append(keys)
            counts.update(keys)
            for t in keys:
                if len(posting[t]) < self.cap:
                    posting[t].append(i)
        self.df = counts
        self.posting = dict(posting)
        self.idf = {t:math.log2((self.n+1)/(v+1)) for t,v in counts.items()}
        self.info = np.array([len(counts),sum(map(len,self.posting.values())),
                              sum(map(len,self.clues))],dtype='i8')

    def lookup(self, query):
        keys = events(query,self.letters)
        terms = sorted((t for t in keys if t in self.posting),key=lambda t:(self.df[t],t))[:16]
        subset = set()
        visits = 0
        for t in terms:
            subset.update(self.posting[t])
            visits += len(self.posting[t])
        found = len(subset)
        if found < 4:
            for address in range(4):
                subset.add(address)
                if len(subset) == 4:
                    break

        def score(j):
            return math.fsum(self.idf[t] for t in keys.intersection(self.clues[j]))

        order = sorted(subset,key=lambda j:(-score(j),j))[:4]
        assert len(order) == 4 and visits <= 16*self.cap
        return order, (len(keys),len(terms),visits,found,len(subset)-found)

    def batch(self, queries):
        pairs = [self.lookup(query) for query in queries]
        return tuple(np.asarray(v,dtype='i4') for v in zip(*pairs))


def mixed(grouped, rare):
    """Alternate ranks, dropping repeated addresses before the four-place cutoff."""
    assert grouped.shape == rare.shape == (len(grouped),4)
    result = []
    for a,b in zip(grouped,rare,strict=True):
        order = dict.fromkeys(t for pair in zip(a,b,strict=True) for t in pair)
        assert len(order) >= 4
        result.append(list(order)[:4])
    return np.asarray(result,dtype='i4')
