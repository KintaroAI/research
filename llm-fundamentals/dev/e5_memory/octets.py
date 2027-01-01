"""F618. A fourth level of normalized means over the exact F617 similarity tree."""
import os
import numpy as np

from e5_memory.flat import cache, dot, rank
from e5_memory.pairs import select
from e5_memory.parents import Recursive, combine


def children(selected, size):
    ids = (2*selected[:,None]+np.arange(2)).ravel()
    return ids[ids < size]


class Octets(Recursive):
    def __init__(self, bank, width8=32):
        super().__init__(bank, "Group")
        if width8 < 1:
            raise ValueError("need a positive octet width")
        self.width8 = width8
        self.octets = np.empty((0,768),dtype=np.float32)
        self.earliest = np.empty(0,dtype=np.int64)

    def flush(self):
        super().flush()
        if self.records:
            self.octets = combine(self.messages)
            self.earliest = np.minimum.reduceat(self.minimum,np.arange(0,len(self.minimum),2))

    def ask(self, question, k):
        q, = self.bank.get(question, True)
        octet_scores = dot(self.octets, q)
        keep8 = select(octet_scores, self.earliest, self.width8)
        quads = children(keep8, len(self.messages))
        keep4 = quads[select(dot(self.messages[quads],q), self.minimum[quads], self.limit)]
        pairs = children(keep4, len(self.summaries))
        keep2 = pairs[select(dot(self.summaries[pairs],q), self.first[pairs], self.width)]
        ids = self.leaves(keep2)
        hits = rank(ids, dot(self.keys[ids],q), self.owners,k)
        return dict(ranking=hits, candidates=len(ids),
                    reads=len(octet_scores)+len(quads)+len(pairs)+len(ids))


def create(work):
    return Octets(cache(os.environ["E5_CACHE"]))
