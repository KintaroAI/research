"""F613. Fixed-width retrieval over summaries of visible E5 windows."""
import numpy as np

from recsa_partition import WIDTH, levels
from .flat import Flat, dot, rank


class Tree(Flat):
    def __init__(self, bank, arm, width=WIDTH):
        super().__init__(bank)
        if arm not in ("Group", "Time") or width < 1:
            raise ValueError("expected a valid partition and a positive beam width")
        self.arm, self.width = arm, width
        self.path = []
        self.order = np.empty(0, dtype=np.int64)
        self.first = []

    def flush(self):
        super().flush()
        n = len(self.keys)
        if n < 2:
            return
        self.path, self.order = levels(self.keys, self.arm, 610)
        # Break ties using the earliest original window in a subtree. Compute
        # these at build time, so a query never scans inactive descendants.
        self.first = []
        ids = self.order
        for children, _ in reversed(self.path):
            self.first.append(ids)
            ids = np.where(children >= 0, ids[np.maximum(children, 0)], n).min(axis=1)
        self.first.reverse()

    def retrieve(self, q, k, trace=None):
        if len(self.keys) < 2:
            n = len(self.keys)
            return dict(ranking=[1] if n else [], reads=n, candidates=n)
        keep = np.array([0])
        cost = 0
        for level, (children, reps) in enumerate(self.path):
            active = children[keep].ravel()
            active = active[active >= 0]
            scores = dot(reps[active], q)
            cost += len(active)
            if trace is not None:
                trace.append((active, scores))
            if level + 1 == len(self.path):
                # Keep every scored leaf for collapsing windows to distinct
                # source records. Never scan for backfill if the beam fell short.
                hits = rank(self.order[active], scores, self.owners, k)
                return dict(ranking=hits, reads=cost, candidates=len(active))
            top = np.lexsort((self.first[level][active], -scores))[:self.width]
            keep = active[top]
        raise RuntimeError("missing snapshot")

    def ask(self, question, k):
        q, = self.bank.get(question, True)
        return self.retrieve(q, k)
