"""F614: original visible E5 windows, plus one layer of disjoint pair summaries."""
import numpy as np

from recsa_partition import levels
from .flat import Flat, dot, rank


def select(scores, earliest, width):
    """Select an unordered top set in linear work, including exact ties."""
    if len(scores) <= width:
        return np.arange(len(scores))
    threshold = np.partition(scores, -width)[-width]
    higher = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)
    remaining = width - len(higher)
    if len(tied) > remaining:
        tied = tied[np.argpartition(earliest[tied], remaining - 1)[:remaining]]
    return np.concatenate((higher, tied))


class Pairs(Flat):
    def __init__(self, bank, arm, width=8):
        super().__init__(bank)
        if arm not in ("Time", "Group") or width < 1:
            raise ValueError("invalid pair configuration")
        self.arm, self.width = arm, width
        self.order = self.first = np.empty(0, dtype=np.int64)
        self.summaries = np.empty((0, 768), dtype=np.float64)

    def flush(self):
        if not self.records:
            return
        super().flush()
        n = len(self.keys)
        if self.arm == "Group" and n > 1:
            _, self.order = levels(self.keys, "Group", 610, order_only=True)
        else:
            self.order = np.arange(n)
        self.first = self.order[::2].copy()
        self.summaries = self.keys[self.first].astype(np.float64)
        second = self.order[1::2]
        self.first[:len(second)] = np.minimum(self.first[:len(second)], second)
        # An odd last window is already a unit vector, not a padded pair.
        pairs = self.summaries[:len(second)]
        pairs += self.keys[second]
        pairs /= np.maximum(1.e-12, np.linalg.norm(pairs, axis=1, keepdims=True))

    def leaves(self, pairs):
        positions = (2 * pairs[:, None] + np.arange(2)).ravel()
        return self.order[positions[positions < len(self.order)]]

    def ask(self, question, k):
        q, = self.bank.get(question, True)
        scores = dot(self.summaries, q)
        chosen = select(scores, self.first, self.width)
        ids = self.leaves(chosen)
        hits = rank(ids, dot(self.keys[ids], q), self.owners, k)
        return dict(ranking=hits, reads=len(scores) + len(ids), candidates=len(ids))
