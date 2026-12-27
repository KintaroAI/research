"""A shared patch dictionary, a local transition table and exact messages on a chain."""

from math import dist


class LocalRule:
    """Use normalized patches. Texture identities follow the order of discovery."""

    def __init__(self, radius=0.5):
        self.radius = radius
        self.centers = []
        self.visits = []
        self.edges = {}

    def encode(self, patch):
        return min(range(len(self.centers)), key=lambda i: dist(patch, self.centers[i]))

    def decode(self, i):
        return self.centers[i]

    def _observe_patch(self, patch):
        # Only the closest prototype adapts. A poor match recruits a new one.
        if self.centers:
            i = self.encode(patch)
            old = self.centers[i]
            if dist(patch, old) <= self.radius:
                self.visits[i] += 1
                rate = 1 / self.visits[i]
                self.centers[i] = tuple(a + rate * (b - a) for a, b in zip(old, patch))
                return i
        self.centers.append(tuple(patch))
        self.visits.append(1)
        return len(self.centers) - 1

    def observe(self, top, bottom):
        """Associate neighboring patches with the observed result under their gap."""
        if len(top) < 2 or len(bottom) != len(top) - 1:
            raise ValueError("Expected two adjacent rows of lengths n and n − 1")
        ids = [self._observe_patch(patch) for patch in top]
        for a, b, patch in zip(ids, ids[1:], bottom):
            result = self._observe_patch(patch)
            if self.edges.setdefault((a, b), result) != result:
                raise ValueError("This example assumes a deterministic local rule")

    def predict(self, ids):
        return [self.edges[a, b] for a, b in zip(ids, ids[1:])]

    def complete(self, known, below):
        """Return row count and per-site counts under a uniform prior. None means hidden."""
        if not known or len(below) != len(known) - 1:
            raise ValueError("Expected rows of lengths n and n − 1")
        codes = range(len(self.centers))
        if len(self.edges) != len(codes) ** 2 or not codes:
            raise ValueError("Observe all adjacent pairs before inverting the rule")

        def sweep(indices, reverse):
            # A message holds counts by the last code of the partial row.
            messages = []
            for i in indices:
                row = [0] * len(codes)
                for here in codes:
                    if known[i] is not None and known[i] != here:
                        continue
                    if not messages:
                        row[here] = 1
                        continue
                    target = below[i if reverse else i - 1]
                    for there, count in enumerate(messages[-1]):
                        pair = (here, there) if reverse else (there, here)
                        if target is None or self.edges[pair] == target:
                            row[here] += count
                messages.append(row)
            return messages

        sites = range(len(known))
        left = sweep(sites, False)
        right = sweep(reversed(sites), True)
        # With the center code fixed, each left prefix can join each right suffix.
        counts = [[a * b for a, b in zip(l, r)] for l, r in zip(left, reversed(right))]
        return sum(left[-1]), counts
