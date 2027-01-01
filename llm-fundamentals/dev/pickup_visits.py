"""F610. Versioned visit records and the common timeline for the two record types."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import random

from handover_cases import CITIES
from reading_panel import NAMES


def visits(questions, total, pilot):
    pairs = sorted({tuple(q["pair"]) for q in questions})
    assert sorted(w for pair in pairs for w in pair) == list(NAMES)
    rng = random.Random(6103 if pilot else 6104)
    states = [{}, {}]
    for pair in pairs:
        cities = rng.sample(CITIES, 4)
        for j, name in enumerate(pair):
            states[0][name] = cities[j]
            states[1][name] = cities[j + 2]
    rows = []
    for start, state in zip((0, total // 4 + 16), states, strict=True):
        for offset, name in enumerate(rng.sample(NAMES, 16), 1):
            rows.append(dict(time=start + offset, name=name, city=state[name]))
    return rows


class Timeline:
    """Passage IDs index stories only. Absolute times count every event."""
    def __init__(self, records, total):
        self.total = total
        self.by_name = defaultdict(list)
        self.times = defaultdict(list)
        for r in records:
            self.by_name[r["name"]].append(r)
            self.times[r["name"]].append(r["time"])
        assert sorted(self.times) == list(NAMES)
        assert all(len(v) == 2 and v[0] < v[1] for v in self.times.values())
        assert {r["time"] for r in records} == set(range(1, 17)) | set(range(total//4 + 17, total//4 + 33))

    def time(self, passage):
        if not 1 <= passage <= self.total:
            raise ValueError("passage outside timeline")
        return passage + (16 if passage <= self.total // 4 else 32)

    def latest(self, name, through):
        if name not in self.times or not 1 <= through <= self.total + 32:
            raise ValueError("unknown person or invalid time")
        j = bisect_right(self.times[name], through)
        if not j:
            raise ValueError("person not yet seen")
        return self.by_name[name][j-1]

    def lookup(self, name, through, pair, flip):
        """Change the city value at the current address. Preserve who and when."""
        row = self.latest(name, through)
        if flip and row["time"] > self.time(self.total // 4):
            other = pair[1 - pair.index(name)]
            return dict(row, city=self.latest(other, through)["city"])
        return dict(row)


def check_timeline(docs, questions, timeline, records):
    total = len(docs)
    origin = {timeline.time(d["stamp"]) for d in docs}
    assert len(origin) == total and origin | {v["time"] for v in records} == set(range(1, total + 33))
    for q in questions:
        assert q["stamp"] <= total // 4
        pair = q["pair"]
        used = []
        for cut in (total//4, total):
            through = timeline.time(cut)
            for name in pair:
                row = timeline.lookup(name, through, pair, False)
                assert row == [r for r in records if r["name"] == name and r["time"] <= through][-1]
                swap = timeline.lookup(name, through, pair, True)
                assert (swap["time"], swap["name"]) == (row["time"], name)
                assert (swap["city"] != row["city"]) == (cut == total)
                used.append(row["city"])
        assert len(set(used)) == 4
    return total + len(records)
