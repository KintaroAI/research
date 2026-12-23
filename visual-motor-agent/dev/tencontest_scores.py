"""Task 00406. Separate the allocation of online updates from measured prediction skill."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from tencontest_check import END, MODELS, SAVES, WORLDS, require
from tencontest_open import audit

LATE = 820_000
BIN = 30_000
VISIT = 2000
KEYS = ("A", "food", "poison", "ball", "paddle")
MARGINS = {"A": 10, "food": 10, "ball": 2}


def counts(ids):
    return np.bincount(ids.ravel(), minlength=MODELS)


def shares(steps):
    """One unit per individual update. The same two writers can each take at most 50%."""
    n = steps.sum()
    require(steps.shape == (MODELS,) and n > 0 and steps.min() >= 0, "Invalid exposure")
    rank = np.argsort(-steps, kind="stable")
    cumulative = steps[rank].cumsum()
    return dict(steps=steps.tolist(), pct=(100*steps/n).tolist(), rank=rank.tolist(),
                top2=float(100*cumulative[1]/n), top3=float(100*cumulative[2]/n),
                k95=int(np.flatnonzero(100*cumulative >= 95*n)[0])+1,
                effective=float(n**2/(steps @ steps)))


def coverage(bins):
    """Find all smallest sets whose members collectively cover >=95% in *every* bin."""
    a = np.array([b["steps"] for b in bins], dtype=np.int64)
    totals = a.sum(1)
    require(a.shape == (6, MODELS) and (totals > 0).all(), "Expected six nonempty bins")
    for size in range(1, MODELS+1):
        sets = [list(c) for c in combinations(range(MODELS), size)
                if (100*a[:, c].sum(1) >= 95*totals).all()]
        if sets:
            return dict(k=size, sets=sets, broad=bool((100*a >= totals[:, None]).all()))
    raise AssertionError("Full bank failed to cover the updates")


def pairs(ids):
    """Frequency of the unordered incumbents at issue. Do not count an internal swap twice."""
    low, high = np.sort(ids[:, :2], axis=1).astype(int).T
    freq = np.bincount(low*MODELS+high)
    return [dict(pair=list(divmod(int(k), MODELS)), n=int(freq[k]), pct=float(100*freq[k]/len(ids)))
            for k in np.argsort(-freq, kind="stable") if freq[k]]


def tenures(writes):
    """Interval bounds are inclusive training ticks. A final verdict cannot add time."""
    ordered = np.sort(writes, axis=1)
    breaks = np.flatnonzero((ordered[1:] != ordered[:-1]).any(1))+1
    start, stop = np.r_[0, breaks], np.r_[breaks, len(writes)]

    def span(i):
        return dict(pair=ordered[start[i]].tolist(), first=int(start[i]+32),
                    last=int(stop[i]+31), ticks=int(stop[i]-start[i]))

    return dict(n=len(start), first=span(0), last=span(-1), longest=span((stop-start).argmax()),
                median=float(np.median(stop-start)),
                at_least_one_visit=int(np.count_nonzero(stop-start >= VISIT)))


def mixed(t):
    # A rolling 24 + 8 window ending on tick t touches a world cut in its first 31 ticks.
    return (t-32)//VISIT != (t-1)//VISIT


def baseline_costs(frames, origins):
    """Copy the last observed image or fill all pixels with its most frequent shade."""
    copied, flat = [], []
    for block in np.array_split(origins, 256):
        last = frames[block-1]
        shade = np.array([np.bincount(x.ravel()).argmax() for x in last])
        future = frames[block[:, None]+np.arange(8)].astype(np.float32)
        for image, costs in ((last[:, None], copied), (shade[:, None, None, None], flat)):
            residual = (future-image.astype(np.float32))/255
            costs.append(np.square(residual).mean((1, 2, 3)))
    return np.concatenate(copied), np.concatenate(flat)


class Trace:
    def __init__(self, out):
        with np.load(out/"Cold/training.npz", allow_pickle=False) as f:
            self.writes = f["writes"]
            self.ticks = f["origin"]+8
            self.ids, self.after = f["ids"], f["after"]
            self.errors = f["errors"]
            self.mean = f["mean"]
        frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
        self.copy, self.flat = baseline_costs(frames, self.ticks-8)
        self.admit = (self.after == self.ids[:, 2:3]).any(1)
        self.flip = (~self.admit) & (self.after[:, 0] != self.ids[:, 0])

    def section(self, start, end, *, world=None, split=None):
        """Only ticks start < t <= end. Visits use the last target's world."""
        left, right = np.searchsorted(self.ticks, (start, end), side="right")
        rows = np.arange(left, right)
        updates = np.arange(max(start+1, 32), end+1)
        if world is not None:
            def match(t):
                return (t-1)//VISIT % len(WORLDS) == WORLDS.index(world)
            rows, updates = rows[match(self.ticks[rows])], updates[match(updates)]
        if split is not None:
            rows = rows[mixed(self.ticks[rows]) == split]
            updates = updates[mixed(updates) == split]
        ids, after = self.ids[rows], self.after[rows]
        admitted = self.admit[rows]
        exposure = shares(counts(self.writes[updates-32]))
        mse = np.column_stack([self.errors[rows], self.mean[rows], self.copy[rows], self.flat[rows]])
        return dict(start=start, end=end, **exposure, trials=len(ids), admissions=int(admitted.sum()),
                    flips=int(self.flip[rows].sum()), wins=counts(after[:, 0]).tolist(),
                    offers=counts(ids[:, 2]).tolist(), accepted=counts(ids[admitted, 2]).tolist(),
                    pairs=pairs(ids), mse=dict(zip(("first", "second", "trial", "pair", "copy", "flat"),
                                                  mse.mean(0, dtype=np.float64).tolist(), strict=True)))

    def period(self, start, end):
        def detail(world):
            return dict(**self.section(start, end, world=world),
                        within=self.section(start, end, world=world, split=False),
                        mixed=self.section(start, end, world=world, split=True))
        return dict(**detail(None), worlds={w: detail(w) for w in WORLDS})

    def describe(self):
        bins = [self.section(t, min(t+BIN, END)) for t in range(0, END, BIN)]
        visits = [dict(world=WORLDS[t//VISIT % 3], **self.section(t, t+VISIT))
                  for t in range(0, END, VISIT)]
        tail = [self.section(t, t+BIN) for t in range(LATE, END, BIN)]
        full, early, late = self.period(0, END), self.period(0, BIN), self.period(LATE, END)
        for rows, section in ((visits, full), (bins, full), (tail, late)):
            require(np.array_equal(np.sum([x["steps"] for x in rows], axis=0), section["steps"])
                    and all(sum(x[k] for x in rows) == section[k]
                            for k in ("trials", "admissions", "flips")), "Inconsistent bins")
        active = [np.nonzero((self.writes == i).any(1))[0] for i in range(MODELS)]
        return dict(full=full, early=early, late=late, bins=bins, visits=visits, tail=tail,
                    coverage=coverage(tail), tenures=tenures(self.writes),
                    first=[int(q[0]+32) if len(q) else None for q in active],
                    last=[int(q[-1]+32) if len(q) else None for q in active])


def achievements(tests):
    """Compare each model to its own start AND to Copy. Keep every checkpoint delta."""
    def vector(test, k):
        return np.array([row["pct"][k] for row in test["forced"]])
    gains = {}
    evidence = {}
    for k in KEYS:
        ref = vector(tests[0], k)
        copy = tests[0]["Copy"]["pct"][k]
        by_time = np.stack([vector(tests[t], k) for t in SAVES])
        delta = by_time-np.maximum(copy, ref)
        gains[k] = dict(vs_start=(by_time-ref).tolist(), vs_copy=(by_time-copy).tolist())
        if k in MARGINS:
            meets = (delta[-6:] >= MARGINS[k]).sum(0)
            evidence[k] = dict(margin=MARGINS[k], counts=meets.tolist(),
                               passed=np.flatnonzero(meets >= 2).tolist())
    return dict(changes=gains, evidence=evidence)


def run(out):
    tests = audit(out)
    print("Verified every open reading at", len(tests), "checkpoints", flush=True)
    stats = Trace(out).describe()
    result = dict(ids="zero-based", order=list(SAVES), arms={"Cold": stats}, tests=tests,
                  **achievements(tests))
    (out/"summary.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n")
    print("Final six bins", stats["coverage"], flush=True)
    print("Repeated skill evidence", result["evidence"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
