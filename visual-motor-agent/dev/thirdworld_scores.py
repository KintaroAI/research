"""Task 00416. Is the new world learned, and by which of the three predictors?"""
import argparse
import json
from pathlib import Path

import numpy as np

from newcomer_scores import describe, recount, runs, summarize
from priming_audit import require
from thirdworld import NAMES, ORDER, SAVES

LATE = (54000, 60000)


def allocation(log, opening):
    r = summarize(log, opening, names=NAMES, worlds=ORDER)
    require(np.all(np.sort(log["ids"], axis=1) == np.arange(3)), "Missing contestant")
    trials = log["ids"][:, 2]
    results = log["after"]
    admitted = (trials[:, None] == results).any(axis=1)
    new_writes = (log["writes"] == 2).any(axis=1)
    t = np.arange(32, 60001)
    v = log["origin"] + 8

    def slice_count(select, a=0, b=60000):
        u = (t > a) & (t <= b) & select(t-1)
        e = (v > a) & (v <= b) & select(v-1)
        eligible = int(u.sum())
        require(eligible > 0, "Empty slice")
        group = describe(log["writes"][u], trials[e], trials[e & admitted], results[e, 0], 3)
        used = t[u & new_writes]
        require(len(used) == group["counts"][2] and sum(group["counts"]) == 2*eligible,
                "Training exposure mismatch")
        return dict(**group, ticks=eligible, first_update=int(used[0]) if len(used) else None,
                    last_update=int(used[-1]) if len(used) else None,
                    pct_ticks=100*len(used)/eligible, pct_seats=50*len(used)/eligible)

    def within(k):
        return lambda x: (x//2000 % 3 == k) & (x % 2000 >= 31)

    def letter(x):
        return x//2000 % 3 == 1

    for i, world in enumerate(ORDER):
        group = r["worlds"][world]
        group["pure"] = slice_count(within(i))
        group["late"] = slice_count(within(i), 42000)
        for field in ("trials", "admissions", "counts", "first"):
            require(group["pure"][field] == group["within"][field], "Wrong world block")
    r["continuous_A"] = slice_count(lambda x: letter(x) & (x % 500 >= 31))
    r["board_change"] = slice_count(lambda x: letter(x) & (x % 2000 >= 31) & (x % 500 < 31))
    r["breakout_all"] = slice_count(lambda x: x//2000 % 3 == 2)
    r["breakout_visits"] = [slice_count(within(2), end-2000, end) for end in range(6000,60001,6000)]
    r["prearrival"] = slice_count(lambda x: x < 4000)
    r["first_visit"] = [slice_count(within(2), 4000, b) for b in (4500, 5000, 6000)]
    r["breakout_stays"] = [runs(new_writes[(t > b-2000) & (t <= b)], b-1999)
                           for b in range(6000,60001,6000)]
    return r


def verdict(tests, training):
    def hits(t, i):
        return tests[t]["forced"][i]["counts"]["ball"]["hits"]
    skills = {}
    for i, name in enumerate(NAMES):
        copy = tests[4000]["Copy"]["counts"]["ball"]
        base = max(copy["hits"], hits(4000, i))
        require(copy["n"] == 1005, "Unexpected ball denominator")
        passed = [100*(hits(t, i)-base) >= 10*copy["n"] for t in LATE]
        leads = [all(hits(t, i) > hits(t, j) for j in range(3) if j != i) for t in LATE]
        skills[name] = dict(floor=100*base/copy["n"]+10, passed=passed, acquired=all(passed),
                            leads=leads, best=all(leads))
    late = training["worlds"]["Breakout"]["late"]
    return dict(skills=skills, sustained=2*late["counts"][2] >= late["ticks"])


def run(out):
    folder = out/"Mixed"
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        log = dict(f)
    with np.load(folder/"calibration.npz", allow_pickle=False) as f:
        training = allocation(log, f["active"])
    tests = recount(folder, size=3, saves=SAVES)
    summary = dict(arms={}, names=NAMES, worlds=ORDER, tests=tests, training=training,
                   start=json.loads((out/"parents.json").read_text()), decision=verdict(tests, training))
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
