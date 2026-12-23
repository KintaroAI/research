"""Task 00415. Separate challenges, admissions and actual optimization. Recount open scores."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from newcomer import NAMES, SAVES, WORLDS
from priming_audit import require
import tencontest_open as O


def world(tick, worlds=WORLDS):
    """Label a 32-frame window by its last tick, keeping an explicit mixed flag."""
    stop = tick-1
    return worlds[stop//2000 % 3], stop % 2000 < 31


def runs(flags, start):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8))).reshape(-1, 2)
    return [(int(start+a), int(start+b-1)) for a, b in edges]


def coverage(counts):
    ordered = np.sort(counts)[::-1].cumsum()
    return dict(top_two=100*int(ordered[1])/int(ordered[-1]),
                needed=int(np.searchsorted(100*ordered, 95*ordered[-1]))+1)


def describe(writes, trials, entrants, first, size=len(NAMES)):
    counts = np.bincount(writes.ravel(), minlength=size)
    return dict(counts=counts.tolist(), trials=np.bincount(trials, minlength=size).tolist(),
                admissions=np.bincount(entrants, minlength=size).tolist(),
                first=np.bincount(first, minlength=size).tolist(), **coverage(counts))


def summarize(log, opening, *, names=NAMES, worlds=WORLDS):
    ticks = np.arange(32, 60001)
    times = log["origin"]+8
    writes, trial, selected = log["writes"], log["ids"][:, 2], log["after"]
    entered = (trial[:, None] == selected).any(1)
    require(np.array_equal(entered, log["errors"][:, 2] < log["errors"][:, :2].max(1)),
            "Wrong trial outcome")
    require(len(times) == 3748 and len(writes) == len(ticks), "Incomplete contest")
    first = selected[:, 0]
    require(np.array_equal(writes, np.repeat(np.vstack((opening, selected)),
                                             np.diff(np.r_[31, times, 60000]), axis=0)),
            "Contests disagree with training")

    def subset(win, event):
        return describe(writes[win], trial[event], trial[event & entered], first[event], len(names))

    result = dict(all=subset(ticks > 0, times > 0), late=subset(ticks > 42000, times > 42000))
    for title, width in (("cycles", 6000), ("visits", 2000)):
        result[title] = [subset((ticks-1)//width == j, (times-1)//width == j)
                         for j in range(60000//width)]
    result["worlds"] = {}
    for j, name in enumerate(worlds):
        w = (ticks-1)//2000 % 3 == j
        c = (times-1)//2000 % 3 == j
        result["worlds"][name] = dict(all=subset(w, c), within=subset(
            w & ((ticks-1) % 2000 >= 31), c & ((times-1) % 2000 >= 31)))
    result["mixed"] = subset((ticks-1) % 2000 < 31, (times-1) % 2000 < 31)
    result["pairs"] = dict(Counter("+".join(names[i] for i in sorted(pair)) for pair in writes))
    changed = (np.diff(np.sort(writes.astype(int), axis=1), axis=0) != 0).any(1)
    result["switches"] = int(changed.sum())
    result["inside"] = int((changed & ((ticks[1:]-1) % 2000 != 0)).sum())
    result["activity"] = []
    for i, name in enumerate(names):
        present = (writes == i).any(1)
        intervals = runs(present, 32)
        missed = runs(~present, 32)
        require(sum(b-a+1 for a, b in intervals) == result["all"]["counts"][i], name)
        result["activity"].append(dict(
            first=intervals[0][0] if intervals else None, last=intervals[-1][1] if intervals else None,
            runs=len(intervals), longest=max((b-a+1 for a, b in intervals), default=0),
            longest_idle=max((b-a+1 for a, b in missed), default=0),
            visits=sum(v["counts"][i] > 0 for v in result["visits"]),
            cycles=sum(v["counts"][i] > 0 for v in result["cycles"])))
        if name == "New":
            result["intervals"] = [dict(start=a, end=b, world=world(a, worlds)[0], mixed=world(a, worlds)[1],
                                         decision=a-1 if a > 32 else 32,
                                         decision_mixed=world(a-1 if a > 32 else 32, worlds)[1])
                                   for a, b in intervals]
    return result


def recount(folder, *, size=len(NAMES), saves=SAVES):
    """Use independent questions and detectors. Route from scores, never from future targets."""
    target, last = O.questions()
    copy = O.score(O.decode(last, target))
    seen, cache, reports = set(), {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for tick in saves:
            state = json.loads((folder/f"state_{tick}.json").read_text())
            keys, active = state["weights"], state["active"]
            cache = {k: cache[k] for k in keys if k in cache}
            for key in keys:
                if key not in cache:
                    err, pix = O.read(folder/"forecasts"/f"{key}.npz")
                    cache[key] = err, pix, pool.submit(O.decode, pix, target)
                    seen.add(key)
            values = [cache[k] for k in keys]
            pair = None
            if active:
                a, b = (values[i][1] for i in active)
                pair = pool.submit(O.decode, {w: O.combine(a[w], b[w]) for w in WORLDS}, target)
            rows = [job.result() for _, _, job in values]
            individual = [O.score(r) for r in rows]
            chosen, routed = {}, {}
            for w, n in O.SIZES.items():
                winner = np.zeros(n, dtype=int)
                best = values[0][0][w].copy()
                for i in range(1, size):
                    loss = values[i][0][w]
                    improve = loss < best
                    best[improve], winner[improve] = loss[improve], i
                chosen[w] = np.bincount(winner, minlength=size).tolist()
                for metric, domain in {"A": "A", **O.OBJECTS}.items():
                    if w == domain:
                        routed[metric] = np.stack([r[metric] for r in rows])[winner, np.arange(n)]
            expected = dict(tick=tick, active=active, Copy=copy, forced=individual,
                            Best={k: max(range(size), key=lambda i: individual[i]["pct"][k])
                                  for k in copy["pct"]},
                            Pair=O.score(pair.result()) if active else None,
                            Auto=dict(**O.score(routed), choice=chosen))
            require(expected == json.loads((folder/f"test_{tick}.json").read_text()),
                    f"Mismatch in open tests at {tick}")
            reports[tick] = expected
            print("Independently scored", tick, flush=True)
    require({p.stem for p in (folder/"forecasts").glob("*.npz")} == seen, "Forecast inventory")
    return reports


def run(out):
    folder = out/"Mixed"
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        log = dict(f)
    with np.load(folder/"calibration.npz", allow_pickle=False) as f:
        opening = f["active"]
    result = summarize(log, opening)
    tests = recount(folder)
    summary = dict(arms={}, names=NAMES, training=result, tests=tests,
                   start=json.loads((out/"parents.json").read_text()))
    with (out/"summary.json").open("x") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
