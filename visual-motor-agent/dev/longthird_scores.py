"""Task 00417. Separate access to the two training seats from skill on open histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cross_data as X
from longthird import NAMES, ORDER, SAVES, prior
from newcomer_scores import describe, recount, runs
from priming_audit import require
from shift_check import IDS
from thirdworld_letters import read

END = 1_000_000
LAST = (990000, 996000)
LATE = (978000, 996000)
# Sorted lines for Mixed/{test_*.json,forecasts/*.npz} in vm-00401/SHA256RESULT.
OPEN_PREFIX = "62de8546af74ac7208de9d75db30a98b2208521b15ac7d1ed562c51abe94c1aa"


def check_open_prefix(folder):
    """Compare even the predictions and observed scores that give the same counts."""
    paths = set()
    for tick in prior.SAVES:
        paths.add(folder/f"test_{tick}.json")
        state = json.loads((folder/f"state_{tick}.json").read_text())
        paths.update(folder/"forecasts"/f"{k}.npz" for k in state["weights"])
    result = hashlib.sha256()
    for path in sorted(paths):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        result.update(f"{digest}  {path.relative_to(folder.parent)}\n".encode())
    require(result.hexdigest() == OPEN_PREFIX, "Different open prefix")
    print("Matched all", len(paths), "vm-00401 open files", flush=True)


def residence(inactive):
    """One row per visit. Do not join spans across worlds or count rank flips."""
    windows = np.stack([inactive[start:start+1969] for start in range(0, len(inactive), 2000)])
    result = {}
    for i, name in enumerate(ORDER):
        rows = windows[i::3]
        counts = np.bincount(rows.ravel(), minlength=3)
        pairs = {"+".join(n for j, n in enumerate(NAMES) if j != k): int(counts[k])
                 for k in range(3)}
        longest = [max((b-a+1 for row in rows for a, b in runs(row != k, 0)), default=0)
                   for k in range(3)]
        result[name] = dict(pairs=pairs, longest=longest,
                            switches=int((rows[:, 1:] != rows[:, :-1]).sum()))
    return result


def allocation(log, opening):
    """Count by the last target tick. A decision changes training one tick later."""
    ticks = np.arange(32, END+1)
    times = log["origin"]+8
    writes, ids, selected = log["writes"], log["ids"], log["after"]
    trial = ids[:, 2]
    entered = (trial[:, None] == selected).any(1)
    require(np.array_equal(times, np.arange(48, END+1, 16)), "Incomplete contest")
    require(np.all(np.sort(ids, axis=1) == [0, 1, 2]), "Wrong entrants")
    require(np.array_equal(entered, log["errors"][:, 2] < log["errors"][:, :2].max(1)),
            "Wrong admission")
    expected = np.vstack((opening, selected))
    require(np.array_equal(expected[:-1], ids[:, :2]), "Wrong active contestants")
    require(np.array_equal(writes, np.repeat(expected, np.diff(np.r_[31, times, END]), axis=0)),
            "Wrong learning assignments")

    def group(start=0, stop=END, keep=None):
        # Use slices for adjacent visits. Otherwise this scans the whole life 500 times.
        def index(t):
            lo, hi = np.searchsorted(t, [start, stop], side="right")
            if keep is None:
                return slice(lo, hi)
            return lo + np.flatnonzero(keep(t[lo:hi]-1))
        u, v = index(ticks), index(times)
        updates = writes[u]
        n = len(updates)
        require(n > 0, "Empty period")
        counts = describe(updates, trial[v], trial[v][entered[v]], selected[v, 0], 3)
        require(sum(counts["counts"]) == 2*n, "Inconsistent occupancy")
        active = ticks[u][(updates == 2).any(1)]
        return dict(**counts, ticks=n, pct_ticks=100*len(active)/n, pct_seats=50*len(active)/n,
                    first_update=int(active[0]) if len(active) else None,
                    last_update=int(active[-1]) if len(active) else None)

    def within(i):
        return lambda x: (x//2000 % 3 == i) & (x % 2000 >= 31)

    worlds = {}
    for i, name in enumerate(ORDER):
        worlds[name] = dict(all=group(keep=lambda x: x//2000 % 3 == i),
                            pure=group(keep=within(i)), prefix=group(0, 60000, within(i)),
                            late=group(*LATE, within(i)))
    mixed = group(keep=lambda x: x % 2000 < 31)
    continuous = group(keep=lambda x: within(1)(x) & (x % 500 >= 31))
    board = group(keep=lambda x: within(1)(x) & (x % 500 < 31))
    all_ticks = group()
    for key in ("counts", "first", "trials", "admissions"):
        require(np.array_equal(np.sum([v["pure"][key] for v in worlds.values()]+[mixed[key]],
                                      axis=0), all_ticks[key]), "World accounting")
        require(np.array_equal(np.add(continuous[key], board[key]), worlds["A"]["pure"][key]),
                "A board accounting")
    visits = [dict(stop=b, world=ORDER[(b//2000-1) % 3], all=group(b-2000, b),
                   pure=group(b-2000, b, lambda x: x % 2000 >= 31))
              for b in range(2000, END+1, 2000)]
    cycles = [dict(start=a+1, stop=min(a+6000, END), **group(a, min(a+6000, END)))
              for a in range(0, END, 6000)]
    # With three predictors, each inactive ID identifies a unique unordered pair.
    inactive = 3-writes.sum(1)
    changed = inactive[1:] != inactive[:-1]
    require(np.array_equal(ticks[1:][changed], times[:-1][entered[:-1]]+1),
            "Unexpected switch times")
    pairs = {"+".join(n for j, n in enumerate(NAMES) if j != i): int((inactive == i).sum())
             for i in range(3)}
    for name, row in residence(inactive).items():
        pure = worlds[name]["pure"]
        require(sum(row["pairs"].values()) == pure["ticks"], "Incomplete pair count")
        worlds[name]["residence"] = row
    activity = []
    for i in range(3):
        present = inactive != i
        spans = runs(present, 32)
        gaps = runs(~present, 32)
        lengths = [b-a+1 for a, b in spans]
        require(sum(lengths) == all_ticks["counts"][i], "Wrong total updates")
        activity.append(dict(first=spans[0][0] if spans else None, last=spans[-1][1] if spans else None,
                             runs=len(spans), longest=max(lengths, default=0),
                             longest_idle=max((b-a+1 for a, b in gaps), default=0),
                             visits=sum(v["all"]["counts"][i] > 0 for v in visits),
                             pure_visits={w: sum(v["pure"]["counts"][i] > 0
                                                for v in visits if v["world"] == w) for w in ORDER}))
    return dict(all=all_ticks, prefix=group(0, 60000), late=group(*LATE), worlds=worlds,
                mixed=mixed, continuous_A=continuous, board_change=board, visits=visits, cycles=cycles,
                prearrival=group(0, 4000), pairs=pairs, activity=activity, switches=int(changed.sum()),
                inside=int((changed & ((ticks[1:]-1) % 2000 != 0)).sum()),
                last_admission=bool(entered[-1]), intervals=runs(inactive != 2, 32))


def verdict(tests, training):
    def hits(t, i):
        return tests[t]["forced"][i]["counts"]["ball"]["hits"]
    skills = {}
    copy = tests[4000]["Copy"]["counts"]["ball"]
    require(copy["n"] == 1005, "Unexpected ball denominator")
    for i, name in enumerate(NAMES):
        base = max(copy["hits"], hits(4000, i))
        passed = [100*(hits(t, i)-base) >= 10*copy["n"] for t in LAST]
        leads = [all(hits(t, i) > hits(t, j) for j in range(3) if j != i) for t in LAST]
        skills[name] = dict(floor=100*base/copy["n"]+10, passed=passed, acquired=all(passed),
                            leads=leads, best=all(leads))
    late = training["worlds"]["Breakout"]["late"]
    require(late["ticks"] == 5907, "Expected three complete Breakout visits")
    return dict(skills=skills, sustained=2*late["counts"][2] >= late["ticks"])


def live_letters(out, log):
    """Use only actual forecasts whose full context and target belong to one board."""
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    with np.load(out/"Mixed/samples.npz", allow_pickle=False) as saved:
        idx = saved["indices"]
        when = log["origin"][idx]
        keep = ((when-1)//2000 % 3 == 1) & ((when-24)//500 == (when+7)//500)
        t, ids = when[keep], log["ids"][idx[keep]]
        pixels = saved["pixels"][keep, :, 6]
    target = read(frames[t+6])
    cycle = (t-1)//6000
    boards = 20000 + 4*cycle + ((t-1) % 2000)//500
    expected = np.stack([IDS[X.episode("A", int(b))[(tick+6) % 500]]
                         for tick, b in zip(t, boards, strict=True)])
    np.testing.assert_array_equal(target, expected, strict=True)
    answers = read(pixels.reshape(-1, 64, 64)).reshape(len(t), 3, 16)
    hits = np.take_along_axis((answers == target[:, None]).sum(2), ids.argsort(1), axis=1)
    visits = []
    for i in range(167):
        rows = cycle == i
        count = int(rows.sum())
        require(count > 0, "No trials during A")
        visits.append(dict(cycle=i+1, forecasts=count, origins=t[rows].tolist(),
                           hits=hits[rows].sum(0).tolist(), pct=(100*hits[rows].mean(0)/16).tolist()))
    print("Recounted", len(t), "live A forecasts per predictor", flush=True)
    return visits


def run(out):
    folder = out/"Mixed"
    check_open_prefix(folder)
    with np.load(folder/"training.npz", allow_pickle=False) as f:
        log = dict(f)
    with np.load(folder/"calibration.npz", allow_pickle=False) as f:
        training = allocation(log, f["active"])
    letters = live_letters(out, log)
    tests = recount(folder, size=3, saves=SAVES)
    summary = dict(arms={}, names=NAMES, worlds=ORDER, tests=tests, training=training,
                   start=json.loads((out/"parents.json").read_text()), decision=verdict(tests, training))
    for path, data in (("letters.json", letters), ("summary.json", summary)):
        with (out/path).open("x") as f:
            json.dump(data, f, allow_nan=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
