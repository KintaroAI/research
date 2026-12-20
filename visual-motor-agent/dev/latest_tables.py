"""Task 00227. Acquisition, retention and reassignment with only the newest window.

Accuracy is averaged over recordings and assignments equally, then over
the six saves for each budget. Turnover counts individual assignment-0
targets at +16 across recordings. Their retained fraction uses the pooled
switch hits as denominator. No test-time learning is needed for this read.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import correction_tables as C
import shuffle_tables as S


ENDS = (60000, 480000)
LATE = {end: tuple(range(end-25000, end+1, 5000)) for end in ENDS}
SAVES = (10000, 20000, 25000, 30000, *LATE[60000], 120000, 240000, 360000, *LATE[480000])
SEEN = dict(first=slice(0, 1), one=slice(1, 2), two=slice(2, 3), later=slice(1, 3))
GROUPS = dict(**SEEN, unseen=slice(3, 6))
COMPARISONS = ("first", "later", "unseen")


def rates(hit, eligible):
    """Individual and all-three rates per horizon, with separate denominators."""
    if (hit & ~eligible[:, None]).any():
        raise ValueError("Ineligible target counted as correct")
    return dict(accuracy=S.rate(hit.sum((2, 4)), eligible[:, None].sum((2, 4))),
                joint=S.rate(hit.all(-1).sum(2), eligible[:, None].all(-1).sum(2)))


def groups(hit, eligible, assignments=GROUPS):
    return {key: rates(hit[:, part], eligible) for key, part in assignments.items()}


def read(path, masks):
    with np.load(path, allow_pickle=False) as record:
        hit, valid = record["hit"], record["eligible"]
        shape = (4, 6, 128, 3, 3)
        if (hit.shape != shape or valid.shape != shape or hit.dtype != bool or valid.dtype != bool
                or not (valid == masks.eligible[:, None]).all()
                or not np.array_equal(record["joint"], hit.all(-1))
                or not np.array_equal(record["joint_eligible"], valid.all(-1))):
            raise ValueError(f"Inconsistent forecast at {path}")
        return hit


def replay_scores(folder, seed, masks):
    """vm-00211 archived hits for seen assignments at +16 only. Keep other horizons null."""
    rows = {}
    for t in (20000, *LATE[60000]):
        path = folder / f"retention_s{seed}_{t}.npz"
        with np.load(path, allow_pickle=False) as record:
            hit, valid = record["hit16"], record["eligible16"]
            if (hit.shape != (4, 3, 128, 3) or valid.shape != hit.shape
                    or hit.dtype != bool or valid.dtype != bool
                    or not (valid == masks.eligible[:, None, :, 1]).all()):
                raise ValueError(f"Inconsistent replay eligibility at {path}")
        row = groups(hit[..., None, :], masks.eligible[:, :, 1:2], SEEN)
        if t != 20000:
            path = folder / f"Correct_s{seed}" / f"normal_{t}.npz"
            with np.load(path, allow_pickle=False) as record:
                row["unseen"] = rates(S.read(record, masks), masks.eligible)
        rows[str(t)] = row
    mean = S.average([rows[str(t)] for t in LATE[60000]])
    for row in (*rows.values(), mean):
        for name in SEEN:
            for metric, value in row[name].items():
                row[name][metric] = [None, value[0], None]
    return dict(by_save=rows, mean=mean)


def turnover(switch, end, dense, eligible):
    """Use the same recording, origin and law at switch, endpoint and Dense."""
    def cohort(mask):
        prior = switch & mask
        n = int(prior.sum())
        kept = int((prior & end).sum())
        return dict(eligible=int(mask.sum()), switch=n, kept=kept, lost=n-kept,
                    gained=int((mask & end & ~switch).sum()), retained=kept/n if n else None)
    return dict(all=cohort(eligible), dense_missed=cohort(eligible & ~dense))


def shuffle(folder, tick, normal, masks, expected):
    stats, changes = C.routes(folder / f"routes_{tick}.npz", expected)
    draws = {}
    for d in C.DRAWS:
        with np.load(folder / f"shuffle_{tick}_{d}.npz", allow_pickle=False) as record:
            trial = C.score(S.read(record, masks), masks, normal)
        draws[str(d)] = dict(**trial, changed=changes[d])
    return dict(normal=dict(**C.score(normal, masks), routing=stats),
                shuffled=S.average(list(draws.values())), by_draw=draws)


def summarize(out, previous, replay, seed, masks, expected):
    dense = read(previous / f"Dense_s{seed}" / "forecast_60000.npz", masks)
    folder = out / f"Latest_s{seed}"
    rows, flips, interventions = {}, {}, {}
    for t in SAVES:
        hit = read(folder / f"forecast_{t}.npz", masks)
        rows[str(t)] = groups(hit, masks.eligible)
        if t == 20000:
            switch = hit[:, 0, :, 1]
        if t in ENDS:
            flips[str(t)] = turnover(switch, hit[:, 0, :, 1], dense[:, 0, :, 1], masks.eligible[:, :, 1])
            interventions[str(t)] = shuffle(folder, t, hit[:, 3:6], masks, expected)
    means = {str(end): S.average([rows[str(t)] for t in LATE[end]]) for end in ENDS}
    return dict(dense=groups(dense, masks.eligible), replay=replay_scores(replay, seed, masks),
                by_save=rows, means=means, turnover=flips, shuffle=interventions)


def accuracy(row, names=COMPARISONS):
    return np.array([row[k]["accuracy"][1] for k in names])


def report(name, run):
    """Compare unrounded rates. A stable first score requires prior acquisition."""
    switch = run["by_save"]["20000"]
    gain = accuracy(switch)[0] - accuracy(run["dense"])[0]
    print(name, "+16 percentages. First, later 1, later 2, combined later, unseen.")
    for key, row in (("Dense", run["dense"]), ("Replay mean", run["replay"]["mean"]),
                     *run["by_save"].items()):
        print(" ", key, S.percent(accuracy(row, GROUPS)))
    print("  First at 20k minus Dense (pp)", round(100*gain, 3))
    changes = []
    for key, mean in run["means"].items():
        diff = accuracy(mean) - accuracy(run["replay"]["mean"])
        changes.append(accuracy(mean)[0] - accuracy(switch)[0])
        print(" ", key, "late mean", S.percent(accuracy(mean, GROUPS)))
        print("  First, later and unseen minus replay (pp)", S.percent(diff),
              "all within margin or better", bool((diff >= -.02).all()))
        print("  First minus 20k (pp)", round(100*changes[-1], 3), "endpoint counts", run["turnover"][key])
        trial = run["shuffle"][key]["shuffled"]
        print("  Endpoint +16 minus shuffle (pp)", round(100*trial["delta"][1], 3),
              "reaches two points", trial["delta"][1] >= .02, "ordered and unordered changes (%)",
              S.percent([trial["changed"]["ordered"], trial["changed"]["unordered"]]))
    print("  Clear acquisition", gain >= .02, "and retention at both means",
          gain >= .02 and min(changes) >= -.02)
    extension = accuracy(run["means"]["480000"]) - accuracy(run["means"]["60000"])
    print("  480k minus 60k late means (pp) first, later, unseen", S.percent(extension),
          "reaches two points", (extension >= .02).tolist())


def tables(out, previous, replay):
    masks, expected = S.masks(), C.sources()
    runs = {}
    summary = dict(recordings=S.T.RECORDINGS, assignments=list(range(6)), horizons=S.HORIZONS,
                   saves=SAVES, draws=C.DRAWS, counts=S.counts(masks), runs=runs)
    for seed in (1, 2):
        name = f"Latest_s{seed}"
        runs[name] = summarize(out, previous, replay, seed, masks, expected)
        report(name, runs[name])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "replay"):
        p.add_argument("--"+name, type=Path, required=True)
    tables(**vars(p.parse_args()))
