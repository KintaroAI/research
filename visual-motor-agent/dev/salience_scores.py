"""Task 00418. Compare learning and retention, with the actual moving masks."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from latent_wm import Model
from priming_audit import require
from salience import ARMS, K, SAVES, WIDTH

WORLDS = ("Discs", "A", "Breakout")
METRICS = ("A", "food", "poison", "ball", "paddle")
EXITS = tuple(range(2000, 60001, 2000))
LATE = (48000, 54000, 60000)


def family(name):
    if name in ("when", "where", "blank"):
        return "Position and blank"
    root = name.split(".")
    if root[0] in ("inp", "out"):
        return "Input and output"
    if root[0] == "norm" or root[2] in ("n1", "n2"):
        return "Normalization"
    if root[2] in ("qkv", "proj"):
        return "Attention"
    require(root[2] == "mlp", "Unknown parameter type")
    return "Feed-forward"


def layout(cfg):
    labels, counts = [], []
    for name, p in Model(cfg).predictor.named_parameters():
        labels.append(family(name))
        counts.append(p.numel())
    require(sum(counts) == WIDTH, "Wrong predictor layout")
    kinds, indices = np.unique(labels, return_inverse=True)
    return kinds.tolist(), np.repeat(indices.astype(np.int8), counts)


def exit_overlap(masks, lag):
    """Mean percentage of selected coordinates retained across visit exits."""
    return float(np.mean([100*np.count_nonzero(a & b)/np.count_nonzero(a)
                          for a, b in zip(masks[:-lag], masks[lag:], strict=True)]))


def activity(folder):
    info = json.loads((folder/"info.json").read_text())
    k = WIDTH if folder.name == "Dense" else K
    require(info["k"] == k, "Different mask budget")
    with np.load(folder/"trace.npz", allow_pickle=False) as trace:
        overlap = trace["overlap"]
        require(len(overlap) == 59969 and overlap[0] == 0
                and (trace["counts"] == k).all(), "Missing updates")
    masks, visits, coverage = [], [], {}
    groups, types = layout(info["model"])
    # By final target tick, including the first 31 frames spanning each switch.
    worlds = np.zeros((3, WIDTH), dtype=np.int32)
    prev = np.zeros(WIDTH, dtype=np.uint16)
    for i, t in enumerate(EXITS):
        w = i % 3
        mask = np.unpackbits(np.load(folder/"masks"/f"{t}.npy", allow_pickle=False)).astype(bool)
        clocks = np.load(folder/"clocks"/f"{t}.npy", allow_pickle=False)
        require(mask.shape == clocks.shape == (WIDTH,) and mask.sum() == k
                and (clocks >= prev).all(), "Bad mask or clocks")
        delta = clocks-prev
        require(delta.sum() == k*(2000 if i else 1969), "Wrong update count")
        worlds[w] += delta
        visits.append(dict(tick=t, world=WORLDS[w], touched=int(np.count_nonzero(delta)),
                           new=int(np.count_nonzero((delta > 0) & (prev == 0)))))
        coverage[str(t)] = 100*np.count_nonzero(clocks)/WIDTH
        prev = clocks
        masks.append(mask)
    require(np.array_equal(worlds.sum(0), prev), "Missing updates by world")
    selected = np.stack(masks)
    # Pool the final mask of each visit, then split by the last world.
    families = {}
    for j, label in enumerate(groups):
        idx = types == j
        group = prev[idx]
        families[label] = dict(parameters=len(group), touched=int(np.count_nonzero(group)),
                               updates=int(group.sum()), pct_active=100*float(group.mean())/59969,
                               exits={name: 100*float(selected[w::3, idx].mean())
                                      for w, name in enumerate(WORLDS)})
    require(sum(x["updates"] for x in families.values()) == k*59969, "Lost parameter family")
    # Percentage of all updates captured by the most frequently selected tenth.
    most = np.partition(prev, WIDTH-K)[-K:]
    return dict(coverage=coverage, visits=visits, families=families,
                pct_consecutive=100*float(overlap[1:].mean())/k,
                pct_lag={str(lag): exit_overlap(masks, lag) for lag in (1, 2, 3, 6)},
                distinct_worlds=np.bincount((worlds > 0).sum(0), minlength=4).tolist(),
                updates_by_quantile=np.percentile(prev, [0, 10, 50, 90, 100]).tolist(),
                hottest_tenth=100*int(most.sum())/(k*59969))


def study(probes):
    rows = {}
    for arm in ARMS:
        for mode in (("Full",) if arm == "Dense" else ("Full", "Sparse")):
            def mean(times):
                return {metric: float(np.mean([probes[arm][str(t)][mode]["pct"][metric]
                                               for t in times])) for metric in METRICS}
            end = mean(LATE)
            after_a = mean([t-2000 for t in LATE])
            after_discs = mean([t-4000 for t in LATE])
            # Nine complete practice-to-return gaps per world. Exclude the
            # tenth visit uniformly, even though Discs has a final gap.
            gaps = {}
            for i, world in enumerate(WORLDS):
                exits = EXITS[i::3][:9]
                gaps[world] = dict(practiced=mean(exits), before_return=mean([t+4000 for t in exits]))
            rows[arm if mode == "Full" else arm+"10"] = dict(
                Discs=after_discs, A=after_a, Breakout=end, drop=after_a["A"]-end["A"], gaps=gaps)
    return rows


def decision(rows):
    top = rows["Top"]
    def passes(control):
        lead = top["Breakout"]["A"]-rows[control]["Breakout"]["A"]
        return dict(lead=lead, enough=lead >= 5., less_drop=top["drop"] < rows[control]["drop"])
    control = {name: passes(name) for name in ("Dense", "Random")}
    change = {metric: top["Breakout"][metric]-rows["Dense"]["Breakout"][metric]
              for metric in ("food", "ball", "paddle")}
    useful = all(r["enough"] and r["less_drop"] for r in control.values()) and min(change.values()) >= -5.
    return dict(controls=control, change=change, useful=useful)


def run(out):
    probes = json.loads((out/"probes.json").read_text())
    for arm, rows in probes.items():
        require(tuple(sorted(map(int, rows))) == SAVES and rows["0"] == probes["Dense"]["0"],
                "Missing open checks or inconsistent initial skill")
    late = study(probes)
    data = dict(arms={}, late=late, decision=decision(late),
                masks={arm: activity(out/arm) for arm in ARMS}, probes=probes)
    archive(out/"summary.json", data, False)
    print(data["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
