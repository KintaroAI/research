"""Task 00422. Predeclared first-click decisions and descriptive diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_train import SAVES
import cursor_world as world
from folio_eval import archive
from priming_audit import require
from world.printed_glyphs import BACKGROUND, glyphs


def outcomes(results):
    """Thresholds use counts, never scores rounded for display."""
    n = 180
    hits = {t: results[t]["held"]["hit"] for t in SAVES}
    for t in SAVES:
        require(results[t]["held"]["n"] == n and 0 <= hits[t] <= n, "Incomplete held-out trial")
    taught, away = hits[100000], hits[300000]
    acquired = 100*taught >= 80*n and 100*(taught-hits[0]) >= 30*n
    kept = acquired and 100*away >= 80*n and 100*(taught-away) <= 10*n
    delay = None
    if acquired:
        delay = next((k for k in (0, 32, 100, 500)
                      if 100*(taught-hits[300000+k]) <= 5*n), None)
    return dict(acquired=acquired, retained=kept if acquired else None,
                loss_points=100*(taught-away)/n, within_five_at=delay,
                familiar_gap=100*(results[100000]["seen"]["hit"]-taught)/n)


def counts(cmd):
    return {c: int((cmd == c.encode("ascii")).sum()) for c in world.COMMANDS+"?"}


def blank_tiles(glyphs_at_start):
    """Post hoc diagnostic of the first decision. Count only unique matches to paper."""
    x = glyphs_at_start.reshape(-1, 256).astype(np.float64)
    letters = glyphs(16).reshape(-1, 256).astype(np.float64)
    ink = (x*x).sum(1)[:, None] + (letters*letters).sum(1) - 2*x@letters.T
    paper = np.square(x-BACKGROUND).sum(1)
    return int((paper < ink.min(1)).sum())


def breakdown(data):
    """First-action confusion and paths by distance. Diagnostic only, no simulator feedback."""
    starts = data["starts"][:180]
    actions, hits = data["actions"][:180], data["hit"][:180]
    distances = np.array([world.distance(c, t) for c, t, _ in starts])
    correct = np.array([world.teacher(c, t) for c, t, _ in starts])
    conf = {c: counts(actions[correct == c, 0]) for c in "UDLR"}
    sections = {}
    for low, high in ((1, 2), (3, 5), (6, 10)):
        mask = (low <= distances) & (distances <= high)
        sections[f"{low}-{high}"] = dict(n=int(mask.sum()), hit=int((hits[mask, 0] > 0).sum()))
    return dict(first=counts(actions[:, 0]), confusion=conf, by_distance=sections,
                two_optimal=int(((hits[:, 0] == distances+1) &
                                 (hits[:, 1] == hits[:, 0] + 1 + np.array([
                                     world.distance(t, z) for _, t, z in starts]))).sum()))


def exposure(rows, splits):
    """A previously exposed pair need not have occurred with the same recent history."""
    old = rows[:, :2].astype(int)
    visits = np.bincount(36*old[:, 0]+old[:, 1], minlength=36*36).reshape(36, 36)
    values = visits[tuple(splits["seen"][:, :2].T)]
    require(not visits[tuple(splits["held"][:, :2].T)].any(), "Held start visited")
    return dict(starts=int(rows[:, 3].sum()), clicks=int(visits.trace()),
                pairs=int(np.count_nonzero(visits)), seen=int(np.count_nonzero(values)),
                minimum=int(values.min()), maximum=int(values.max()), total=int(values.sum()))


def run(out):
    scores, diagnostics = {}, {}
    splits = world.splits()
    for t in SAVES:
        row = json.loads((out/f"test_{t}.json").read_text())
        require(row["tick"] == t, "Wrong time")
        scores[t] = row
        with np.load(out/"forecasts"/f"{t}.npz", allow_pickle=False) as data:
            for i, split in enumerate(("held", "seen")):
                require(np.array_equal(data["starts"][180*i:180*(i+1)], splits[split]),
                        "Different layouts")
            diag = breakdown(data)
            diag["blank_tiles"] = blank_tiles(data["glyphs"][:180, 0])
        require(sum(v["hit"] for v in diag["by_distance"].values()) == row["held"]["hit"]
                and diag["first"]["?"] + row["held"]["readable"] == 180,
                "Inconsistent first step or successful clicks")
        diagnostics[str(t)] = diag
        print(t, "first/both on unseen", row["held"]["hit"], row["held"]["second"],
              "first on familiar", row["seen"]["hit"], "immediate clicks", row["click"]["hit"])
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        actual = {key: exposure(demos[key], splits) for key in ("teach", "return")}
    require(actual["teach"]["seen"] == 180, "Unfamiliar control layouts")
    result = dict(decisions=outcomes(scores), exposure=actual, diagnostics=diagnostics,
                  scores={str(t): v for t, v in scores.items()},
                  vision=json.loads((out/"vision.json").read_text()),
                  second_pairs={k: len(np.unique(v[:, 1:], axis=0)) for k, v in splits.items()})
    archive(out/"summary.json", result, False)
    print(result["decisions"], actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
