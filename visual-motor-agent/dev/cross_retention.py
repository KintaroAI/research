"""Exploratory breakdown of the same held-out targets before and after the gap.

Run after cross_scores. These counts do not change the planned decisions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import cross_data as data
import shift_scores as S

BASE = 960000


def repeat_transition(previous, current):
    """Follow each current letter to its old location and copy that location today."""
    previous, current = np.asarray(previous), np.asarray(current)
    if (previous.shape != current.shape or previous.shape[-1] != 16
            or not np.all(np.sort(previous) == np.arange(16))
            or not np.all(np.sort(current) == np.arange(16))):
        raise ValueError("The lookup needs all 16 glyphs once per page")
    locations = np.take_along_axis(np.argsort(previous), current, axis=-1)
    return np.take_along_axis(current, locations, axis=-1)


def transitions(before, after, active):
    if before.shape != after.shape or before.shape != active.shape:
        raise ValueError("Unmatched targets")
    return S.paired(before[active], after[active])


def failures(ah, dh, current, pred_a, pred_d, base, subset):
    a, d = pred_a == ah, pred_d == dh
    take = subset & (ah != dh)
    # D was correct alongside A before the gap. A still works but D no longer does.
    lost = take & base & a & ~d
    if np.any((current == ah) | (current == dh)):
        raise ValueError("Copy matches a changed glyph")
    errors = dict(shift=int((lost & (pred_d == ah)).sum()), copy=int((lost & (pred_d == current)).sum()),
                  blank=int((lost & (pred_d == S.F.BLANK)).sum()))
    errors["other"] = int(lost.sum()) - sum(errors.values())
    return dict(joint=transitions(base, a & d, take), d_errors_with_a=errors)


def letters(folder, run, ticks):
    targets, lookup = {}, {}
    for rule in ("A", "D"):
        x = data.exam(rule)
        prev, now = x["history"][:, :, -8], x["history"][:, :, -1]
        nxt = x["future"][:, :, 6]
        lookup[rule] = int((repeat_transition(prev, now) == nxt).sum())
        targets[rule] = S.GLYPHS[nxt]
    all_cells = np.ones_like(now, bool)
    first = all_cells.copy()
    first[1:] = False
    rows = {}
    for t in ticks:
        a, d = (S.predictions(folder/f"{k}_forecast_{t}.npz", "Pixels")["external"][0][:, :, 0]
                for k in ("A", "D"))
        if t == BASE:
            base = (a == targets["A"]) & (d == targets["D"])
        row = {k: failures(targets["A"], targets["D"], S.GLYPHS[now], a, d, base, mask)
               for k, mask in [("all", all_cells), ("age0", first), ("later", ~first)]}
        counts = row["all"]["joint"]
        ref = run["checkpoints"][str(t)]["pairs"]["disagree"]
        if counts["both"]+counts["gained"] != ref["both"] or sum(counts.values()) != ref["total"]:
            raise ValueError("Joint readings disagree")
        rows[str(t)] = row
    return dict(lookup=lookup, checkpoints=rows)


def food(images):
    import cross_discs as X
    turns, held, unseen = [], [], []
    for seed, block in zip(X.OPEN, np.split(images, 4), strict=True):
        exam, e, s = X._recording(seed)
        changed = exam.state["turned"][e[:, None], s[:, None]+np.arange(1, 9)].any(axis=1)
        d, f, k = X.W.read_things(exam, e, s+7, block[:, 7:])
        mask = np.array(k) == "food"
        np.testing.assert_array_equal(mask, exam.kinds == 0)
        if not np.isfinite(d[mask]).all():
            raise ValueError("Expected the same eligible targets")
        turns.append(changed[:, mask])
        held.append(((d[mask, :, 0] <= X.W.HOLD) & f[mask, :, 0]).T)
        unseen.append(~f[mask, :, 0].T)
    return tuple(np.concatenate(x) for x in (turns, held, unseen))


def motion(folder, run, ticks):
    rows = {}
    for t in ticks:
        with np.load(folder/f"Discs_forecast_{t}.npz", allow_pickle=False) as archive:
            turned, hit, missed = food(archive["pixels"])
        if t == BASE:
            before, reference = hit, turned
        np.testing.assert_array_equal(reference, turned)
        ref = run["results"]["Discs"][f"forecast_{t}"]["food"]
        if (hit.size, hit.sum(), missed.sum()) != (ref["n"], ref["hits"], ref["misses"]):
            raise ValueError("Inconsistent motion counts")
        rows[str(t)] = {name: dict(hits=transitions(before, hit, subset),
                                   undetected=int((subset & missed).sum()),
                                   lost_to_nondetection=int((subset & before & missed).sum()))
                        for name, subset in [("all", np.ones_like(hit)), ("turned", turned), ("straight", ~turned)]}
    return dict(checkpoints=rows)


def read(out):
    run = json.loads((out/"summary.json").read_text())["Run"]
    ticks = [t for t in run["saves"] if t >= BASE]
    if not ticks or ticks[0] != BASE:
        raise ValueError("Missing pre-gap reference")
    report = letters if run["tests"] == ["A", "D"] else motion
    return report(out/"Run", run, ticks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    print(json.dumps(read(**vars(p.parse_args())), indent=2))
