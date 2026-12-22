"""Task 00289. Compare timing, false switches and letter errors with a second cue."""
import argparse
from pathlib import Path

import numpy as np

from band_data import ARMS
import bursts_live as B
from priming_audit import require


def mean(values):
    """Do not silently discard missed changes when comparing switching times."""
    return sum(values)/len(values) if values and None not in values else None


def decision(arms):
    """The separate audit of familiar pixels is still required for adoption."""
    four, aligned, shuffled = (arms[k]["late"] for k in ("Four", "Aligned", "Shuffled"))
    for row in (four, aligned, shuffled):
        changes = row["changes"]
        changes.update(mean_frames=mean(changes["frames"]), mean_windows=mean(changes["latency"]))
    before, after = (row["changes"]["mean_frames"] for row in (four, aligned))
    faster = None not in (before, after) and after < before
    fewer_false = aligned["rn"]["false_switches"] < shuffled["rn"]["false_switches"]
    fewer_errors = aligned["rn"]["errors"] < shuffled["rn"]["errors"]
    useful = faster and fewer_false and fewer_errors
    beats_four = aligned["rn"]["errors"] < four["rn"]["errors"]
    return dict(faster=faster, fewer_false=fewer_false, fewer_errors=fewer_errors,
                useful=useful, beats_four=beats_four, adoption_candidate=useful and beats_four)


def shortcuts(match, route, after, streak):
    """Inspect the pending wins at the previous encounter with the same visual key."""
    short = np.zeros(len(match), bool)
    for slot in np.unique(match[match >= 0]):
        ids = np.flatnonzero(match == slot)
        revised = route[ids] != after[ids]
        previous = np.r_[0, streak[ids[:-1]]]
        require(np.isin(previous[revised], [1, 3]).all(), "Unexpected wins before switch")
        short[ids] = revised & (previous == 1)
    return short


def cue_counts(wrong, mask):
    count = int(mask.sum())
    errors = int(wrong[mask].sum())
    return dict(windows=count, wrong=errors, wrong_pct=100*errors/count if count else None)


def extra(timeline, scores, cache):
    """Attach the observed strips. All cue rates refer to the underlying R/N rule."""
    with np.load(cache/"band.npz") as src:
        band = src["live"]
    kinds, noise = timeline["actual"], timeline["noise"]
    n = len(kinds)
    require(band.shape == (len(ARMS), n, 2, 64) and band.dtype == np.uint8, "Invalid live strips")
    require(np.array_equal(band[ARMS.index("Four")], band[ARMS.index("Aligned")]),
            "Different aligned and control inputs")
    left = band[..., :32].sum((-2, -1))
    right = band[..., 32:].sum((-2, -1))
    require((left != right).all(), "Ambiguous brightness")
    timeline.update(band=band, right=right > left, shortcut=np.zeros_like(right, dtype=bool))
    r, future_n = (kinds == B.D.KINDS.index(k) for k in "RN")
    for i, arm in enumerate(ARMS):
        late = scores["arms"][arm]["late"]
        short = shortcuts(*(timeline[k][i] for k in ("match", "route", "after", "streak")))
        require(not short[:late["start"]].any() and (arm != "Four" or not short.any()),
                "Shortcut outside allowed period or policy")
        timeline["shortcut"][i] = short
        late["shortcuts"] = int(short.sum())

        changes = late["changes"]
        first_two = np.zeros(n, bool)
        changes["shortcuts"] = 0
        for visit, wait in zip(changes["visits"], changes["latency"], strict=True):
            start = scores["visits"][visit-1]["start"]
            first_two[start:start+2] = True
            if wait and short[start+wait-1]:
                changes["shortcuts"] += 1

        wrong = timeline["right"][i] != future_n
        following = np.zeros(n, bool)
        for size, group in late["bursts"].items():
            starts = np.asarray(group["starts"], dtype=np.int64)[:, None]
            flags = wrong[starts + np.arange(int(size))]
            group["cue_wrong"] = int(flags.sum())
            group["cue_both_wrong"] = int(flags[:, :2].all(1).sum())
            following[starts + int(size) + np.arange(8)] = True

        use = np.arange(n) >= late["start"]
        masks = dict(rn=r | future_n, R=r, N=future_n, noise=noise, changes=first_two,
                     following=following)
        late["cue"] = {name: cue_counts(wrong, mask & use) for name, mask in masks.items()}
        print(arm, "late cue errors", late["cue"]["rn"], "shortcuts on real changes",
              changes["shortcuts"], "mean frames", changes["mean_frames"], flush=True)


def tables(out, cache):
    return B.tables(out, cache, policies={arm: 4 for arm in ARMS}, decide=decision, extra=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache"):
        parser.add_argument("--"+key, type=Path, required=True)
    tables(**vars(parser.parse_args()))
