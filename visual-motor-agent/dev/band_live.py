"""Tasks 00289 and 00290. Compare switching and letter errors with a second cue."""
import argparse
from functools import partial
import json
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


def shortcuts(match, route, after, streak, wins=2):
    """Inspect the pending wins at the previous encounter with the same visual key."""
    short = np.zeros(len(match), bool)
    for slot in np.unique(match[match >= 0]):
        ids = np.flatnonzero(match == slot)
        revised = route[ids] != after[ids]
        previous = np.r_[0, streak[ids[:-1]]]
        require(np.isin(previous[revised], [wins-1, 3]).all(), "Unexpected wins before switch")
        short[ids] = revised & (previous == wins-1)
    return short


def cue_counts(wrong, mask):
    count = int(mask.sum())
    errors = int(wrong[mask].sum())
    return dict(windows=count, wrong=errors, wrong_pct=100*errors/count if count else None)


def costs(late):
    """Recovery on eight clean examples is a subset of the full burst cost."""
    rn, changes = late["rn"], late["changes"]
    groups = list(late["bursts"].values())
    clean = [g["following"] for g in groups]
    result = {name: rn[name] for name in ("errors", "false_switches", "wrong_routes")}
    for unit, key in (("windows", "latency"), ("frames", "frames")):
        delays = changes[key]
        result["change_"+unit] = sum(delays) if None not in delays else None
    for where, rows in (("burst", groups), ("recovery", clean)):
        for unit, key in (("windows", "wrong_routes"), ("frames", "wrong_frames"),
                          ("errors", "errors")):
            result[where+"_"+unit] = sum(row[key] for row in rows)
    return result


def compare(scores, prior):
    """Use the archived two-win readout. A positive saving favors the new run."""
    old = {k: costs(prior["arms"][k]["late"]) for k in ARMS}
    new = {k: costs(scores["arms"][k]["late"]) for k in ARMS}
    require(old["Four"] == new["Four"], "Live control changed since vm-00274")

    def saved(base, current):
        return {k: v-current[k] if None not in (v, current[k]) else None for k, v in base.items()}

    comparison = {k: dict(two=old[k], three=new[k], saved_vs_two=saved(old[k], new[k]),
                          saved_vs_four=saved(new["Four"], new[k])) for k in ARMS}
    scores["comparison"] = comparison
    gains = comparison["Aligned"]
    prefer = all(gains["saved_vs_two"][k] > 0 for k in ("false_switches", "errors"))
    verdict = scores["decision"]
    verdict.update(prefer_three=prefer, adoption_candidate=verdict["adoption_candidate"] and prefer,
                   repeat=0 < gains["saved_vs_four"]["errors"] <= 16)
    print("Aligned savings vs Four", gains["saved_vs_four"], flush=True)


def extra(timeline, scores, cache, *, wins=2, prior=None):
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
        short = shortcuts(*(timeline[k][i] for k in ("match", "route", "after", "streak")), wins=wins)
        require(not short[:late["start"]].any() and (arm != "Four" or not short.any()),
                "Shortcut outside allowed period or policy")
        timeline["shortcut"][i] = short
        late["shortcuts"] = int(short.sum())

        changes = late["changes"]
        starts = [scores["visits"][visit-1]["start"] for visit in changes["visits"]]
        first = np.asarray(starts, dtype=np.int64)[:, None] + np.arange(wins)
        opening = np.zeros(n, bool)
        opening[first] = True
        changes["shortcuts"] = 0
        for start, wait in zip(starts, changes["latency"], strict=True):
            if wait and short[start+wait-1]:
                changes["shortcuts"] += 1

        wrong = timeline["right"][i] != future_n
        if wins == 3:
            changes["cue_support"] = int((~wrong[first]).all(1).sum())
        following = np.zeros(n, bool)
        for size, group in late["bursts"].items():
            starts = np.asarray(group["starts"], dtype=np.int64)[:, None]
            flags = wrong[starts + np.arange(int(size))]
            group["cue_wrong"] = int(flags.sum())
            group["cue_both_wrong"] = int(flags[:, :2].all(1).sum())
            if wins == 3:
                group["cue_all_wrong"] = int(flags.all(1).sum())
            following[starts + int(size) + np.arange(8)] = True

        use = np.arange(n) >= late["start"]
        masks = dict(rn=r | future_n, R=r, N=future_n, noise=noise, changes=opening,
                     following=following)
        late["cue"] = {name: cue_counts(wrong, mask & use) for name, mask in masks.items()}
        print(arm, "late cue errors", late["cue"]["rn"], "shortcuts on real changes",
              changes["shortcuts"], "mean frames", changes["mean_frames"], flush=True)
    if wins == 3:
        compare(scores, json.loads((prior/"visits.json").read_text()))


def tables(out, cache, wins=2, prior=None):
    require(wins in (2, 3) and (wins == 3) == (prior is not None),
            "Specify --prior with --wins 3 only")
    return B.tables(out, cache, policies={arm: 4 for arm in ARMS}, decide=decision,
                    extra=partial(extra, wins=wins, prior=prior))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--wins", type=int, choices=(2, 3), default=2)
    parser.add_argument("--prior", type=Path, help="Archived vm-00274 results for --wins 3")
    tables(**vars(parser.parse_args()))
