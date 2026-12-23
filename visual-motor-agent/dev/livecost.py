"""Task 00404. Estimate every delivery cost including changes of world."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from fiveatlas import Source, STREAMS, require

SEEDS = {377:324, 381:321, 383:395}


def suppliers(scores, policy, pixels=False):
    """At feedback i, choose the supplier for i+1. No labels enter this function."""
    require(scores.dtype == np.float32 and scores.ndim == 3 and scores.shape[1:] == (5,2)
            and len(scores) and (scores >= 0).all(), "Invalid errors")
    require(policy in ("Quarter","Greedy"), "Unknown policy")
    costs = scores[:, :, 1] if pixels else scores.sum(axis=2)
    require(np.isfinite(costs).all(), "Non-finite cost")
    selected = costs.argmin(axis=1).astype(np.uint8)
    if policy == "Quarter":
        # The first comparison has no earlier decision, so it is unconditional.
        for i in range(1, len(selected)):
            best, previous = selected[i], selected[i-1]
            if float(costs[i,best]) >= .75*float(costs[i,previous]):
                selected[i] = previous
    active = np.zeros_like(selected)
    active[1:] = selected[:-1]
    return active, selected


def partition(labels):
    """Clip i contains frames 16i+1 through 16i+32, inclusive."""
    require(labels.ndim == 1 and len(labels) >= 32 and np.isin(labels, (0,1,2)).all(),
            "Invalid recording")
    clips = np.lib.stride_tricks.sliding_window_view(labels, 32)[::16]
    differences = clips[:, :-1] != clips[:, 1:]
    target = differences[:, 23:].any(axis=1)
    history = differences[:, :23].any(axis=1)
    return dict(all=np.ones(len(clips), bool), pure=~(target | history),
                context=history & ~target, target=target)


def measure(scores, original, pixels, masks):
    errors = scores[:, :, 1].astype(np.float64)
    i = np.arange(len(errors))
    actual, alternate, best = errors[i,original], errors[i,pixels], errors.min(axis=1)
    groups = {}
    for name, mask in masks.items():
        require(mask.any() and len(mask) == len(errors), "Missing clips")
        groups[name] = dict(count=int(mask.sum()), original=1000*actual[mask].mean(),
                            pixels=1000*alternate[mask].mean(), best=1000*best[mask].mean(),
                            changed=int(np.count_nonzero((original != pixels) & mask)))
    require(actual.sum() > 0, "No error to attribute")
    return groups, 100*actual[~masks["pure"]].sum()/actual.sum()


def collect(out, base):
    source = Source(base)
    records = []
    for n, seed in SEEDS.items():
        with np.load(BytesIO(source.read(*STREAMS[seed]))) as z:
            labels = z["labels"]
        require(len(labels) == 48000, "Wrong recording length")
        masks = partition(labels)
        for arm in ("Greedy","Quarter"):
            with np.load(BytesIO(source.read(n, f"{arm}/training.npz"))) as z:
                errors = z["scores"]
                original, writers = suppliers(errors, arm)
                np.testing.assert_array_equal(original, z["active"], strict=True)
                np.testing.assert_array_equal(writers, z["chosen"], strict=True)
                np.testing.assert_array_equal(writers, z["writes"][::16], strict=True)
            pixels, _ = suppliers(errors, arm, True)
            groups, share = measure(errors, original, pixels, masks)
            switches = [int(np.count_nonzero(np.diff(x))) for x in (original, pixels)]
            records.append(dict(n=n, seed=seed, arm=arm, groups=groups, mixed_share=share,
                                original=original.tolist(), pixels=pixels.tolist(), switches=switches))
    summary = dict(arms={}, records=records, inputs=source.inputs)
    (out/"summary.json").write_text(json.dumps(summary, indent=1, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect","check","media"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.out, args.base)
    elif args.stage == "check":
        from livecost_check import audit
        audit(args.out, args.base)
    else:
        from livecost_media import render
        render(args.out)
