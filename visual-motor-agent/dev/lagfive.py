"""Task 00405. Shift only the availability of the last eight-frame comparison."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from fiveatlas import Source, require
from livecost import suppliers


def timeline(errors, arm):
    # Clip i is issued after observing frame 24+8i, and gets feedback at 32+8i.
    # Feedback is processed before issuing the next clip, as in livefive.fit.
    immediate, decisions = suppliers(errors, arm)
    delayed = np.zeros_like(immediate)
    delayed[1:] = immediate[:-1]
    return immediate, delayed, decisions


def masks(labels):
    require(labels.ndim == 1 and len(labels) >= 32 and np.isin(labels, [0,1,2]).all(),
            "Bad recording")
    changes = np.r_[0, np.cumsum(labels[:-1] != labels[1:])]
    start = np.arange(0,len(labels)-31,8)
    end = start+31
    pure = changes[start] == changes[end]
    target = changes[end-8] != changes[end]
    return dict(all=np.ones(len(start),bool), pure=pure, context=~(pure|target), target=target)


def groups(pixels, immediate, delayed, windows, stride):
    rows = {}
    for key, mask in windows.items():
        ix = np.arange(0,len(pixels),stride)
        ix = ix[mask[ix]]
        require(len(ix), "Missing group")
        rows[key] = dict(count=len(ix), changed=int(np.count_nonzero(immediate[ix] != delayed[ix])),
                         immediate=1000*pixels[ix,immediate[ix]].mean(),
                         delayed=1000*pixels[ix,delayed[ix]].mean(),
                         best=1000*pixels[ix].min(axis=1).mean())
    return rows


def collect(out, base):
    source = Source(base)
    with np.load(BytesIO(source.read(309, "stream.npz"))) as z:
        labels = z["labels"]
    require(len(labels) == 48000, "Wrong number of frames")
    windows = masks(labels)
    rows = []
    for arm in ("Greedy","Quarter"):
        with np.load(BytesIO(source.read(385, f"{arm}/training.npz"))) as z:
            errors = z["scores"]
            require(errors.shape == (5997,5,2), "Not the eight-tick forecast clock")
            immediate, delayed, decisions = timeline(errors,arm)
            np.testing.assert_array_equal(immediate,z["active"],strict=True)
            np.testing.assert_array_equal(decisions,z["chosen"],strict=True)
            np.testing.assert_array_equal(decisions,z["writes"][::8],strict=True)
        costs = errors[:,:,1].astype(np.float64)
        rows.append(dict(arm=arm,immediate=immediate.tolist(),delayed=delayed.tolist(),
                         switches=[int(np.count_nonzero(np.diff(a))) for a in (immediate,delayed)],
                         full=groups(costs,immediate,delayed,windows,1),
                         shared=groups(costs,immediate,delayed,windows,2)))
    (out/"summary.json").write_text(json.dumps(dict(arms={},inputs=source.inputs,records=rows),
                                              indent=1,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect","check","media"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.out,args.base)
    elif args.stage == "check":
        from lagfive_check import audit
        audit(args.out,args.base)
    else:
        from lagfive_media import render
        render(args.out)
