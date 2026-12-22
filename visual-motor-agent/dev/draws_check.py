"""Task 00291. Reconstruct the possible mistakes from separated changes and bursts.

This audit is specific to these recordings. It has access to the underlying rule
and is never used to decide which path to take.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from band_data import kinds
from hidden_data import order
from priming_audit import require


def bits(labels,test,seed):
    rng = np.random.default_rng([291,seed,1+int(test)])
    probability = np.select([labels == "R",labels == "N"],[.25,.75],default=.5)
    right = rng.random(len(labels)) < probability
    # Account for the two rows of random background pixels per strip.
    rng.integers(22,30,(len(labels),128),dtype=np.uint8)
    idx = np.flatnonzero(np.isin(labels,("R","N")) &
                         (np.arange(len(labels)) >= (0 if test else 6000)))
    shuffled = right.copy()
    shuffled[idx] = rng.permutation(right[idx])
    return right,shuffled


def mistakes(correct_cue,changes,starts,ends,wins):
    """A real change costs the waiting period. A false switch costs the rest
    of the burst plus the waiting period after feedback returns to normal.
    """
    wrong = np.zeros(len(correct_cue),bool)

    def delay(at):
        support = correct_cue[at[:,None]+np.arange(wins)].all(1)
        return np.where(support,wins,4)

    waits = delay(changes)
    for i in range(4):
        wrong[changes[waits>i]+i] = True
    fooled = ((ends-starts >= wins) &
              (~correct_cue[starts[:,None]+np.arange(wins)]).all(1))
    for a,b,d in zip(starts[fooled],ends[fooled],delay(ends[fooled]),strict=True):
        wrong[a+wins:b+d] = True
    return wrong,int(fooled.sum())


def check(out,reference):
    rows = json.loads((out/"draws.json").read_text())
    require([r["seed"] for r in rows] == list(range(1,513)),"Missing paired trials")
    flips = json.loads((out/"manifest.json").read_text())["flips"]
    with np.load(out/"live_inputs.npz") as live, np.load(out/"open_inputs.npz") as test:
        inputs = dict(live=dict(live),clean=dict(test),bursts=dict(test))
    with np.load(reference/"timeline.npz") as timeline, np.load(reference/"routes.npz") as routes:
        fixed = dict(live=timeline["route"][0],clean=routes["Four_63000"],
                     bursts=routes["FourNoisy_63000"])
    threshold = float(inputs["live"]["threshold"])
    with np.load(out/"paths.npz") as paths:
        for key,data in inputs.items():
            opened = key != "live"
            labels = kinds(opened)
            ids = order() if opened else np.arange(6000,len(labels))
            ids = ids[np.isin(labels[ids],("R","N"))]
            truth = labels[ids] == "N"
            altered = np.zeros(len(labels),bool)
            if key != "clean":
                altered[flips["test" if opened else "train"]] = True
            shown = truth ^ altered[ids]
            suffix = "_bursts" if key == "bursts" else ""
            require(np.all(data["match"][ids] == 0) and
                    np.array_equal(data["frozen"+suffix][ids] > threshold,shown) and
                    np.array_equal(data["spare"+suffix][ids] <= threshold,shown),
                    "Feedback does not imply a unique low-error path")
            changes = np.flatnonzero(np.diff(truth,prepend=opened))
            edges = np.diff(altered[ids].astype(int),prepend=0,append=0)
            starts,ends = np.flatnonzero(edges == 1),np.flatnonzero(edges == -1)
            require((len(changes),len(starts)) == {"live":(11,130),"clean":(48,0),"bursts":(48,20)}[key]
                    and np.isin(ends-starts,[2,3]).all()
                    and (np.diff(np.sort(np.r_[changes,starts,len(ids)])) >= 8).all(),
                    "Expected isolated changes and bursts")
            all_paths = paths[key]
            fixed_ids = np.setdiff1d(np.arange(len(labels)),ids)
            require((all_paths[:,:,fixed_ids] == fixed[key][fixed_ids]).all(),"Unrelated route changed")
            duration = data["duration"][ids]
            hits = data["hits"][:,ids-(3328 if opened else 0)].sum(2)
            for i,row in enumerate(rows):
                right,shuffled = bits(labels,opened,row["seed"])
                require(row["preference"] is True,"Independent event audit assumes learned polarity")
                for j,(name,wins) in enumerate(zip(("Four","Two","Three","Shuffled"),(4,2,3,3),strict=True)):
                    cues = shuffled if name == "Shuffled" else right
                    wrong,false = mistakes(cues[ids] == truth,changes,starts,ends,wins)
                    spare = truth ^ wrong
                    require(np.array_equal(all_paths[i,j,ids],np.where(spare,0,-1)),"Wrong route history")
                    m = row[key][name]
                    errors = int((16-np.where(spare,hits[1],hits[0])).sum())
                    require((errors,false,wrong.sum(),duration[wrong].sum()) ==
                            (m["errors"],m["false"],m["wrong"],m["wrong_frames"]),
                            "Route cost mismatch")
            print(key,all_paths.size,"decisions matched",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","reference"):
        p.add_argument("--"+k,type=Path,required=True)
    check(**vars(p.parse_args()))
