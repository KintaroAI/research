"""Task 00329. Hold all assignments and readouts fixed. Withhold only updates."""
import argparse
from pathlib import Path

import numpy as np
import torch

import ongoing_train as O
from priming_audit import require

ARMS = ("Pure","Matched")


def pure(labels):
    require(labels.ndim==1 and len(labels)>=38 and (labels<3).all(),"Incorrect world trace")
    return np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)[6:]==0


def matched(chosen,keep,ends=O.CHECKPOINTS[1:]):
    """Shuffle eligibility within each writer and audit interval."""
    require(chosen.shape==keep.shape==(ends[-1]-37,) and (chosen<3).all()
            and keep.dtype==bool,"Wrong update mask")
    rng = np.random.default_rng(329)
    mask = np.ones_like(keep)
    start = 0
    for t in ends:
        end = t-37
        require(start<end,"Out-of-order checkpoint")
        for k in range(3):
            idx = start+np.flatnonzero(chosen[start:end]==k)
            drop = int((~keep[idx]).sum())
            mask[rng.choice(idx,size=drop,replace=False)] = False
        start = end
    return mask


def prepare(prior,parent,control,arm):
    require(arm in ARMS,"Unknown selection")
    records = O.selection(prior,parent,"Provisional")
    with np.load(control/"Provisional"/"selection.npz") as f:
        require(set(f)==set(records),"Missing assignments")
        for k,v in records.items():
            np.testing.assert_array_equal(f[k],v,strict=True)
    with np.load(prior/"stream.npz") as f:
        keep = pure(f["labels"])
    if arm=="Matched":
        keep = matched(records["chosen"],keep)
    return records,keep


def run(out,arm,vision,discs,rates,prior,parent,control):
    records,keep = prepare(prior,parent,control,arm)
    O.train(out,arm,vision,discs,rates,prior,parent,records=records,keep=keep)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","rates","prior","parent","control"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(p.parse_args()))
