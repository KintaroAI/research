"""Task 00330. Train once the writer agrees across a whole window of choices."""
import argparse
from pathlib import Path

import numpy as np
import torch

import ongoing_train as O
from priming_audit import require
from selective_train import matched

ARMS = ("Steady","Matched")


def steady(chosen):
    """One pass. At the opening every proposal so far must agree."""
    require(chosen.ndim==1 and len(chosen)>0 and chosen.dtype==np.uint8 and
            (chosen<3).all(),"Invalid writers")
    keep = np.empty(len(chosen),bool)
    previous = chosen[0]
    remaining = 0
    for i,slot in enumerate(chosen):
        if slot!=previous:
            remaining = 31
        previous = slot
        keep[i] = remaining==0
        if remaining:
            remaining -= 1
    return keep


def prepare(prior,parent,control,arm):
    require(arm in ARMS,"Unknown rule")
    records = O.selection(prior,parent,"Provisional")
    with np.load(control/"Provisional"/"selection.npz") as f:
        require(set(f)==set(records),"Missing assignments")
        for k,v in records.items():
            np.testing.assert_array_equal(f[k],v,strict=True)
    keep = steady(records["chosen"])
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
