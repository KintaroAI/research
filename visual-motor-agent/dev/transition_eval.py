"""Task 00312. Evaluate the three evolving views with the same mature keys."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval
from priming_audit import require
from trace_train import original
from transition_inputs import ARMS, SAVES
from vectors_eval import reconstruct


def candidates(base,folder,tick,n,width):
    with np.load(folder/f"{tick}.npz") as f:
        values,indices,steps = f["values"],f["indices"],f["steps"]
    require(n==3 and width==len(base) and values.shape==(3,15808) and steps.shape==(3,),"Wrong dimensions")
    return np.stack([reconstruct(base,indices,v) for v in values])


def evaluate(out,arm,only,vision,discs,full,workers):
    folder = out/arm
    if only=="score":
        with np.load(full/"Guard"/"selection.npz") as f:
            selection = {w:f[w+"_route"][-1] for w in assignment_eval.WORLDS}
        assignment_eval.score(folder,SAVES,3,workers,{t:selection for t in SAVES})
    else:
        state,_ = original(discs,960000)
        base = state["weights"].numpy()
        assignment_eval.evaluate(folder,vision,SAVES,3,lambda *args:candidates(base,*args))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","full"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--only",choices=("eval","score"),required=True)
    p.add_argument("--workers",type=int,default=1)
    evaluate(**vars(p.parse_args()))
