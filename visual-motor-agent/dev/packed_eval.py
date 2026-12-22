"""Task 00310. Build each candidate from one frozen base and its packed coordinates."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval
from assignment_train import PRIOR
from packed_train import ARMS, SAVES
from priming_audit import require
from trace_train import original
from vectors_eval import reconstruct
import writer_eval


def candidates(base,folder,tick,n,width):
    with np.load(folder/f"{tick}.npz") as f:
        values,indices,steps = f["values"],f["indices"],f["steps"]
    require(n==3 and width==len(base) and values.shape==(3,15808),"Wrong dimensions")
    require(steps.shape==(3,) and steps.dtype==np.int64 and (steps>=PRIOR).all() and
            ((steps-PRIOR)%469==0).all() and (steps-PRIOR).sum()==469*(tick//500),"Wrong clocks")
    return np.stack([reconstruct(base,indices,v) for v in values])


def evaluate(out,arm,ticks,only,vision,discs,workers):
    if only=="score":
        return writer_eval.evaluate(out,arm,ticks,only,vision,workers)
    state,_ = original(discs,960000)
    base = state["weights"].numpy()
    assignment_eval.evaluate(out/arm,vision,ticks,3,lambda *args:candidates(base,*args))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--vision",type=Path)
    p.add_argument("--discs",type=Path)
    p.add_argument("--ticks",type=int,choices=SAVES,nargs="+",default=SAVES)
    p.add_argument("--only",choices=("eval","score"),required=True)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if args.only=="eval" and (args.vision is None or args.discs is None):
        p.error("Evaluation requires --vision and --discs")
    if len(set(args.ticks))!=len(args.ticks) or args.workers<1:
        p.error("Require unique ticks and a positive worker count")
    evaluate(**vars(args))
