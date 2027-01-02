"""F633. No target metadata or counterfactual hits are used to place calls."""
from pathlib import Path
import sys
import numpy as np

from .audit import require, save
from .campaign import verify
from .model import digest
from .second import POLICIES, orders, schedule
from .second_gate import signed, traces


def run(trace,out,spec):
    require(verify(out,spec)["trace"]==signed(trace),"changed first searches")
    arrays = {}
    target = out/"permissions.npz"
    require(not target.exists(),"fresh output required")
    for placement,n,rows in traces(trace):
        sequences,coins = orders(len(rows))
        for a in ("Time","Near"):
            scores = np.array([r[a]["scores"] for r in rows],dtype=np.float64)
            rules = np.stack([schedule(scores,pi,coin) for pi,coin in zip(sequences,coins)])
            for j,method in enumerate(POLICIES):
                arrays[f"{placement}_{n}_{a}_{method}"] = rules[:,j]
        print(placement,n,len(rows),"requests per pass",flush=True)
    np.savez(target,**arrays)
    save(out/"selection.json",dict(sha256=digest(target),arrays=len(arrays)))


if __name__=="__main__":
    _,trace,out,spec = map(Path,sys.argv[1:])
    run(trace,out,spec)
