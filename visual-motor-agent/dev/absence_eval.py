"""Task 00332. Evaluate independent open histories with no changes to learner state."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval as base
from absence_train import ARMS, SAVES
from priming_audit import require
from trace_train import original
from transition_eval import candidates


def evaluate(out,arm,only,vision,discs,workers,ticks):
    folder = out/arm
    require(len(set(ticks))==len(ticks) and all(t in SAVES for t in ticks),"Invalid checkpoints")
    if only=="score":
        with np.load(folder/"selection.npz") as f:
            selections = {w:f[w+"_route"] for w in base.WORLDS}
        keys = {t:{w:v[SAVES.index(t)] for w,v in selections.items()} for t in ticks}
        base.score(folder,ticks,3,workers,keys)
    else:
        state,_ = original(discs,960000)
        weights = state["weights"].numpy()
        base.evaluate(folder,vision,ticks,3,lambda *args:candidates(weights,*args))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--only",choices=("eval","score"),required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--ticks",type=int,choices=SAVES,nargs="+",default=SAVES)
    evaluate(**vars(p.parse_args()))
