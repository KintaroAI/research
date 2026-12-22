"""Task 00325. Read an evolving committed key, plus suffix and individual controls."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval as base
from ongoing_train import ARMS,SAVES
from trace_train import original
from transition_eval import candidates


def evaluate(out,arm,only,vision,discs,workers):
    folder = out/arm
    if only=="score":
        with np.load(folder/"selection.npz") as f:
            selections = {w:f[w+"_route"] for w in base.WORLDS}
        base.score(folder,SAVES,3,workers,{t:{w:x[j] for w,x in selections.items()}
                                         for j,t in enumerate(SAVES)})
    else:
        state,_ = original(discs,960000)
        weights = state["weights"].numpy()
        base.evaluate(folder,vision,SAVES,3,lambda *args:candidates(weights,*args))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--only",required=True,choices=("eval","score"))
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--arm",choices=ARMS,required=True)
    evaluate(**vars(p.parse_args()))
