"""Task 00318. Evaluate private views using held-out evidence and no future marks."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval as base
from consensus_inputs import ARMS,load
from priming_audit import require
from trace_train import original
from transition_eval import candidates


def evaluate(out,arm,ticks,only,vision,discs,workers):
    saves,records = load(out,arm)
    if ticks is None:
        ticks = saves
    require(set(ticks)<=set(saves) and len(ticks)==len(set(ticks)),"Unknown or repeated reading")
    folder = out/arm
    if only=="eval":
        state,_ = original(discs,960000)
        weights = state["weights"].numpy()
        base.evaluate(folder,vision,ticks,3,lambda *args:candidates(weights,*args))
    else:
        with np.load(folder/"selection.npz") as f:
            for k,v in records.items():
                np.testing.assert_array_equal(f[k],v,strict=True)
        routes = {t:{w:records[w+"_route"][saves.index(t)] for w in base.WORLDS} for t in ticks}
        base.score(folder,ticks,3,workers,routes)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--vision",type=Path)
    p.add_argument("--discs",type=Path)
    p.add_argument("--ticks",type=int,nargs="+")
    p.add_argument("--only",choices=("eval","score"),required=True)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if args.only=="eval" and (args.vision is None or args.discs is None):
        p.error("Evaluation requires --vision and --discs")
    evaluate(**vars(args))
