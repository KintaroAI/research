"""Task 00308. Score key lookup and the observation-error diagnostic on identical predictions."""
import argparse
from pathlib import Path

import numpy as np

import assignment_eval as base
from suffix_model import WORLDS
from surprise_train import ARMS, SAVES


def evaluate(out,arm,ticks,only,vision,workers):
    folder = out/arm
    if only=="eval":
        base.evaluate(folder,vision,ticks,3)
    else:
        with np.load(folder/"selection.npz") as data:
            ids = {w:data[w+"_route"] for w in WORLDS}
        selection = {t:{w:ids[w][i] for w in WORLDS} for i,t in enumerate(SAVES)}
        base.score(folder,ticks,3,workers,selection)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--vision",type=Path)
    p.add_argument("--ticks",type=int,choices=SAVES,nargs="+",default=SAVES)
    p.add_argument("--only",choices=("eval","score"),required=True)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if args.only=="eval" and args.vision is None:
        p.error("Evaluation requires --vision")
    if len(set(args.ticks))!=len(args.ticks) or args.workers<1:
        p.error("Require unique ticks and a positive worker count")
    evaluate(**vars(args))
