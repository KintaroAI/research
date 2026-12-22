"""Task 00359. Recompute the six-thousand-tick guard from observations only."""
import argparse
from pathlib import Path

import numpy as np

from guard_route import RR,R,advance,circuit_route,require,save

TICKS = (0,500,3000,6000)


def opening(nearby):
    frames = np.load(RR.verify(nearby/"frames.npy",RR.SOURCE["frames.npy"]),mmap_mode="r")
    clips = np.load(RR.verify(nearby/"clips.npy",RR.SOURCE["clips.npy"]),mmap_mode="r")
    loss = np.load(RR.verify(nearby/"loss.npy",RR.SOURCE["loss.npy"]))[:TICKS[-1]]
    require(loss.shape==(TICKS[-1],2) and np.isfinite(loss).all(),"Invalid observations")
    return frames[:TICKS[-1]+31],clips,loss


def compatibility(data):
    """The incoming three-specialist bank has already released its base slot."""
    n = len(data["writes"])
    require(data["writes"].max()<=3,"Unknown specialist")
    return dict(data,**{k:np.zeros(n,bool) for k in ("cede","requests","held")})


def run(out,nearby,relative,cal,parent):
    frames,clips,loss = opening(nearby)
    out.mkdir(exist_ok=True,parents=True)
    np.save(out/"frames.npy",frames)
    data = advance(clips,loss.sum(1)>R.threshold(cal),circuit_route.opening(relative),TICKS,(0,1,2))
    with np.load(RR.verify(parent/"keys.npz",RR.KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,w in (("letter_keys.npy",RR.EXTRA,"E"),("breakout_keys.npy",RR.BREAKOUT_KEYS,"Breakout"),
                          ("nearby_keys.npy",RR.NEAR,"F")):
        keys[w] = np.load(RR.verify(nearby/name,digest))
    RR.queries(data,keys)
    (out/"Cede").mkdir()
    save(out/"Cede/selection.npz",compatibility(data))
    print("Updated",np.bincount(data["writes"]),"promotions",data["promoted"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","nearby","relative","cal","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
