"""Task 00362. Test the unchanged one-time allocation with a noisy prelude."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from decoy_inputs import LENGTH,TICKS
import repack_route as RR


def readouts(nearby,parent):
    with np.load(RR.verify(parent/"keys.npz",RR.KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    files = (("letter_keys.npy",RR.EXTRA,"E"),("breakout_keys.npy",RR.BREAKOUT_KEYS,"Breakout"),
             ("nearby_keys.npy",RR.NEAR,"F"))
    for name,digest,w in files:
        keys[w] = np.load(RR.verify(nearby/name,digest))
    return keys,files


def route(out,relative,nearby,parent,cal):
    clips = np.load(out/"clips.npy",mmap_mode="r")[:LENGTH+28]
    loss = np.load(out/"loss.npy")[:LENGTH]
    RR.require(loss.shape==(LENGTH,2) and np.isfinite(loss).all(),"Invalid observations")
    data = RR.advance(clips,loss.sum(1)>RR.R.threshold(cal),RR.opening(relative),TICKS)
    keys,files = readouts(nearby,parent)
    for name,_,_ in files:
        shutil.copyfile(nearby/name,out/name)
    RR.queries(data,keys)
    (out/"Cede").mkdir()
    RR.save(out/"Cede/selection.npz",data)
    print("Allocation",np.flatnonzero(data["split"])+1,"parent",data["parent"],
          "updates",np.bincount(data["writes"],minlength=5))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
