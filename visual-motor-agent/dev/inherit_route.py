"""Task 00357. Give all initialization arms identical inputs and writer choices."""
import argparse
from pathlib import Path
import shutil

import numpy as np

import repack_route as RR

ARMS = ("Full","Values","Base")
TICKS = (0,44,64,100,150,250,500,1000,3000,6000)


def route(out,relative,nearby,parent,cal,arms):
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in RR.SOURCE.items():
        shutil.copyfile(RR.verify(nearby/name,digest),out/name)
    clips = np.load(out/"clips.npy",mmap_mode="r")
    flags = np.load(out/"loss.npy")[:TICKS[-1]].sum(1)>RR.R.threshold(cal)
    data = RR.advance(clips,flags,RR.opening(relative),TICKS)
    with np.load(RR.verify(parent/"keys.npz",RR.KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,world in (("letter_keys.npy",RR.EXTRA,"E"),("breakout_keys.npy",RR.BREAKOUT_KEYS,"Breakout"),
                              ("nearby_keys.npy",RR.NEAR,"F")):
        shutil.copyfile(RR.verify(nearby/name,digest),out/name)
        keys[world] = np.load(out/name)
    RR.queries(data,keys)
    for a in arms:
        (out/a).mkdir()
        RR.save(out/a/"selection.npz",data)
    print("Split",np.flatnonzero(data["split"])+1,"parent",data["parent"],
          "writes",np.bincount(data["writes"],minlength=5))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    route(**vars(p.parse_args()))
