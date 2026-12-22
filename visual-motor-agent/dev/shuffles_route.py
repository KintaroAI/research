"""Task 00365. Matched immediate and consistency-gated recruitment."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from decoy_route import RR,readouts
from cohere_route import advance
from shuffles_inputs import LENGTH,TICKS,ARMS


def decide(clips,loss,relative,threshold,keys,ticks,guarded):
    n = ticks[-1]
    RR.require(loss.shape==(n,2) and np.isfinite(loss).all(),"Invalid reference observations")
    policy = advance if guarded else RR.advance
    data = policy(clips[:n+28],loss.sum(1)>threshold,RR.opening(relative),ticks)
    RR.queries(data,keys)
    return data


def route(out,relative,nearby,parent,cal,arms):
    clips = np.load(out/"clips.npy",mmap_mode="r")
    loss = np.load(out/"loss.npy")[:LENGTH]
    threshold = RR.R.threshold(cal)
    keys,files = readouts(nearby,parent)
    for name,_,_ in files:
        shutil.copyfile(nearby/name,out/name)
    for a in arms:
        data = decide(clips,loss,relative,threshold,keys,TICKS,a=="Agreement")
        (out/a).mkdir()
        RR.save(out/a/"selection.npz",data)
        print(a,"split",np.flatnonzero(data["split"])+1,"parent",data["parent"],
              "writes",np.bincount(data["writes"],minlength=5),flush=True)
    clips = np.load(RR.verify(nearby/"clips.npy",RR.SOURCE["clips.npy"]),mmap_mode="r")
    loss = np.load(RR.verify(nearby/"loss.npy",RR.SOURCE["loss.npy"]))[:6000]
    clean = decide(clips,loss,relative,threshold,keys,(0,500,3000,6000),True)
    RR.save(out/"clean.npz",clean)
    print("Clean F, router only",np.flatnonzero(clean["split"])+1,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","nearby","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    route(**vars(p.parse_args()))
