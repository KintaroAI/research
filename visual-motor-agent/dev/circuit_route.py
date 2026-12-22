"""Task 00353. Continue a filled bank through all five worlds."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from absence_inputs import KEYS,verify
from cede_route import EXTRA,BREAKOUT_KEYS
from circuit_inputs import SAVES
from priming_audit import require
from relative_route import advance,read_pair
from stream_live import save
import veto_route as R

PARENT = "041212cd354fa352e19468e790ecbcd75f2f3c99a9fe27855f2b285a3c3df808"


def opening(relative):
    with np.load(verify(relative/"Cede/selection.npz",PARENT)) as f:
        return (*(f[k][-1].copy() for k in ("sums","counts","high","mapping")),f["chosen"][-31:])


def route(out,relative,parent,cal,end):
    clips = np.load(out/"clips.npy",mmap_mode="r")
    loss = np.load(out/"loss.npy")[:end]
    require(loss.shape==(end,2) and np.isfinite(loss).all(),"Incomplete reference observations")
    flags = loss.sum(1)>R.threshold(cal)
    ticks = [t for t in SAVES if t<=end]
    data = advance("Cede",clips,flags,opening(relative),ticks)
    require(not data["cede"].any(),"Unexpected second release")
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for name,digest,world in (("letter_keys.npy",EXTRA,"E"),("breakout_keys.npy",BREAKOUT_KEYS,"Breakout")):
        shutil.copyfile(verify(relative/name,digest),out/name)
        keys[world] = np.load(out/name)
    for w,q in keys.items():
        states = (data[k] for k in ("sums","counts","high","mapping"))
        pairs = [read_pair(*v,q) for v in zip(*states,strict=True)]
        data[w+"_route"],data["original_"+w+"_route"] = np.stack(pairs,axis=1)
    (out/"Cede").mkdir()
    save(out/"Cede/selection.npz",data)
    print("Rescued",data["rescued"].sum(),"writes",np.bincount(data["writes"],minlength=4))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","relative","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
