"""Task 00375. A continuous decision path with the two-block motion exception."""
import argparse
from pathlib import Path

import numpy as np

import buffer_check as B
from recover_inputs import END,JOIN,TICKS
from relative_route import BREAKOUT_KEYS,EXTRA,KEYS,read_pair,verify
from twice_route import BASE,R,advance,opening,require,save


def screen(record):
    stored = B.ledger(record["writes"],BASE)["status"]==B.STORED
    events = np.flatnonzero(record["cede"])
    require(len(events)==1 and events[0]>=JOIN+31,"No pure release")
    require(not stored[:JOIN+31].any(),"Would retain an unsafe update")
    block = int(events[0])-31
    require(block>=JOIN+31,"Release block includes mixed histories")
    print("Release",events[0]+1,"ordered tick",events[0]+1-JOIN,
          "retained",int(stored.sum()),flush=True)


def route(out,fresh,cal,veto,parent,twice):
    movie,clips,loss = (np.load(out/(k+".npy"),mmap_mode="r") for k in ("frames","clips","loss"))
    flags = loss[:END].sum(1)>R.threshold(cal)
    record = advance("Cede",clips,flags,opening(fresh),TICKS,movie[:END+31])
    with np.load(twice/"Chunks/selection.npz") as old:
        for k in ("chosen","writes","cede","agreement","near","far","armed"):
            np.testing.assert_array_equal(record[k][:JOIN],old[k],strict=True)
    screen(record)
    with np.load(verify(parent/"keys.npz",KEYS)) as f:
        keys = {w:f[w] for w in ("A","D","Discs")}
    for src,name,digest,world in ((fresh,"letter_keys.npy",EXTRA,"E"),(veto,"breakout_keys.npy",BREAKOUT_KEYS,"Breakout")):
        keys[world] = np.load(verify(src/name,digest))
    for w,q in keys.items():
        states = (record[k] for k in ("sums","counts","high","mapping"))
        pairs = [read_pair(*v,q) for v in zip(*states,strict=True)]
        record[w+"_route"],record["original_"+w+"_route"] = np.stack(pairs,axis=1)
    (out/"Cede").mkdir()
    save(out/"Cede/selection.npz",record)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","fresh","cal","veto","parent","twice"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
