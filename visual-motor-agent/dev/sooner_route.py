"""Task 00377. Repeat vm360 with factor one on peak motion."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from arrivals_route import R,advance,opening,save
from recover_inputs import END,TICKS
from recover_route import BREAKOUT_KEYS,EXTRA,KEYS,read_pair,screen,verify

SOURCE = {
    "frames.npy":"303fbb799ed08a42fbb034d843cd638362e45ef4b660fcf3c7fd09d346ef895b",
    "clips.npy":"4630a07f276607daab119f1969a45a81d25907d6f71c8e6ee44c653f2539e296",
    "loss.npy":"a4f19a32f1535a8b155645280d3451fc57daebbb8603da326182b4c6acf750d6",
    "stream.npz":"0ca6571925b4c3c95dc1a5d06275e68238f4f724740f976d38afe69f2e13e72d",
}


def route(out,fresh,cal,veto,parent,recover):
    out.mkdir(parents=True,exist_ok=True)
    for name,digest in SOURCE.items():
        shutil.copyfile(verify(recover/name,digest),out/name)
    movie,clips,loss = (np.load(out/(k+".npy"),mmap_mode="r") for k in ("frames","clips","loss"))
    flags = loss[:END].sum(1)>R.threshold(cal)
    record = advance("Cede",clips,flags,opening(fresh),TICKS,movie[:END+31],factor=1)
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
    for k in ("out","fresh","cal","veto","parent","recover"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
