"""Task 00373. Use the largest one-step jump in the last 24 observations."""
import argparse
from pathlib import Path

import numpy as np

from smooth_route import NAMES,R,TICKS,advance,opening,require,save


def peak(window):
    require(len(window)==32 and window.dtype==np.uint8,"Need 32 observed frames")
    x = window.astype(np.int16)
    one = np.abs(x[8:]-x[7:-1]).mean(axis=(1,2))
    return one.max(),np.abs(x[8:]-x[:-8]).mean()


def route(out,fresh,cal,scramble,smooth,measure=peak):
    for name in NAMES:
        source = (smooth if name=="Chunks" else scramble)/name
        folder = out/name
        folder.mkdir(parents=True)
        clips = np.load(source/"clips.npy",mmap_mode="r")
        flags = np.load(source/"loss.npy").sum(1)>R.threshold(cal)
        frames = np.load(source/"frames.npy",mmap_mode="r")
        record = advance("Cede",clips,flags,opening(fresh),list(TICKS),frames,measure)
        save(folder/"selection.npz",record)
        print(name,"Release",np.flatnonzero(record["cede"])+1,"rejected",record["rejected"].sum())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","fresh","cal","scramble","smooth"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
