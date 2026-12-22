"""Task 00370. Exercise the unmodified vm353 policy without updating weights."""
import argparse
from pathlib import Path

import numpy as np

from isolate_route import R,advance,opening,save
from scramble_inputs import LENGTH

TICKS = (0,500,3000,LENGTH)


def route(out,fresh,cal):
    for name in ("Ordered","Random"):
        folder = out/name
        clips = np.load(folder/"clips.npy",mmap_mode="r")
        flags = np.load(folder/"loss.npy").sum(1)>R.threshold(cal)
        record = advance("Cede",clips,flags,opening(fresh),list(TICKS))
        save(folder/"selection.npz",record)
        print(name,"Release",np.flatnonzero(record["cede"])+1,
              "proposals",np.bincount(record["writes"],minlength=4))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","fresh","cal"):
        p.add_argument("--"+key,type=Path,required=True)
    route(**vars(p.parse_args()))
