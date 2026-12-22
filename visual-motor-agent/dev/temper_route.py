"""Task 00360. Read only the scheduled prefix of the verified Replace recording."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from priming_audit import require
from resident_inputs import SAVES
from stream_live import save

SELECTION = "29062c9f91d73a078013f000b08d6ac621a83786ac33d73259bd4f0491094c6d"


def prefix(data,end):
    ticks = data["ticks"]
    np.testing.assert_array_equal(ticks,SAVES)
    require(end in (6000,48000),"Unknown horizon")
    n = int((ticks<=end).sum())
    partial = {}
    for k,v in data.items():
        if v.ndim==0:
            partial[k] = v
        elif len(v)==len(ticks):
            partial[k] = v[:n]
        else:
            require(len(v)==ticks[-1],"Unexpected time axis")
            partial[k] = v[:end]
    return partial


def route(out,resident,end):
    folder = out/"Replace"
    folder.mkdir(parents=True)
    with np.load(verify(resident/"Replace/selection.npz",SELECTION)) as f:
        partial = prefix(f,end)
    save(folder/"selection.npz",partial)
    print("Writes",np.bincount(partial["writes"],minlength=5))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","resident"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--end",type=int,choices=(6000,48000),required=True)
    route(**vars(p.parse_args()))
