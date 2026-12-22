"""Task 00375. Follow shuffled groups by the next chronological frames, exactly once."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare,verify
from priming_audit import require
from relative_route import SOURCE

JOIN,END,PAD = 4096,10096,16
TICKS = (0,500,3000,JOIN,4596,6000,7096,END)
ORDER = "1520b32e9ce2ff45014cb9e35683e6ad278e4cfc5680ca25057dd51e9a49f050"


def assemble(source,success,first):
    require(first.shape==(JOIN,) and first.dtype==np.int64,"Bad arrival order")
    order = np.r_[first,np.arange(JOIN,END)]
    np.testing.assert_array_equal(np.sort(order),np.arange(END))
    movie = np.concatenate((source[:31],source[31+order]))
    return np.concatenate((movie,np.repeat(movie[-1:],PAD,axis=0))),dict(order=order,success=success[order])


def generate(out,vision,discs,cede,smooth,workers):
    source = np.load(verify(cede/"frames.npy",SOURCE["frames.npy"]),mmap_mode="r")
    with np.load(verify(cede/"stream.npz",SOURCE["stream.npz"])) as s, \
         np.load(verify(smooth/"Chunks/stream.npz",ORDER)) as p:
        movie,record = assemble(source,s["success"],p["order"])
    out.mkdir(parents=True,exist_ok=True)
    prepare(out,vision,discs,min(workers,26),movie,record,END+PAD)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","cede","smooth"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=16)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate(**vars(p.parse_args()))
