"""Task 00371. Shuffle entire eight-frame intervals, leaving internal order intact."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare,verify
from scramble_inputs import LENGTH

SEED = 371
ORDERED = "1c223701362e84c7c90dd08bee34de13b3a7706a1ff079406742b3dd83a2ae30"


def permute(n,period,seed):
    order = np.arange(n,dtype=np.int64).reshape(-1,period)
    return np.random.default_rng(seed).permutation(order,axis=0).ravel()


def generate(out,vision,discs,scramble,workers):
    original = np.load(verify(scramble/"Ordered/frames.npy",ORDERED),mmap_mode="r")
    order = permute(LENGTH,8,SEED)
    movie = np.concatenate((original[:31],original[31+order]))
    folder = out/"Chunks"
    folder.mkdir(parents=True)
    prepare(folder,vision,discs,min(workers,(LENGTH+28+383)//384),movie,dict(order=order),LENGTH)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs","scramble"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate(**vars(p.parse_args()))
