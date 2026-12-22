"""Task 00376. Pack 16 independent arrivals for shared frozen inference."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare,verify
from relative_route import SOURCE

START,PAIRS,WIDTH,STRIDE,SEED = 10096,8,4096,4160,376


def orders():
    rng = np.random.default_rng(SEED)
    order = []
    for i in range(PAIRS):
        raw = START+WIDTH*i+np.arange(WIDTH,dtype=np.int64)
        scrambled = raw.reshape(-1,8)[rng.permutation(WIDTH//8)].reshape(-1)
        order.extend([raw,scrambled])
    return np.stack(order)


def packed(source,order):
    frames = np.empty((len(order)*STRIDE+31,*source.shape[1:]),np.uint8)
    for i,index in enumerate(order):
        a = i*STRIDE
        frames[a:a+31] = source[:31]
        frames[a+31:a+31+WIDTH] = source[31+index]
        frames[a+31+WIDTH:a+STRIDE] = source[31+index[-1]]
    frames[-31:] = frames[-32]
    return frames


def generate(out,vision,discs,cede,workers):
    order = orders()
    source = np.load(verify(cede/"frames.npy",SOURCE["frames.npy"]),mmap_mode="r")
    out.mkdir(parents=True,exist_ok=True)
    prepare(out,vision,discs,workers,packed(source,order),dict(order=order),len(order)*STRIDE)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","cede"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=24)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate(**vars(p.parse_args()))
