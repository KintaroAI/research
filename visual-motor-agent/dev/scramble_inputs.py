"""Task 00370. Alter only the temporal order of the arriving images."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare,verify
from priming_audit import require

SEED,LENGTH = 370,4096
FRAMES = "c309327726bf239f6eed023cf9065367aa253076739d96f87018bd04d104a314"


def trials(source):
    require(source.dtype==np.uint8 and len(source)>=31+LENGTH,"Incomplete source")
    for arm,order in (("Ordered",np.arange(LENGTH)),("Random",np.random.default_rng(SEED).permutation(LENGTH))):
        yield arm, np.concatenate((source[:31],source[31+order])), dict(order=order.astype(np.int64))


def generate(out,vision,discs,cede,workers):
    movie = np.load(verify(cede/"frames.npy",FRAMES),mmap_mode="r")
    for arm,frames,stream in trials(movie):
        (out/arm).mkdir(parents=True)
        prepare(out/arm,vision,discs,min(workers,(LENGTH+28+383)//384),frames,stream,LENGTH)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs","cede"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate(**vars(p.parse_args()))
