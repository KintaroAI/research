"""Task 00333. A fourth rule on the same boards and display schedule as D."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import boards, prepare, verify
import cross_data
from priming_audit import require
import tempo_inputs

SEED = 333
BLOCKS, PERIOD = 96, 500
LENGTH = BLOCKS*PERIOD
SAVES = (0, 500, 3000, 6000, 12000, 24000, 28000, 32000, 36000, 40000, 44000, LENGTH)
CHECKPOINTS = tuple(sorted((*SAVES,1000)))
FRAMES = "8ada05fb76e1670e40bd7d3633d01df90f759237a2e4c6eb074cd2de1286e268"
CHECKPOINT = "f19a0011864435590ed94dd11a84341f3dd73da2fbc1d4a0ff2446377194abd3"
SELECTION = "5aea5b1383a09fe4f25e3a8a4351a25894510d8d459511e85ad9dcce54c46df9"


def cycle():
    rng = np.random.default_rng(SEED)
    while True:
        order = rng.permutation(16).astype(np.uint8)
        if (np.roll(order,-1) != cross_data.substitute(order,1)).all():
            return order


CYCLE = cycle()
RANK = np.argsort(CYCLE)


def substitute(ids,turns):
    return CYCLE[(RANK[ids]+turns)%16]


def exam():
    ref = cross_data.exam("D")
    page = ref["history"][0,:,-1]
    turns = (np.arange(7)[:,None]+np.arange(-23,9))//7
    sequence = substitute(page[None,:,None],turns[:,None,:,None])
    require((sequence[:,:,30]!=ref["future"][:,:,6]).all(), "Matching D and E answers")
    return dict(history=sequence[:,:,:24].copy(),future=sequence[:,:,24:].copy(),
                recordings=ref["recordings"])


def pages(first):
    """Check all displayed E pages against prior boards and the open probes."""
    turns = np.arange(16)[None,:,None]
    orbit = substitute(first[:,None],turns)
    tempo_inputs.validate(np.concatenate([tempo_inputs.sample_boards(),boards(321,16),
                                          boards(324,16),boards(332,80),orbit.reshape(-1,16)]))
    held = substitute(exam()["history"][0,:,-1][:,None],turns)
    distinct = {bytes(x) for x in np.concatenate([orbit,held]).reshape(-1,16)}
    require(len(distinct)==16*(len(first)+len(held)),"Overlapping E boards")
    return orbit


def continuation(start):
    old = np.load(verify(start/"frames.npy",FRAMES),mmap_mode="r")
    require(old.shape==(240031,64,64) and old.dtype==np.uint8,"Bad vm-00317 history")
    frames = np.empty((LENGTH+31,64,64),np.uint8)
    frames[:31] = old[-31:]
    first = boards(SEED,BLOCKS)
    phase = np.array([np.random.default_rng([SEED,i,1]).integers(7)
                      for i in range(BLOCKS)],np.uint8)
    for i,orbit in enumerate(pages(first)):
        turns = (np.arange(PERIOD)+int(phase[i]))//7
        a = 31+i*PERIOD
        frames[a:a+PERIOD] = cross_data.render(orbit)[turns%16]
    return frames,dict(boards=first,phase=phase)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","start"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=32)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True,exist_ok=True)
    prepare(args.out,args.vision,args.discs,args.workers,*continuation(args.start),LENGTH)
