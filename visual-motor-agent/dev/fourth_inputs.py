"""Task 00334. Continue the learned three-world state on the existing watched court."""
import argparse
from pathlib import Path

import numpy as np
import torch

from absence_inputs import prepare, verify
import cadence_tape as tapes
from competition_inputs import CHECKPOINT, CHECKPOINTS, FRAMES, LENGTH, SAVES, SELECTION
from priming_audit import require

SEED = 334


def court(length):
    config = tapes.make_config(tapes.environments()["court"],auto_reset=True)
    world = tapes.make_world(1,config,seed=SEED)
    frames = np.empty((length,64,64),np.uint8)
    success = np.zeros(length,bool)
    action = np.zeros((1,3))
    frames[0] = world.observe()["image"][0,...,0]
    for t in range(1,length):
        observation,_,_,info = world.step(action)
        frames[t] = observation["image"][0,...,0]
        success[t] = info["success"][0]
    return frames,success


def continuation(start):
    old = np.load(verify(start/"frames.npy",FRAMES),mmap_mode="r")
    require(old.shape==(240031,64,64) and old.dtype==np.uint8,"Bad vm-00317 history")
    frames,success = court(LENGTH)
    return np.concatenate([old[-31:],frames]),dict(success=success)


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
