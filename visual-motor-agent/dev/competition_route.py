"""Task 00333. Continue the same three committed slots through a fourth world."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from absence_inputs import CAL, KEYS, verify
from absence_route import advance
import competition_inputs as I
from cross_data import render
from keys_model import chunks
from priming_audit import require
import shared_vision
from spread_inputs import feature
from spread_run import read
from stream_live import save
from suffix_model import WORLDS


@torch.inference_mode()
def keys(vision,frames):
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    return np.concatenate([feature(codec.codes(b).numpy()) for b in chunks(frames)])


def route(out,vision,start,parent,cal,*,world="E",visible=None):
    threshold = json.loads(verify(cal/"bounds.json",CAL).read_text())["thresholds"]["Maximum"]
    clips = np.load(out/"clips.npy",mmap_mode="r")
    loss = np.load(out/"loss.npy")
    require(loss.shape==(I.LENGTH,2) and np.isfinite(loss).all() and (loss>=0).all()
            and clips.shape==(I.LENGTH+28,64,4,4),"Invalid frozen observations")
    flags = loss.sum(axis=1)>threshold
    with np.load(verify(start/"Steady/selection.npz",I.SELECTION)) as old:
        result = advance(clips,flags,old["sums"][-1].copy(),old["counts"][-1].copy(),
                         old["high"][-1].copy(),int(old["chosen"][-1]),I.SAVES)
        np.testing.assert_array_equal(result["counts"].sum(1)-old["counts"][-1].sum(),I.SAVES)
        # Read-only probes. No test histories enter the stream of proposals.
        with np.load(verify(parent/"keys.npz",KEYS)) as cases:
            for w in WORLDS:
                result[w+"_route"] = read(result["sums"],cases[w])
                np.testing.assert_array_equal(result[w+"_route"][0],old[w+"_route"][-1],strict=True)
    if visible is None:
        require(world=="E","Missing fourth-world histories")
        frames = render(I.exam()["history"].reshape(-1,24,16))
    else:
        frames = visible()
    result[world+"_route"] = read(result["sums"],keys(vision,frames))
    save(out/"routing.npz",result)
    print("Writer counts",np.bincount(result["chosen"],minlength=3),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","start","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
