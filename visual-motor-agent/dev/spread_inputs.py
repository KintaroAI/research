"""Task 00305. Extract episode keys from 24 frames without a teacher."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data as data
from keys_model import chunks, correlate
from priming_audit import require
import shared_vision
from stream_live import save
from suffix_model import WORLDS, visible

TAPE = "4f3973fcb146ad4e9467c3b5f69612f0db6e96633e5bc11588edf06e38a50433"
VISITS = (("D",0,192),("Discs",960,480),("A",1920,480),("D",192,480))


def feature(z):
    x = z.astype(np.float64).reshape(len(z),6,64,16).transpose(0,1,3,2)
    x -= x.mean((1,2),keepdims=True)
    return correlate(x[:,:-1],x[:,1:])


def inputs(tape,offset):
    i = 0
    for world,first,length in VISITS:
        for k in range(first,first+length):
            start = int(offset[i])
            if world=="Discs":
                t = k*500+start
                yield tape[t:t+24]
            else:
                yield data.render(data.episode(world,k)[start:start+24])
            i += 1


@torch.inference_mode()
def run(out,vision,tape):
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    frames = np.load(tape,allow_pickle=False,mmap_mode="r")
    require(frames.shape==(720000,64,64) and hashlib.sha256(frames).hexdigest()==TAPE,"Wrong tape")
    offset = np.zeros((2,1632),np.uint8)
    offset[1] = np.random.default_rng(305).integers(0,7,1632)

    def encode(x):
        return np.concatenate([feature(codec.codes(b).numpy()) for b in chunks(x)])

    arrays = dict(offset=offset,features=np.stack([encode(np.stack(list(inputs(frames,t)))) for t in offset]))
    print("Training keys",arrays["features"].shape,flush=True)
    for w in WORLDS:
        arrays[w] = encode(visible(w))
        print(w,arrays[w].shape,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    save(out/"keys.npz",arrays)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
