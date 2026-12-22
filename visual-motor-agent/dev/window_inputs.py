"""Task 00316. Compare two histories of the same target before assigning an update."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data as data
import envelope_inputs as fresh
from folio_train import initial
from keys_model import chunks
from priming_audit import require
from shift_train import M
import spread_inputs as S
from stream_live import save
from suffix_model import predict,costs
from trace_train import original

METHODS = ("Early","Short","Full")


def samples(frames,offset):
    i = 0
    for w,start,n in S.VISITS:
        for j in range(start,start+n):
            a = int(offset[i])
            if w=="Discs":
                yield frames[500*j+a:500*j+a+32]
            else:
                yield data.render(data.episode(w,j)[a:a+32])
            i += 1


def probe(codec,net,x):
    short = codec.codes(x[:,:16])
    tail = codec.codes(x[:,8:24])
    full = codec.codes(x[:,:24])
    a,b = codec.codes(x[:,16:24]),codec.codes(x[:,24:])
    rows = [costs(*predict(codec,net,z),truth,pixels)
            for z,truth,pixels in ((short,a,x[:,16:24]),(tail,b,x[:,24:]),(full,b,x[:,24:]))]
    return torch.stack(rows,1).numpy(),S.feature(full.numpy())


def streams(tape,parent,prior,cal):
    frames = np.load(tape,mmap_mode="r")
    require(frames.shape==(720000,64,64) and hashlib.sha256(frames).hexdigest()==S.TAPE,"Wrong tape")
    with np.load(parent/"keys.npz") as f,np.load(prior/"probe.npz") as p:
        keys,probes = f["features"],p["features"]
        for phase,offset in enumerate(f["offset"]):
            yield np.stack(list(samples(frames,offset))),keys[phase],probes[phase]
    with np.load(cal/"fresh.npz") as f:
        offset = f["offset"]
        x = fresh.motion(offset[192:672],n=32)
        np.testing.assert_array_equal(x[:,:24],np.load(cal/"motion.npy"),strict=True)
        yield np.stack(list(fresh.histories(offset,x,n=32))),f["features"],f["loss"]


@torch.inference_mode()
def run(out,vision,discs,parent,prior,cal,tape):
    torch.use_deterministic_algorithms(True)
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    hashes,loss = [],[]
    for i,(x,keys,early) in enumerate(streams(tape,parent,prior,cal)):
        hashes.append(np.stack([np.frombuffer(hashlib.sha256(h).digest(),np.uint8) for h in x]))
        results = [probe(codec,net,b) for b in chunks(x)]
        costs,features = map(np.concatenate,zip(*results))
        require(np.isfinite(costs).all() and (costs>=0).all(),"Invalid scores")
        np.testing.assert_array_equal(costs[:,0],early[:,0],strict=True)
        np.testing.assert_array_equal(features,keys,strict=True)
        loss.append(costs)
        print(i,"all old keys and early errors matched",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"timing.npz",dict(loss=np.stack(loss),sha256=np.stack(hashes)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","parent","prior","cal","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
