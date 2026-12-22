"""Task 00326. Recognize a completed change independently of its display clock."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

from folio_train import initial
from keys_model import chunks
from priming_audit import require
from shift_train import M
from stream_live import save
from suffix_model import costs, predict
from tempo_inputs import CONDITIONS, letters
from trace_train import original


def exposure(frames):
    """Last five runs when the three complete intervals persist. Otherwise keep real time."""
    require(frames.ndim==4 and frames.shape[1]==38 and frames.dtype==np.uint8,
            "Need 38 observed images per case")
    sampled = frames[:,-32:].copy()
    representatives = np.full((len(frames),5),-1,np.int16)
    for i,clip in enumerate(frames):
        starts = np.flatnonzero(np.any(clip[1:]!=clip[:-1],axis=(1,2)))+1
        if len(starts)<4 or min(np.diff(starts[-4:]))<4:
            continue
        representatives[i] = [starts[-4]-1,*starts[-4:]]
        sampled[i] = np.repeat(clip[representatives[i]],[6,7,7,7,5],axis=0)
    return representatives,sampled


@torch.inference_mode()
def probe(job):
    i,vision,discs,prior,boards,duration,age,expected = job
    torch.use_deterministic_algorithms(True)
    raw = np.load(prior/"motion.npy") if i<0 else letters(boards,duration,age)
    hashes = np.stack([np.frombuffer(hashlib.sha256(x).digest(),np.uint8) for x in raw])
    np.testing.assert_array_equal(hashes,expected,strict=True)
    runs,frames = exposure(raw)
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    losses = []
    for b in chunks(frames):
        x = codec.codes(b[:,:24])
        y = codec.codes(b[:,24:])
        losses.append(costs(*predict(codec,net,x),y,b[:,24:]).numpy())
    return runs,np.concatenate(losses)


def run(out,vision,discs,prior,workers):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(prior/"inputs.npz") as f:
        boards,durations,ages,expected = (f[k] for k in ("boards","durations","age","sha256"))
        last = f["loss"][:,:,-1]
    jobs = [(i,vision,discs,prior,boards,durations[i],ages[i],
             expected[i,-112:] if i<0 else expected[i,:224]) for i in range(-1,len(CONDITIONS))]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(probe,jobs)
        shared = next(results)
        for name,pair in zip(CONDITIONS,results,strict=True):
            rows.append([np.concatenate((a,b)) for a,b in zip(pair,shared,strict=True)])
            print(name,"observations matched",flush=True)
    runs,loss = map(np.stack,zip(*rows))
    eligible = runs[:,:,0]>=0
    require(loss.shape==last.shape and np.isfinite(loss).all() and (loss>=0).all(),"Bad errors")
    np.testing.assert_array_equal(loss[~eligible],last[~eligible],strict=True)
    save(out/"inputs.npz",dict(runs=runs,eligible=eligible,loss=loss))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
