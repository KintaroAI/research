"""Task 00328. Hold the sequence of changes fixed while perturbing elapsed time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
from folio_train import initial
from priming_audit import require
from shift_train import M
from spread_inputs import feature
from stream_live import save
from suffix_model import costs, predict
from trace_train import original
import unbroken_inputs as U

CLOCKS = ("Regular","Jitter")


def widths(i):
    row = np.full(358,7,np.int64)
    rng = np.random.default_rng([328,i])
    row[2:-2] = np.concatenate([rng.permutation([5,7,9]) for _ in range(118)])
    return row


def jitter(prior):
    x = np.load(prior/"frames.npy")
    with np.load(prior/"stream.npz") as f:
        data = dict(f)
    data["widths"] = np.stack([widths(i) for i in range(U.PIECES)])
    for i,phase in enumerate(data["phase"].astype(int)):
        # The 358 pictures and their rule/pace labels are unchanged.
        sl = slice(i*3000,i*3000+2500)
        first = np.maximum(np.arange(358)*7-phase,0)
        idx = np.repeat(np.arange(358),data["widths"][i])[phase:phase+2500]
        np.testing.assert_array_equal(np.unique(idx),np.arange(358))
        for source in (x,data["labels"],data["pace"]):
            source[sl] = source[sl][first[idx]]
    return x,data


def indices(frames):
    """Use the last four visible changes. Rows crossing the chosen start are never read."""
    n = len(frames)
    require(n>=38,"Need at least 38 frames")
    x = np.concatenate((frames,frames[:37]))
    changes = np.flatnonzero(np.any(x[1:]!=x[:-1],axis=(1,2)))+1
    starts = np.arange(n)
    ends = np.searchsorted(changes,starts+38)
    padded = np.r_[-np.ones(4,np.int64),changes]
    four = padded[ends[:,None]+np.arange(4)]
    ok = (four[:,0]>starts)&(np.diff(four,axis=1).min(1)>=4)
    five = np.column_stack((four[ok,0]-1,four[ok]))%n
    unique,back = np.unique(five,axis=0,return_inverse=True)
    mapping = np.full(n,-1,np.int32)
    mapping[ok] = back.reshape(-1)
    return unique,mapping


@torch.inference_mode()
def score(job):
    folder,vision,discs,rows = job
    torch.use_deterministic_algorithms(True)
    frames = np.load(folder/"frames.npy",mmap_mode="r")
    weights,_ = original(discs,960000)
    model,net = initial(vision,"cpu")
    M.bind(weights["weights"],net.parameters())
    scores,keys = [],[]
    for j in range(0,len(rows),64):
        image = np.repeat(frames[rows[j:j+64]],[6,7,7,7,5],axis=1)
        x = torch.from_numpy(image)
        ctx = model.codes(x[:,:24])
        y = model.codes(x[:,24:])
        scores.append(costs(*predict(model,net,ctx),y,x[:,24:]).numpy())
        keys.append(feature(ctx.numpy()))
    return np.concatenate(scores),np.concatenate(keys)


def views(out,folder,vision,discs,workers):
    unique,mapping = indices(np.load(folder/"frames.npy",mmap_mode="r"))
    require(len(unique)>0,"No repeated pictures")
    groups = [x for x in np.array_split(np.arange((len(unique)+63)//64),workers) if len(x)]
    jobs = [(folder,vision,discs,unique[64*g[0]:64*(g[-1]+1)]) for g in groups]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        loss,keys = (np.concatenate(items) for items in zip(*pool.map(score,jobs)))
    require(loss.shape==(len(unique),2) and np.isfinite(loss).all() and (loss>=0).all(),
            "Invalid retimed scores")
    np.testing.assert_allclose(np.linalg.norm(keys,axis=1),1,rtol=1.e-12)
    save(out/"views.npz",dict(id=mapping,indices=unique,loss=loss,keys=keys))
    print(out.name,len(unique),"distinct source tuples for",(mapping>=0).sum(),"windows",flush=True)


def run(out,vision,discs,prior,workers):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    for name in CLOCKS:
        (out/name).mkdir(parents=True,exist_ok=True)
    folder = out/"Jitter"
    frames,data = jitter(prior)
    archive(folder/"frames.npy",frames,False)
    save(folder/"stream.npz",data)
    print("Replayed the same displayed actions under a second clock",flush=True)
    archive(folder/"clips.npy",U.encode(vision,frames),False)
    print("Encoded the jittered recording",flush=True)
    parts = np.array_split(np.arange(U.LENGTH//64),workers)
    jobs = [(folder,vision,discs,p) for p in parts]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        loss = np.concatenate(list(pool.map(U.probe,jobs)))
    require(loss.shape==(U.LENGTH,2) and np.isfinite(loss).all() and (loss>=0).all(),
            "Invalid real-time scores")
    archive(folder/"loss.npy",loss,False)
    views(out/"Regular",prior,vision,discs,workers)
    views(folder,folder,vision,discs,workers)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    run(**vars(p.parse_args()))
