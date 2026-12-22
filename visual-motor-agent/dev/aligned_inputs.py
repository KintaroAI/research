"""Task 00327. Reuse the same input view for familiarity and assignment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cadence_tape as tapes
from folio_train import initial
from keys_model import chunks
from priming_audit import require
from retime_inputs import exposure
from shift_train import M
from spread_inputs import feature
from stream_live import save
from suffix_model import costs, predict
import tempo_inputs as T
from trace_train import original

SEED = 327


def board_sets():
    rng = np.random.default_rng(SEED)
    fresh = np.array([rng.permutation(16) for _ in range(224)],np.uint8)
    boards = np.stack([T.sample_boards(),fresh])
    earlier = np.array([np.random.default_rng([s,i,0]).permutation(16)
                        for s in (321,324) for i in range(16)],np.uint8)
    T.validate(np.concatenate([*boards,earlier]))
    return boards


def motion(seed):
    config = tapes.make_config(tapes.environments()["discs"],auto_reset=True)
    world = tapes.make_world(1,config,seed=seed)
    frames = np.empty((T.N,38,64,64),np.uint8)
    action = np.zeros((1,3))
    for tick in range((T.N-1)*500+38):
        item = world.observe() if tick==0 else world.step(action)[0]
        i,j = divmod(tick,500)
        if j<38:
            frames[i,j] = item["image"][0,...,0]
    return frames


def select(raw,aligned,eligible):
    """Ineligible exposures leave the ordinary key untouched, including its start time."""
    require(raw.shape==aligned.shape and eligible.shape==raw.shape[:1] and
            eligible.dtype==bool,"Bad view or eligibility")
    return np.stack((raw,np.where(eligible[:,None],aligned,raw)))


@torch.inference_mode()
def worker(job):
    case,i,boards,duration,age,vision,discs = job
    torch.use_deterministic_algorithms(True)
    raw = motion((320,SEED)[case]) if i<0 else T.letters(boards,duration,age)
    hashes = np.stack([np.frombuffer(hashlib.sha256(x).digest(),np.uint8) for x in raw])
    runs,shown = exposure(raw)
    eligible = runs[:,0]>=0
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    keys,losses = [],[]
    for x,b in zip(chunks(raw),chunks(shown),strict=True):
        original_key = feature(codec.codes(x[:,:24]).numpy())
        context = codec.codes(b[:,:24])
        keys.append(np.stack((original_key,feature(context.numpy()))))
        y = codec.codes(b[:,24:])
        losses.append(costs(*predict(codec,net,context),y,b[:,24:]).numpy())
    views = select(*np.concatenate(keys,axis=1),eligible)
    return views,hashes,np.concatenate(losses),eligible


def check_control(tempo,prior,keys,data):
    with np.load(tempo/"inputs.npz") as f,np.load(prior/"inputs.npz") as g:
        for k in ("age","durations"):
            np.testing.assert_array_equal(data[k],f[k],strict=True)
        for k,ref in (("boards",f),("sha256",f),("eligible",g),("loss",g)):
            np.testing.assert_array_equal(data[k][0],ref[k],strict=True)
        np.testing.assert_array_equal(keys[0,:,0],f["features"],strict=True)


def run(out,vision,discs,tempo,prior,workers):
    out.mkdir(parents=True,exist_ok=True)
    boards = board_sets()
    durations,age = T.schedules()
    count = len(T.CONDITIONS)
    data = dict(boards=boards,durations=durations,age=age,
                sha256=np.empty((2,count,336,32),np.uint8),
                loss=np.empty((2,count,336,2),np.float32),eligible=np.empty((2,count,336),bool))
    path = out/"keys.npy"
    fresh = not path.exists()
    shape = (2,count,2,336,4096)
    keys = (np.lib.format.open_memmap(path,mode="w+",dtype=np.float64,shape=shape)
            if fresh else np.load(path,mmap_mode="r"))
    require(keys.shape==shape and keys.dtype==np.float64,"Invalid key layout")
    jobs = [(c,i,boards[c],durations[i],age[i],vision,discs)
            for c in range(2) for i in range(-1,count)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = pool.map(worker,jobs)
        for c in range(2):
            shared = next(results)
            for i,name in enumerate(T.CONDITIONS):
                rows = next(results)
                pair = np.concatenate((rows[0],shared[0]),axis=1)
                np.testing.assert_allclose(np.linalg.norm(pair,axis=2),1,rtol=1.e-12)
                if fresh:
                    keys[c,i] = pair
                else:
                    np.testing.assert_array_equal(keys[c,i],pair,strict=True)
                for k,a,b in zip(("sha256","loss","eligible"),rows[1:],shared[1:],strict=True):
                    data[k][c,i] = np.concatenate((a,b))
                print(c,name,"computed",flush=True)
    keys.flush()
    require(np.isfinite(data["loss"]).all() and (data["loss"]>=0).all(),"Invalid errors")
    check_control(tempo,prior,keys,data)
    save(out/"inputs.npz",data)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","discs","tempo","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
