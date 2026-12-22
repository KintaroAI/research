"""Task 00318. Compare one full forecast error with seven votes before learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_train as base
from folio_train import initial
from keys_model import chunks
from priming_audit import require
from shift_train import M
from spread_run import read
from stream_live import save
from suffix_model import costs, predict, WORLDS
from trace_train import original
from window_inputs import samples
from window_run import assign
from writer_train import SAVES as REGULAR

ARMS = ("Single","Seven")


@torch.inference_mode()
def errors(job):
    offset,vision,discs,tape = job
    torch.use_deterministic_algorithms(True)
    state,_ = original(discs,960000)
    codec,net = initial(vision,"cpu")
    M.bind(state["weights"],net.parameters())
    frames = np.load(tape,mmap_mode="r")
    x = np.stack(list(samples(frames,np.full(len(base.PLAN),offset))))
    rows = []
    for b in chunks(x):
        z = codec.codes(b[:,:24])
        y = codec.codes(b[:,24:])
        rows.append(costs(*predict(codec,net,z),y,b[:,24:]).numpy())
    return np.concatenate(rows)


def choose(loss,threshold,features):
    require(loss.shape==(len(features),7,2) and np.isfinite(loss).all() and (loss>=0).all(),
            "Invalid costs")
    votes = loss.sum(-1)>threshold
    flags = np.stack((votes[:,0],votes.sum(-1)>=4))
    chosen = np.stack([assign(features,f,{len(features)})[0] for f in flags])
    different = np.flatnonzero(chosen[0]!=chosen[1])
    return votes,flags,chosen,different


def readings(different):
    return tuple(sorted(set(REGULAR)|{int((i+k)*500) for i in different for k in (0,1)}))


def selection(features,cases,flags,saves):
    ends = {t//500 for t in saves if t}
    chosen,records = assign(features,flags,ends)
    sums = np.concatenate((np.zeros_like(records[:1]),records))
    counts = np.stack([np.bincount(chosen[:t//500],minlength=3) for t in saves])
    result = dict(chosen=chosen,sums=sums,counts=counts)
    for w,x in cases.items():
        ids = read(sums[1:],x)
        result[w+"_route"] = np.concatenate((np.zeros_like(ids[:1]),ids))
    return result


def run(out,vision,discs,tape,parent,cal,window,workers):
    frames = base.read_tape(tape,True)
    require(hashlib.sha256(frames).hexdigest()==base.TAPE_DIGEST,"Wrong motion tape")
    with np.load(parent/"keys.npz") as f:
        features = f["features"][0]
        cases = {w:f[w] for w in WORLDS}
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        matrix = []
        for col in pool.map(errors,[(i,vision,discs,tape) for i in range(7)]):
            print("Scored offset",len(matrix),flush=True)
            matrix.append(col)
    loss = np.stack(matrix,1)
    with np.load(window/"timing.npz") as f:
        np.testing.assert_array_equal(loss[:,0],f["loss"][0,:,2],strict=True)
    votes,flags,chosen,different = choose(loss,limit,features)
    with np.load(window/"routes.npz") as f:
        np.testing.assert_array_equal(chosen[0],f["chosen"][0,0,2],strict=True)
    saves = readings(different)
    arrays = dict(loss=loss,votes=votes,flags=flags,chosen=chosen,different=different,saves=np.array(saves))
    for j,arm in enumerate(ARMS):
        route = selection(features,cases,flags[j],saves)
        np.testing.assert_array_equal(chosen[j],route["chosen"],strict=True)
        for k,x in route.items():
            arrays[arm+"_"+k] = x
    out.mkdir(parents=True,exist_ok=True)
    save(out/"votes.npz",arrays)
    print("Differing episodes",different.tolist(),"readings",len(saves),flush=True)


def load(out,arm):
    require(arm in ARMS,"Unknown policy")
    with np.load(out/"votes.npz") as f:
        diff = f["different"]
        require(len(diff)>0,"No change in writers")
        saves = readings(diff)
        np.testing.assert_array_equal(f["saves"],np.asarray(saves))
        return saves,{k.removeprefix(arm+"_"):f[k] for k in f.files if k.startswith(arm+"_")}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","tape","parent","cal","window"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
