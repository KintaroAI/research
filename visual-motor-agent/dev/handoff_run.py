"""Task 00311. Route every 24-frame history across continuous rule changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_check
import cross_data as data
from priming_audit import require
import shared_vision
from spread_inputs import feature
from stream_live import save
import writer_train

PACES = ("Constant","Stable","Rapid")
BOARDS = 8
A,D,SKIP = 2,0,3


def initial(i):
    return np.random.default_rng([311,i,0]).permutation(16).astype(np.uint8)


def check_boards():
    known = list(cross_check.C.grids())
    for w,indices in (("A",range(2400)),("D",range(972)),("A",range(5000,5720)),("D",range(8000,8432))):
        known.extend(data.grid(w,j) for j in indices)
    orbits = {cross_check.identity(x) for x in known}
    for i in range(BOARDS):
        key = cross_check.identity(initial(i))
        require(key not in orbits,"Repeated orbit")
        orbits.add(key)


def calendar(i,pace):
    actions = np.full(512,i%2,np.uint8)
    if pace!="Constant":
        lo,hi = {"Stable":(48,80),"Rapid":(8,16)}[pace]
        rng = np.random.default_rng([311,i,lo])
        j,r = 0,int(actions[0])
        while j<len(actions):
            end = j+int(rng.integers(lo,hi+1))
            actions[j:end] = r
            j,r = end,1-r
    return actions


def world(i,pace):
    first = initial(i)
    phase = np.random.default_rng([311,i,1]).integers(7)
    actions = calendar(i,pace)
    d = np.r_[0,np.cumsum(actions,dtype=np.int64)]
    a = np.arange(len(d))-d
    pages = data.substitute(first[(np.arange(16)-a[:,None])%16],d[:,None])
    labels = np.where(np.r_[actions[0],actions],D,A).astype(np.uint8).repeat(7)[phase:]
    return dict(initial=first,phase=phase,actions=actions,pages=pages,labels=labels)


def mature(parent,full):
    records = writer_train.prepare(parent,"Guard")
    with np.load(full/"Guard"/"selection.npz") as ref:
        for k in ("sums","chosen","counts"):
            np.testing.assert_array_equal(records[k],ref[k],strict=True)
    expected = np.repeat([D,1,A,D],[192,480,480,480])
    np.testing.assert_array_equal(records["chosen"],expected)
    centers = records["sums"][-1]
    return centers/np.linalg.norm(centers,axis=1,keepdims=True)


def guard(scores,previous):
    j = int(scores.argmax())
    return previous if previous is not None and scores[j]-scores[previous]<=.05 else j


def blind(scores):
    nearest = scores.argmax(1).astype(np.uint8)
    previous = None
    chosen = np.empty_like(nearest)
    for i,row in enumerate(scores):
        previous = chosen[i] = guard(row,previous)
    return np.stack((nearest,chosen,np.full_like(nearest,nearest[0])))


def signalled(scores,labels):
    """Reference. A change inside the 32 observations cancels this example."""
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)==0
    require(len(pure)==len(scores),"Incomplete history")
    decisions = np.full(len(scores),SKIP,np.uint8)
    previous = None
    for i,row in enumerate(scores):
        if pure[i]:
            previous = decisions[i] = guard(row,previous)
        else:
            previous = None
    return decisions


@torch.inference_mode()
def evaluate(job):
    out,vision,centers,i,pace = job
    torch.use_deterministic_algorithms(True)
    codec = shared_vision.load("cpu",folder=vision)
    record = world(i,pace)
    frames = data.render(record["pages"]).repeat(7,axis=0)[record["phase"]:]
    seq = torch.from_numpy(frames).unfold(0,24,1).movedim(-1,1)[:-8]
    rows = []
    for b in seq.split(64):
        z = codec.codes(b.contiguous()).numpy()
        rows.append(feature(z) @ centers.T)
    scores = np.concatenate(rows)
    require(np.isfinite(scores).all() and np.max(np.abs(scores))<=1+1.e-12,"Invalid cosine")
    causal = blind(scores)
    reference = signalled(scores,record["labels"])
    digest = np.frombuffer(hashlib.sha256(frames).digest(),np.uint8)
    record.update(sha256=digest,scores=scores,choices=np.vstack([causal,reference]))
    save(out/f"{pace}_{i}.npz",record)
    return pace,i,len(scores)


def run(out,vision,parent,full,workers):
    check_boards()
    centers = mature(parent,full)
    out.mkdir(parents=True,exist_ok=True)
    jobs = [(out,vision,centers,i,p) for i in range(BOARDS) for p in PACES]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pace,i,n in pool.map(evaluate,jobs):
            print(pace,i,n,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","parent","full"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
