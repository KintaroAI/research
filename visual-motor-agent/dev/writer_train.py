"""Task 00306. Hand off between occupied writers only on clear evidence."""
import argparse
from pathlib import Path

import numpy as np
import torch

import assignment_train as base
from priming_audit import require
from spread_run import winner
from suffix_model import WORLDS


ARMS = ("Spread","Guard")
COLLISION = (349500,350000)
SAVES = tuple(sorted(base.SAVES+COLLISION))


def pick(arm,sums,counts,key,previous):
    j = winner("Spread",sums,counts,key)
    if arm=="Guard" and previous is not None and previous!=j and counts[j]:
        scores = sums[[j,previous]]
        a,b = scores @ key/np.linalg.norm(scores,axis=1)
        if a-b<=0.05:
            return previous
    return j


def assign(arm,keys,saves=SAVES):
    require(arm in ARMS and saves[0]==0 and saves[-1]==500*len(keys),"Invalid stream")
    totals = np.zeros((3,keys.shape[1]),np.float64)
    counts = np.zeros(3,np.int64)
    records = [(totals.copy(),counts.copy())]
    decisions = []
    previous = None
    for i,key in enumerate(keys):
        previous = pick(arm,totals,counts,key,previous)
        decisions.append(previous)
        totals[previous] += key
        counts[previous] += 1
        if 500*(i+1) in saves:
            records.append((totals.copy(),counts.copy()))
    sums,n = (np.stack(rows) for rows in zip(*records))
    return dict(sums=sums,counts=n,chosen=np.array(decisions,np.uint8))


def deploy(sums,counts,keys):
    """Each held-out history is independent. An empty slot still knows the starting skills."""
    occupied = np.flatnonzero(counts)
    if not len(occupied):
        return np.zeros(len(keys),np.uint8)
    norms = np.linalg.norm(sums[occupied],axis=-1)
    scores = (sums[occupied] @ keys.T)/norms[:,None]
    idx = scores.argmax(0)
    route = occupied[idx]
    empty = np.flatnonzero(counts==0)
    if len(empty):
        threshold = np.where(counts[occupied]<8,.50,norms/counts[occupied]-.20)
        recruit = scores[idx,np.arange(len(idx))]<threshold[idx]
        route[recruit] = empty[0]
    return route.astype(np.uint8)


def prepare(parent,arm):
    with np.load(parent/"keys.npz") as f:
        require(not f["offset"][0].any(),"Wrong starts")
        data = assign(arm,f["features"][0])
        if arm=="Spread":
            with np.load(parent/"routes.npz") as p:
                np.testing.assert_array_equal(data["chosen"],p["chosen"][0,0,2],strict=True)
        for w in WORLDS:
            keys = f[w]
            data[w+"_route"] = np.stack([deploy(s,n,keys)
                                         for s,n in zip(data["sums"],data["counts"],strict=True)])
    return data


def train(out,arm,vision,discs,tape,parent):
    selection = prepare(parent,arm)
    base.train(out,arm,vision,discs,tape,selection=selection,saves=SAVES,moments=COLLISION)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","tape","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
