"""Task 00305. Test a fixed match threshold and one adapted to observed variation."""
import argparse
from itertools import groupby, permutations
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from spread_inputs import VISITS, WORLDS
from stream_live import save


METHODS = ("Half","High","Spread")
ORDERS = tuple(p+(3,) for p in permutations(range(3)))


def winner(method,sums,counts,key):
    """Choose a compatible sum or allocate one unused slot."""
    used = np.flatnonzero(counts)
    if not len(used):
        return 0
    norms = np.linalg.norm(sums[used],axis=1)
    require((norms>0).all(),"Invalid active slot")
    similarity = (sums[used] @ key)/norms
    j = int(similarity.argmax())
    best = int(used[j])
    if len(used)==3:
        return best
    threshold = 0.75 if method=="High" else 0.50
    if method=="Spread" and counts[best]>=8:
        threshold = norms[j]/counts[best]-.20
    return int(np.flatnonzero(counts==0)[0]) if similarity[j]<threshold else best


def write(method,keys,ends):
    """Consume a single ordered stream. Reading the state never changes it."""
    sums = np.zeros((3,keys.shape[1]),np.float64)
    counts = np.zeros(3,int)
    decisions = np.empty(len(keys),np.uint8)
    snapshots = []
    for i,key in enumerate(keys):
        pick = winner(method,sums,counts,key)
        sums[pick] += key
        counts[pick] += 1
        decisions[i] = pick
        if i+1 in ends:
            snapshots.append(sums.copy())
    return decisions,np.stack(snapshots)


def read(snapshots,keys):
    norms = np.linalg.norm(snapshots,axis=-1)
    scores = (snapshots @ keys.T)/np.where(norms>0,norms,1)[...,None]
    scores[norms==0] = -np.inf
    return scores.argmax(1).astype(np.uint8)


def assess(chosen,routes,order):
    visits = [VISITS[i] for i in order]
    labels = np.concatenate([np.full(n,WORLDS.index(w)) for w,_,n in visits])
    mapping = max(permutations(range(3)),key=lambda p:int((np.array(p)[labels]==chosen).sum()))
    match = np.array(mapping)[labels]==chosen
    longest = max((sum(1 for _ in g) for hit,g in groupby(match) if not hit),default=0)
    start = np.cumsum([n for _,_,n in visits[:-1]])
    blocks = np.split(chosen,start)
    matrix = [np.bincount(b,minlength=3).tolist() for b in blocks]
    changes = [int((b[1:]!=b[:-1]).sum()) for b in blocks]
    first = [int(np.argmax(chosen==j)) if (chosen==j).any() else -1 for j in range(3)]
    hits = {w:(routes[w]==mapping[j]).sum(-1).tolist() for j,w in enumerate(WORLDS)}
    good = all(100*hits[w][-1]>=95*routes[w].shape[1] for w in WORLDS)
    passed = int(match.sum())*100>=99*len(match) and longest<=2 and good
    return dict(mapping=list(mapping),correct=int(match.sum()),longest=longest,matrix=matrix,
                changes=changes,first=first,open=hits,passed=passed)


def run(out):
    with np.load(out/"keys.npz") as f:
        features = f["features"]
        cases = {w:f[w] for w in WORLDS}
    for x in (features,*cases.values()):
        np.testing.assert_allclose(np.linalg.norm(x,axis=-1),1,rtol=1.e-12)
    shape = (2,6,3)
    arrays = dict(chosen=np.empty((*shape,1632),np.uint8))
    arrays.update({w:np.empty((*shape,4,len(k)),np.uint8) for w,k in cases.items()})
    blocks = np.split(np.arange(1632),np.cumsum([n for _,_,n in VISITS[:-1]]))
    results = []
    for i,keys in enumerate(features):
        by_order = []
        for j,order in enumerate(ORDERS):
            stream = keys[np.concatenate([blocks[b] for b in order])]
            ends = set(np.cumsum([len(blocks[b]) for b in order]))
            by_method = []
            for k,method in enumerate(METHODS):
                assignments,snapshots = write(method,stream,ends)
                arrays["chosen"][i,j,k] = assignments
                routes = {w:read(snapshots,v) for w,v in cases.items()}
                for w,r in routes.items():
                    arrays[w][i,j,k] = r
                row = assess(assignments,routes,order)
                by_method.append(row)
            by_order.append(by_method)
            print(i,order,[(r["correct"],r["longest"],r["first"],r["passed"]) for r in by_method],flush=True)
        results.append(by_order)
    robust = {m:all(r[k]["passed"] for v in results for r in v) for k,m in enumerate(METHODS)}
    save(out/"routes.npz",arrays)
    archive(out/"summary.json",dict(results=results,robust=robust),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
