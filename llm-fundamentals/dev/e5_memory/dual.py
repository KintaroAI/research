"""Equal-work search in paged immutable F624 forests."""
from time import perf_counter_ns

import numpy as np

from .audit import require
from .growth import ARMS, SIZES, CHUNK, WIDTH, dot

SINGLE = ("Time","Near","WideTime","WideNear")
METHODS = (*SINGLE,"Dual")


def widths(n,wide):
    if not wide:
        return WIDTH,32
    return {1:47,2:(102,94,85,76,67,58,49,40)[SIZES.index(n)]},88


def expected(n,wide):
    """Candidate counts at each height, computed without reading any vector."""
    overrides,default = widths(n,wide)
    pending = []
    while n:
        pairs = max(0,(n-30)//2)
        pending.append(n-2*pairs)
        n = pairs
    reads = pending.copy()
    for h in reversed(range(1,len(reads))):
        reads[h-1] += 2*min(reads[h],overrides.get(h,default))
    return reads


def path(tree,q,wide=False,full=False):
    """Return scored positions before translating into evaluator addresses."""
    overrides,default = widths(tree.n,wide)
    children = []
    counts = [0]*len(tree.levels)
    selected = [[] for _ in counts]
    for h in reversed(range(len(counts))):
        level = tree.levels[h]
        ids = children+level.waiting
        counts[h] = len(ids)
        scores = dot(level.gather(ids),q)
        first = [level.first(i) for i in ids]
        width = 4 if h==0 else len(ids) if full else overrides.get(h,default)
        keep = np.lexsort((first,-scores))[:width]
        chosen = selected[h] = [ids[j] for j in keep]
        if h:
            children = []
            for i in chosen:
                row = level.meta[i//CHUNK][i%CHUNK]
                children.extend((int(row[0]),int(row[1])))
    return dict(ranking=selected[0],scores=scores[keep].tolist(),
                counts=counts,reads=sum(counts),leaves=sorted(ids),selected=selected)


def fuse(a,b):
    """Reuse previously computed terminal scores, resolve ties by stream position."""
    scores = dict(zip(a["ranking"],a["scores"]))
    scores.update(zip(b["ranking"],b["scores"]))
    best = sorted(scores,key=lambda i:(-scores[i],i))[:4]
    return dict(ranking=best,scores=[scores[i] for i in best],
                counts=[x+y for x,y in zip(a["counts"],b["counts"])],
                reads=a["reads"]+b["reads"],leaves=sorted(set(a["leaves"])|set(b["leaves"])))


def measure(fn,*args):
    start = perf_counter_ns()
    result = fn(*args)
    result["ns"] = perf_counter_ns()-start
    return result


def routes(trees,q,i):
    """Rotate all three complete policies. Reuse narrow paths only for logging."""
    row = {}
    n = trees["Time"].n
    plans = ("Dual","WideTime","WideNear")
    offset = i%3
    for a in plans[offset:]+plans[:offset]:
        if a=="Dual":
            for arm in ARMS[::1 if i%2==0 else -1]:
                row[arm] = measure(path,trees[arm],q)
            arm = row["Dual"] = measure(fuse,row["Time"],row["Near"])
            arm["fusion_ns"] = arm["ns"]
            arm["ns"] += sum(row[b]["ns"] for b in ARMS)
        else:
            row[a] = measure(path,trees[a[4:]],q,True)
    for a in METHODS:
        v = row[a]
        if a!="Dual":
            target = expected(n,a.startswith("Wide"))
            require(v["counts"]==target and len(set(v["leaves"]))==target[0],"path cost")
        require(v["reads"]==(352+94*SIZES.index(n))*(1 if a in ARMS else 2)
                and v["counts"][0]==(62 if a in ARMS else 124),"unmatched cost")
    return row


def export(result,order):
    """Translate after search. Labels, placement and the reference never enter a cut."""
    row = {}
    for name,v in result.items():
        entry = {k:w for k,w in v.items() if k!="selected"}
        for k in ("ranking","leaves"):
            entry[k] = order[v[k]].tolist()
        row[name] = entry
    return row
