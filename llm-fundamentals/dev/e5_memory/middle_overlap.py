"""F622 descriptive comparison of the saved selection sets in both domains."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .middle import ARMS, REFS
from .route_learn import dataset


def count(steps, ranks, hits):
    n = len(hits["A"])
    masks = Counter("".join(a if hits[a][i] else "-" for a in ARMS) for i in range(n))
    result = dict(patterns=dict(masks))
    for b in REFS:
        def changes(field):
            return sum(set(u)!=set(v) for u,v in zip(steps[b][field],steps["P"][field],strict=True))
        pairs = list(zip(ranks[b],ranks["P"],strict=True))
        result[b] = dict(middle=changes("middle"), pairs=changes("pair"),
                         ranking=sum(list(u)!=list(v) for u,v in pairs),
                         members=sum(set(u)!=set(v) for u,v in pairs))
    require(result["H"]["middle"]==0,"hybrid quartet changed")
    return result


def run(work,out):
    # Retrieval is evaluated on supported questions. Selection changes include every query.
    rows = [e for e in log(out/"open/public.jsonl") if e["dataset"]=="longmemeval"]
    steps, ranks, hits = {}, {}, {}
    for a in ARMS:
        items = [e["arms"][a] for e in rows]
        ranks[a] = [r["ranking"] for r in items]
        steps[a] = dict(middle=[r["trace"]["middle_groups"] for r in items],
                        pair=[r["trace"]["windows"] for r in items])
        hits[a] = [set(e["common"]["support"])<=set(r["ranking"])
                   for e,r in zip(rows,items,strict=True) if e["common"]["support"]]
    require(len(rows)==500 and len(hits["P"])==470,"memory rows")
    memory = count(steps,ranks,hits)
    _,_,pos = dataset(work,"test")
    transfer = load(out/"transfer.json")["arms"]
    with np.load(out/"transfer.npz") as z:
        for a in ARMS:
            steps[a] = {k:z[a+"_"+k] for k in ("middle","pair")}
            ranks[a] = z[a+"_ranking"]
            hits[a] = (ranks[a]==pos[:,None]).any(1)
            require(int(hits[a].sum())==transfer[a]["complete"],(a,"article count"))
    articles = count(steps,ranks,hits)
    result = dict(memory=memory,articles=articles)
    print(result)
    save(out/"overlap.json",result)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
