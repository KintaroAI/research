"""F632. Grow forests, time search and reconstruct all past queries from final tables."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from .audit import load, log, require, save
from .campaign import verify
from .dual import ARMS, SIZES, export, routes, widths
from .dual_placement import orders
from .dual_replay import prepare, replay
from .graph_gate import available, reference
from .growth import Forest
from .growth_audit import merges
from .growth_gate import inputs
from .growth_run import charge
from .model import digest


def packed(trees,x,order):
    """Offline validation only. Check new stream leaves, all merge decisions and parent vectors."""
    result = {}
    for a,t in trees.items():
        vec,meta = [[np.concatenate(getattr(level,k))[:level.n] for level in t.levels]
                    for k in ("vec","meta")]
        require(np.array_equal(vec[0],x[order]),"input order")
        for h in range(1,len(vec)):
            err = merges(vec[h-1],meta[h-1],vec[h],meta[h],a,h)
            require(err<=1e-6,"parent")
        result[a] = vec,meta
    return result


def trial(folder,x,q,order,name,ref):
    require(not folder.exists(),"fresh order required")
    folder.mkdir()
    sizes = SIZES if name=="original" else [SIZES[-1]]
    trees = {a:Forest(a) for a in ARMS}
    stats = {a:np.zeros((len(order),3),np.int64) for a in ARMS}
    versions = {}
    start = 0
    with (folder/"results.jsonl").open("x") as f:
        for n in sizes:
            for i in range(start,n):
                vector = x[order[i]]
                for a in ARMS[::1 if i%2 else -1]:
                    begin = perf_counter_ns()
                    joins,dots = trees[a].insert(vector)
                    stats[a][i] = perf_counter_ns()-begin,joins,dots
            version = dict(n=n,bills={},roots={},seals={},wide=widths(n,True))
            for a,t in trees.items():
                version["bills"][a] = charge(t,stats[a],n)
                version["roots"][a] = t.roots()
                version["seals"][a] = t.seals()
            versions[str(n)] = version
            print(name,"inserted",n,flush=True)
            for i,cue in enumerate(q[:available(n)]):
                choices = routes(trees,cue,i+SIZES.index(n))
                if name=="original":
                    for a in ARMS:
                        historical = ref[n,i][a]
                        require(historical["selected"]==choices[a]["selected"] and
                                historical["reads"]==choices[a]["reads"],"F624 replay")
                row = export(choices,order)
                print(json.dumps(dict(n=n,i=i,**row),separators=(",",":"),allow_nan=False),file=f)
            f.flush()
            print(name,"searched",n,flush=True)
            start = n
    for a in ARMS:
        np.save(folder/f"{a}.npy",stats[a])
    save(folder/"versions.json",versions)
    versions = load(folder/"versions.json")
    final = packed(trees,x,order)
    trials = log(folder/"results.jsonl")
    count = 0
    for n in sizes:
        version = versions[str(n)]
        for a in ARMS:
            trees[a].verify(version["seals"][a])
        prepare(final,version["roots"],n)
        require(version["wide"][0]["2"]==widths(n,True)[0][2] and
                version["wide"][1]==88 and version["wide"][0]["1"]==47, "version widths")
        for i,cue in enumerate(q[:available(n)]):
            row = next(trials)
            require((row["n"],row["i"])==(n,i),"trial order")
            replay(final,version["roots"],n,order,cue,row,(name,n,i))
            count += 1
    require(next(trials,None) is None,"extra trial")
    print(name,"independent replay",count,flush=True)
    files = ["results.jsonl","versions.json","Time.npy","Near.npy"]
    return dict(count=count,files={p:digest(folder/p) for p in files})


def run(prior,out,spec):
    doc = verify(out,spec)
    x,q,_ = inputs(prior)
    ref = reference(prior)
    x = x.copy()
    summary = {}
    for name,order in orders().items():
        require(sha256(order.tobytes()).hexdigest()==doc["placement"]["sha256"][name],"order drift")
        summary[name] = trial(out/name,x,q,order,name,ref)
    require(sum(v["count"] for v in summary.values())==9098,"coverage")
    save(out/"replay.json",summary)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
