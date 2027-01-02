"""F657. Paired comparisons after freezing all eight cut choices."""
from itertools import permutations
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .model import digest
from .route_learn import dataset, partition
from .routing import SEED
from .stage_articles import PATHS, WIDTH, sources

STAGES = ("top","middle","visited")
DRAWS = 20000
RNG = 657


def articles(work,out):
    x,q,pos = dataset(work,"test")
    with np.load(work/"test.npz") as z:
        labels = z["article"][pos]
    flags = {a:np.zeros((len(q),4),bool) for a in PATHS}
    for i,g in enumerate(partition(x,pos,np.random.default_rng(SEED+2))):
        with np.load(out/f"walk_archive{i}.npz") as data:
            for a in PATHS:
                for j,w in enumerate(WIDTH):
                    flags[a][g.rows,j] = (data[a+str(j)]==g.pos[:,None]//w).any(1)
                flags[a][g.rows,-1] = (data[a+"3"]==pos[g.rows,None]).any(1)
    return flags,labels,{a:240*len(q) for a in PATHS}


def histories(out):
    flags,reads = {a:[] for a in PATHS},dict.fromkeys(PATHS,0)
    counts = []
    for r in log(out/"open.jsonl"):
        gold = set(r["common"]["support"])
        if gold:
            counts.append(len(gold))
        for a in PATHS:
            item = r["arms"][a]
            reads[a] += item["reads"]
            if gold:
                flags[a].append([gold.issubset(item["trace"][k]) for k in STAGES]+
                                [gold.issubset(item["ranking"])])
    require((len(counts),sum(c==1 for c in counts),sum(c>4 for c in counts))==
            (470,170,14),"history eligibility")
    return {a:np.asarray(b) for a,b in flags.items()},np.array(counts),reads


def estimate(sample,values):
    ids,weights,size = sample
    shift = np.bincount(ids,weights=values)
    draws = weights@shift/size
    return dict(net=float(np.sum(values)),pp=100.*float(np.mean(values)),
                ci95_pp=np.percentile(100.*draws,[2.5,97.5]).tolist())


def sample(labels):
    groups,ids = np.unique(labels,return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(RNG)
    weights = rng.multinomial(n,np.full(n,1/n),size=DRAWS).astype(np.float64)
    return ids,weights,weights@np.bincount(ids)


def compare(s,flags,new,old):
    a,b = flags[new],flags[old]
    result = []
    for i in range(4):
        hit,ref = a[:,i],b[:,i]
        result.append(dict(gained=int(np.sum(hit & ~ref)),lost=int(np.sum(ref & ~hit)),
                           **estimate(s,hit.astype(int)-ref)))
    return dict(new=new,old=old,stages=result)


def allocation(s,flags):
    # Path-order average of the marginal effect of switching one summary level.
    values = np.zeros((3,len(s[0])),int)
    for order in permutations(range(3)):
        path = "SSS"
        for i in order:
            other = path[:i]+"J"+path[i+1:]
            values[i] += flags[other][:,-1].astype(int)-flags[path][:,-1]
            path = other
    require(np.array_equal(values.sum(0),6*(flags["JJJ"][:,-1].astype(int)-
                                            flags["SSS"][:,-1])),"additivity")
    return {k:estimate(s,v/6) for k,v in zip(STAGES,values,strict=True)}


def report(flags,labels,reads,reference,counts=None):
    s = sample(labels)
    rows = {}
    for a,h in flags.items():
        require(h.shape==(len(labels),4) and not (h[:,1:] & ~h[:,:-1]).any(),"lost support")
        r = dict(survived=h[:,:3].sum(0).tolist(),hits=int(h[:,-1].sum()),reads=reads[a])
        require(all(reference[a][k]==v for k,v in r.items()),(a,"independent recount"))
        if counts is not None:
            r.update(single=int(h[counts==1,-1].sum()),multi=int(h[counts>1,-1].sum()))
        rows[a] = r
    contrasts = {}
    for a in PATHS:
        for i,v in enumerate(a):
            if v!="J":
                continue
            b = a[:i]+"S"+a[i+1:]
            require(np.array_equal(flags[a][:,:i],flags[b][:,:i]),"earlier selections changed")
            contrasts[a+"-"+b] = compare(s,flags,a,b)
    for a,b in (("JJJ","SSS"),("SJJ","SSS"),("SJJ","JSS"),("JJJ","JSS")):
        contrasts[a+"-"+b] = compare(s,flags,a,b)
    passed = bool(all(contrasts[k]["stages"][-1]["ci95_pp"][0]>0
                      for k in ("SJJ-SSS","SJJ-JSS")))
    return dict(rows=rows,contrasts=contrasts,allocation=allocation(s,flags),
                passed=passed,clusters=len(set(labels)))


def run(work,latent,out):
    sources(work,latent)
    reference = load(out/"validated.json")
    roots = dict(work=work,latent=latent,out=out)
    for name,expected in reference["files"].items():
        root,relative = name.split("/",1)
        require(digest(roots[root]/relative)==expected,("input changed",name))
    f,labels,reads = articles(work,out)
    original = report(f,labels,reads,reference["articles"])
    f,counts,reads = histories(out)
    transfer = report(f,np.arange(len(counts)),reads,reference["open"],counts)
    save(out/"audit.json",dict(seed=RNG,draws=DRAWS,validated=digest(out/"validated.json"),
        articles=original,open=transfer,passed=original["passed"] and transfer["passed"]))
    print("F657 articles",original["passed"],"open",transfer["passed"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
