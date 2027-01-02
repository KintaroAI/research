"""F621. Replay F620's matched paths, score shifts and real unpaired windows."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require, save
from .flat import cache, dot
from .geometry import PIN, RUN, centered, aligned, histories, paths, shift, spectrum
from .model import digest
from .repair import ARMS, builders
from .verify_route import SYSTEMS

PREVIOUS = "0349871bac010c1b3e52ef7d0c04650c49c46795090027e6cf8914c11bf83111"


def record(tree, control, q, leaf, stats, original):
    """Scores cover every complete group. Geometry follows one leaf per octet."""
    result = []
    for j,(v,a) in enumerate(zip(tree,control,strict=True),1):
        width = 2**j
        full = len(leaf)*8//width
        group = leaf//width
        x = v[group].astype(np.float64)
        z = centered(x)
        b = a[group].astype(np.float64)
        stats[j-1] += z.T@z
        new,base = dot(v[:full],q),dot(a[:full],q)
        delta = shift(new[None,:],base[None,:])
        support = {}
        if original is not None:
            s = dot(v,q)
            require(abs(float(s[-1])-original["score"])<1e-7,"changed original")
            support = dict(margin=float(s[-1]-s[:-1].max()),
                           better=int((s[:-1]>s[-1]).sum()),raw_rank=original["rank"],
                           support=original["support"])
        result.append(dict(cosine=aligned(x,b), aligned=aligned(z,centered(b)),
                           energy=float(np.square(z).sum()/len(z)),**delta,**support))
    return result


def summarize(records, moments):
    weights = [r["paths"] for r in records]
    require(sum(weights)==62492 and len(records)==500,"coverage")
    result = {}
    for a in ARMS:
        stages = []
        for j,mat in enumerate(moments[a]):
            rows=[r["arms"][a][j] for r in records]
            tails = [r for r in rows if "margin" in r]
            wins = [r for r in tails if r["margin"]>0]
            require(len(tails)==64 and sum(r["raw_rank"]<=16 for r in tails)==1
                    and sum(r["support"] for r in tails)==1, "singleton coverage")
            report=spectrum(mat,sum(weights))
            # Verify the eigenspectrum by direct sum of squares.
            energy = float(np.average([r["energy"] for r in rows],weights=weights))
            require(abs(energy-report["energy"])<1e-10 and
                    abs(np.trace(mat)**2/(mat*mat).sum()-report["rank"])<1e-8, "spectrum")
            change = sum(r["delta_ss"] for r in rows)
            offset = sum(r["shift_ss"] for r in rows)
            report.update(singletons=len(wins),win_top16=sum(r["raw_rank"]<=16 for r in wins),
                          win_support=sum(r["support"] for r in wins),
                          median_margin=float(np.median([r["margin"] for r in tails])),
                          common=offset/change if change else None,
                          **{k:float(np.mean([r[k] for r in rows])) for k in
                             ("score","offset","sd","corr","winner")},
                          **{k:float(np.average([r[k] for r in rows],weights=weights))
                             for k in ("cosine","aligned")})
            stages.append(report)
        result[a]=stages
    return result


def validate(arms, ref, records):
    old = {(r["arm"],r["depth"]):r for r in ref["panels"]["LongMemEval"]["rows"]}
    for a in ("A","C"):
        for j,v in enumerate(arms[a],1):
            for name in ("energy","rank","leading","entropy","score","sd","offset","common",
                         "corr","winner","cosine","aligned"):
                target=old[a,j][name]
                require(v[name] is target or abs(v[name]-target)<1e-8,(a,j,name))
        for item in records:
            if item["key"] in ref["margins"]:
                values = [r["margin"] for r in item["arms"][a]]
                require(np.allclose(values,ref["margins"][item["key"]][a],atol=1e-7,rtol=0),
                        ("replayed singleton",a,item["key"]))
    require(arms["H"]==arms["C"][:2]+arms["A"][2:], "hybrid changed")


def run(sources,previous,out):
    require(digest(previous/"summary.json")==PREVIOUS and
            out.resolve()==Path(os.environ["REPAIR_MODELS"]).resolve(), "F620 or model output")
    for f in ("replay.json","public/visited.jsonl","boundaries.json"):
        require(digest(RUN/f)==PIN[f],f)
    bank=cache(os.environ["E5_CACHE"])
    require(load(Path(os.environ["E5_CACHE"])/"meta.json")["files"]==load(RUN/"replay.json")["short"],
            "F615 inputs")
    sizes={r["case"]:r["n_windows"] for r in log(RUN/"public/visited.jsonl")
           if r["system"]==SYSTEMS["A"] and r["dataset"]=="longmemeval"}
    tails=load(RUN/"boundaries.json")["singleton"]["rows"]
    models=builders()
    moments = {a:np.zeros((3,768,768),dtype=np.float64) for a in ARMS}
    rows=[]
    for i,(k,x,q,order) in enumerate(histories(sources,bank,sizes),1):
        leaf = paths(k,len(x))[0]
        state = {a:make(x) for a,make in models.items()}
        require(all(np.array_equal(v,state[b][j]) for j,(v,b) in
                    enumerate(zip(state["H"],("C","C","A"),strict=True))),"hybrid construction")
        for tree in state.values():
            for j,v in enumerate(tree,1):
                require(v.shape==((len(x)+2**j-1)//2**j,768)
                        and (abs(np.linalg.norm(v,axis=1)-1)<1e-5).all(),(k,j,"normalization"))
        result = {a:record(tree,state["A"],q[0],leaf,moments[a],tails.get(k))
                  for a,tree in state.items()}
        rows.append(dict(key=k,n=len(x),paths=len(leaf),arms=result))
        if i%100==0:
            print("F621 geometry",i,"histories",flush=True)
    arms=summarize(rows,moments)
    validate(arms,load(previous/"summary.json"),rows)
    with (out/"geometry.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r,separators=(",",":"),allow_nan=False),file=f)
    save(out/"geometry.json",dict(arms=arms,histories=len(rows),reference=PREVIOUS,
                                  paths=sum(r["paths"] for r in rows),
                                  log_sha256=digest(out/"geometry.jsonl")))
    for a,tree in arms.items():
        print(a,[(round(r["score"],4),round(r["rank"],1),r["singletons"]) for r in tree])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
