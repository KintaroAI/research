"""F633. Check the frozen retrieval traces before making a single paid decision."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require
from .campaign import Setup, verify
from .dual_placement import orders as placements
from .graph_gate import GROUPS, available, examples, reference
from .growth import SIZES, dot
from .growth_gate import inputs
from .model import digest
from .second import Rolling, SCHEDULES, orders, schedule


PIN = "373bcf45841c2ca505447911a7f14dda9f71742673f41d20340a02468356850d"


def traces(trace):
    """Charge both narrow paths to verify the offline trace only."""
    for name in ("original","last","shuffle","half"):
        stream = log(trace/name/"results.jsonl")
        for n in (SIZES if name=="original" else SIZES[-1:]):
            rows = [next(stream) for _ in range(available(n))]
            require(all((z["n"],z["i"])==(n,i) for i,z in enumerate(rows)),"trace keys")
            yield name,n,rows
        require(next(stream,None) is None,"extra traces")


def signed(trace,check=True):
    proof = load(trace/"replay.json")
    audit = load(trace/"audit.json")
    require(audit["queries"]==9098 and audit["summary_sha256"]==digest(trace/"summary.json")
            and audit["replay_sha256"]==digest(trace/"replay.json"),"unverified F632")
    for name,doc in proof.items():
        require(all(digest(trace/name/f)==h for f,h in doc["files"].items()),"trace changes")
    # Hash visible results and costs, excluding wall times so fresh F632 outputs qualify.
    h = sha256()
    for name,n,rows in traces(trace):
        for row in rows:
            h.update(json.dumps([name,n,row["i"],[
                [row[a][k] for k in ("ranking","scores","reads")] for a in ("Time","Near","Dual")]],
                separators=(",",":"),allow_nan=False).encode())
    if check:
        require(h.hexdigest()==PIN, "different routes")
    return h.hexdigest()


def controls(gate):
    for n,k in ((934,"endpoint"),(766,"prefix")):
        pi,toss = orders(n)
        for seq,coin in zip(pi,toss):
            require(np.array_equal(np.sort(seq),np.arange(n)), "permutation")
            scores = np.random.default_rng(11).random((n,4))
            mask = schedule(scores,seq,coin)
            require((mask.sum(1)==n//2).all(), "quota")
        gate.passed("budget",k,n//2)
    gate.passed("budget","orders",SCHEDULES)
    # Put an unambiguous low, small-gap item first on every pair.
    fixture = np.tile([[.1,.1,.05,0],[.8,.2,.1,0]],(64,1))
    mask = schedule(fixture,np.arange(128),np.ones(64))[0]
    require(mask[::2].sum()==64 and mask[1::2].sum()==0,"planted sign")
    gate.passed("direction","intact",64)
    # Reverse the score stream as well as the payoff. Discard the cold
    # first pair, whose first spend is mandatory for all four rules.
    swapped = np.tile([[.8,.2,.1,0],[.1,.1,.05,0]],(65,1))
    flip = schedule(swapped,np.arange(130),np.ones(65))[:4,2:]
    require(flip[:2,1::2].all() and flip[2:,::2].all() and
            not flip[:2,::2].any() and not flip[2:,1::2].any(),"reversed schedule")
    tie = schedule(np.ones_like(swapped),np.arange(130),np.ones(65))[:4,2:]
    require(not tie[:,::2].any() and tie[:,1::2].all(),"strict threshold")
    gate.passed("direction","reverse",64)


def hidden(scores):
    """At every step compare real streaming decisions to isolated prefix replays."""
    # A full scheduler gets poisoned hidden fields in the same row structure.
    n = len(scores)
    seq,coins = orders(n)
    seq,coins = seq[0],coins[0]
    expected = schedule(scores,seq,coins)
    records = [dict(first=z.copy(),extra=[],support=[]) for z in scores]
    gate = Rolling()
    for j,i in enumerate(seq):
        r = records[i]
        r["extra"] = r["support"] = [-1]
        # First-arrival decisions have no second scores or label argument.
        got = gate.observe(r["first"])
        require(np.array_equal(got,expected[:4,i]),"hidden variables")
        other = Rolling()
        # Reconstruct from at most 64 prior observations and the current pair.
        start = max(0,(j//2)*2-64)
        for k in seq[start:j+1]:
            earlier = other.observe(scores[k])
        require(got==earlier,"future changed prefix")
    return n


def qualify(prior,trace,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    gate = Setup(out,spec)
    proof = signed(trace)
    x,cues,panel = inputs(prior)
    examples(panel)
    for g,count in GROUPS.items():
        gate.passed("cases",g,count)
    ref = reference(prior)
    pos = {name:np.argsort(o) for name,o in placements().items()}
    count = 0
    for name,n,rows in traces(trace):
        for i,r in enumerate(rows):
            seen = {}
            for a in ("Time","Near"):
                ids = r[a]["ranking"]
                require(len(set(ids))==4 and r[a]["reads"]==352+94*SIZES.index(n)
                        and np.max(pos[name][ids])<n and
                        np.array_equal(dot(x[ids],cues[i]),r[a]["scores"]),"score or work")
                seen.update(zip(ids,r[a]["scores"]))
            both = sorted(seen,key=lambda v:(-seen[v],pos[name][v]))[:4]
            require(r["Dual"]["ranking"]==both and r["Dual"]["reads"]==2*r["Time"]["reads"],
                    "fusion")
        count += len(rows)
        if name=="original" and n==SIZES[-1]:
            m = hidden([r["Time"]["scores"] for r in rows])
            for k in ("hidden","future"):
                gate.passed("scope",k,m)
            sample = {i:p["support"][0] for i,p in enumerate(panel) if p["group"]=="old"
                      and p["support"][0] in ref[n,i]["Flat"]["ranking"]}
            hits = [sum(t in rows[i][a]["ranking"] for i,t in sample.items()) for a in ("Time","Dual")]
            require([len(sample),*hits]==[580,267,381],"changed originals")
            for k,v in zip(("exact","solo","joint","expected"),[len(sample),*hits,sum(hits)//2]):
                gate.passed("baseline",k,v)
    require(count==9098,"coverage")
    gate.passed("trace","requests",count)
    gate.passed("trace","paths",2*count)
    controls(gate)
    gate.finish(trace=proof)


if __name__=="__main__":
    prior,trace,out,spec = map(Path,sys.argv[2:])
    if sys.argv[1]=="check":
        qualify(prior,trace,out,spec)
    else:
        require(sys.argv[1]=="verify","unknown action")
        require(verify(out,spec)["trace"]==signed(trace),"changed permissions input")
        inputs(prior)
        reference(prior)
