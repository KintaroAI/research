"""F624. Data, prefix and route checks before the online scaling comparison."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from .audit import load, log, require
from .campaign import Setup, verify
from .model import digest
from .growth import ARMS, CHUNK, D, Forest, exact, work
from .growth_data import prepare, verify_sources


FILES = ("stream.npy","cues.npy","panel.json","windows.jsonl")
HASHES = (
    "b4a900e53e0aa71e9c06806a8492ee2f1a48d0154a9c93214cbaff6601977283",
    "9544ed2fe483df31a27e7ee7f4930f9b6a71e422ad723222800207e34b6946d0",
    "9f4b7c015987a4ae9fcb5b3c81fa65dd37221043bc873d914dac0291dc24d8e7",
    "7447875317dc9fa2b8d15fae13515208056a6caf4f424654b3e4bbcbf72dc68a",
)
LENGTHS = [1,2,3,4,15,16,17,30,31,32,33,34,62,63,64,65,127,128,129,255,256,257,511,512,513]


def complete(ranking, targets):
    return bool(targets) and set(targets)<=set(ranking[:4])


def inputs(out):
    require(tuple(digest(out/f) for f in FILES)==HASHES, "changed panel")
    x, cues = [np.load(out/name, mmap_mode="r") for name in FILES[:2]]
    panel = load(out/FILES[2])
    require(x.shape==(131072,D) and cues.shape==(934,D) and len(panel)==len(cues), "panel shape")
    return x,cues,panel


def coverage(tree):
    """Audit that every original is covered once at this instant."""
    ids = []
    for level in reversed(tree.levels):
        ids = list(level.waiting)+ids
        if level is tree.levels[0]:
            break
        ids = [int(j) for i in ids for j in level.meta[i//CHUNK][i%CHUNK,:2]]
    require(sorted(ids)==list(range(tree.n)), "root coverage")


def ragged(arm):
    data = np.zeros((max(LENGTHS),D),np.float32)
    data[:,0] = 1
    tree = Forest(arm)
    old = []
    for n,v in enumerate(data,1):
        tree.insert(v)
        if n not in LENGTHS:
            continue
        expect = work(n,arm=="Near")
        coverage(tree)
        require([len(t.waiting) for t in tree.levels]==expect["roots"], "root counts")
        full = tree.query(v,exhaustive=True)
        r = tree.query(v)
        require(r["ranking"]==full["ranking"]==exact(data[:n],v)["ranking"] and
                r["reads"]==expect["reads"] and full["reads"]==sum(expect["levels"]),
                ("tie",n,arm))
        old.append((tree.seals(),tree.roots(),r))
    for seals,roots,r in old:
        tree.verify(seals)
        require(tree.query(data[0],roots)==r,"changed prior query")


def damage(arm):
    """Spoil one parent score while retaining every original leaf."""
    tree = Forest(arm)
    x = np.eye(2,D,dtype=np.float32)
    for j in range(64):
        tree.insert(x[int(j!=0)])
    require(tree.query(x[0])["ranking"][0]==0,"planted source")
    before = tree.seals()
    tree.levels[1].vector(0)[:] *= -1
    require(0 not in tree.query(x[0])["ranking"] and
            0 in tree.query(x[0],exhaustive=True)["ranking"],"damaged path")
    try:
        tree.verify(before)
    except ValueError:
        return
    raise ValueError("corruption missed")


def real(arm,x,cues):
    tree, states = Forest(arm), []
    for n,v in enumerate(x[:1024],1):
        tree.insert(v)
        if n not in (33,127,513,1024):
            continue
        coverage(tree)
        q = cues[len(states)]
        ref = exact(x[:n],q)
        require(tree.query(q,exhaustive=True)["ranking"]==ref["ranking"], "flat disagreement")
        states.append((tree.seals(),tree.roots(),q,tree.query(q)))
    for seals,roots,q,r in states:
        tree.verify(seals)
        require(tree.query(q,roots)==r, "causal prefix")
    return len(states)


def qualify(short,workdir,sources,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not any((out/f).exists() for f in FILES+("qualification.json",)), "new directory")
    gate = Setup(out,spec)
    for k,n in verify_sources(short,workdir,sources).items():
        gate.passed("frozen",k,n)
    counts = prepare(short,workdir,sources,out)
    x,cues,panel = inputs(out)
    for matrix in (x,cues):
        for i in range(0,len(matrix),4096):
            require(np.max(abs(np.linalg.norm(matrix[i:i+4096],axis=1)-1))<1.e-5,"unit vectors")
    require(len({v["sha256"] for v in log(out/"windows.jsonl")})==len(x),"duplicate windows")
    for k,n in counts.items():
        gate.passed("stream",k,n)
    groups, first = Counter(), {}
    for i,row in enumerate(panel):
        group, ids = row["group"],row["support"]
        limit = len(x) if group=="newer" else 1024
        require(0< len(ids)<=4 and len(set(ids))==len(ids) and all(0<=k<limit for k in ids),
                ("visibility",i))
        decoys = [k for k in range(8) if k not in ids]
        require(complete(ids+decoys,ids) and not complete(ids[:-1]+decoys,ids), ("readout",i))
        groups[group] += 1
        if group=="old":
            first.setdefault(ids[0],i)
    for k,v in groups.items():
        gate.passed("gold and damaged",k,v)
    targets = list(first)
    require(len(targets)==192,"distinct targets")
    control = [exact(x[:1024],cues[i])["ranking"] for i in first.values()]
    good = sum(t in r for t,r in zip(targets,control))
    bad = sum(t in r for t,r in zip(targets[1:]+targets[:1],control))
    print("flat vs rotated",good,bad,flush=True)
    articles = {k:panel[v]["article"] for k,v in first.items()}
    near = targets[1:]+targets[:1]
    same = sum(articles[k]==articles[l] for k,l in zip(targets,near))
    related = sum(articles[k]==articles[l] and l in r for k,l,r in zip(targets,near,control))
    require((good,bad,same)==(190,69,149),"changed initial failure")
    gate.passed("instrument","diagnosis",len(first))
    ordered = sorted(targets,key=lambda k:(articles[k],first[k]))
    shift = len(ordered)//2
    swapped = dict(zip(ordered,ordered[shift:]+ordered[:shift]))
    require(set(swapped.values())==set(targets) and
            all(articles[k]!=articles[l] for k,l in swapped.items()),"related target")
    gate.passed("instrument","disjoint",len(first))
    rotated = sum(swapped[k] in r for k,r in zip(targets,control))
    pairs = [l in r for k,r in zip(targets,control) for l in targets if articles[k]!=articles[l]]
    print("same-article hits",related,"half rotation",rotated,
          "all other articles",sum(pairs),len(pairs),flush=True)
    require(good>=.8*len(first) and rotated<=.05*len(first) and sum(pairs)<=.05*len(pairs),
            "cross-article control failed")
    gate.passed("instrument","all_cross",len(pairs))
    independent = np.argsort(-(cues[list(first.values())].astype(np.float64) @
                               x[:1024].astype(np.float64).T),axis=1,kind="stable")[:,:4]
    require(independent.tolist()==control,"full ranking disagrees")
    gate.passed("instrument","independent",len(first))
    for name in ("intact","rotated"):
        gate.passed("exact",name,len(first))
    for arm in ARMS:
        damage(arm)
        gate.passed("damage",arm,1)
        ragged(arm)
        gate.passed("ragged",arm,len(LENGTHS))
        gate.passed("real",arm,real(arm,x,cues))
        gate.passed("causality",arm,1)
    gate.finish(FILES,flat=good,adjacent=bad,same=same,related_hits=related,
                rotated=rotated,cross_hits=sum(pairs),cross_pairs=len(pairs),counts=counts)


if __name__=="__main__":
    action = sys.argv[1]
    short,workdir,sources,out,spec = map(Path,sys.argv[2:])
    require(action in ("check","verify"), "check or verify")
    if action=="check":
        qualify(short,workdir,sources,out,spec)
    else:
        verify_sources(short,workdir,sources)
        verify(out,spec)
