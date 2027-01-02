"""F657. Hold J and S summary trees fixed and choose the scorer at each cut."""
from itertools import product
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .latent_context import MANIFEST, audit_contexts, contexts
from .model import digest
from .repair import frozen
from .route_learn import dataset, partition, SIZE
from .route_transfer import best
from .routing import SEED

PATHS = tuple(map("".join,product("JS",repeat=3)))
WIDTH = (8,4,2)
KEEP = (32,16,8)
PINS = dict(zip(("audit.json","training.json","transfer.npz","transfer.json","J.pt","S.pt"),
    ("09ec1c354e0076555afb8e8bd645de0e28eaae72dab7af5f2e96c79a34a0d4b7",
     "5dbce5a354455c293b83203043f4ffdb302fe171c247251122c8f47b8f7f1cc8",
     "9b83e4eaa0fe4efe32e04d3356c57a23dac403c1f57d3528df3690982e68c145",
     "a6df066da0b433c96861903834521e421f6e2ee0c3d584f05f07db8c9e4a7431",
     "244fa58bab0d1d018c3f7ebd90f3fc8fbee43b8478bddbe9971485271d441e7e",
     "cf000507cd368cfd88fa920ca24425e8a8cb73dd2cbc348bbdb064ea14a52d54"),strict=True))


def sources(work,latent):
    require(digest(work/"manifest.json")==MANIFEST and all(digest(latent/f)==h
            for f,h in PINS.items()),"F625 or article source drift")
    meta = load(work/"manifest.json")["articles"]
    a,b,c = (set(meta[k]) for k in ("train","dev","test"))
    require(len(a|b|c)==sum(map(len,(a,b,c)))==442 and len(c)==44,
            "overlapping articles")
    return load(latent/"training.json")


def select(values,order,previous,keep):
    """Scores outside the selected parents must not affect a later selection."""
    if previous is None:
        return best(values,order,keep)
    rows = np.arange(len(values))[:,None]
    ids = (previous[:,:,None]*2+[0,1]).reshape(len(values),-1)
    local = best(values[rows,ids],order[ids],keep)
    return ids[rows,local]


def descend(table,path):
    """The only inputs here are scores, local addresses and tie priorities."""
    prior = None
    result = []
    for a,w,k in zip(path,WIDTH,KEEP,strict=True):
        priority = table["order"].reshape(-1,w).min(1)
        prior = select(table[a+str(w)],priority,prior,k)
        result.append(prior)
    leaves = select(table["fine"],table["order"],prior,4)
    return result+[table["ids"][leaves]]


def fixtures():
    # Constant scores sort by priority. Inflate every ineligible child and
    # leaf score. The same winners must remain on the recorded path.
    table = dict(order=np.arange(SIZE)[::-1],ids=np.arange(SIZE),fine=np.zeros((2,SIZE)))
    for w in WIDTH:
        table["J"+str(w)] = np.zeros((2,SIZE//w))
    ref = descend(table,"JJJ")
    require(all(np.array_equal(rows[0],np.arange(SIZE//w-1,SIZE//w-k-1,-1))
                for w,k,rows in zip((*WIDTH,1),(*KEEP,4),ref,strict=True)),"priority at ties")
    for k,name in enumerate(("J4","J2","fine")):
        table[name][:,:-2*KEEP[k]] = 1.e6
    require(all(np.array_equal(a,b) for a,b in zip(ref,descend(table,"JJJ"),strict=True)),
            "escaped eligible children")
    table["J8"][0,0] = 1.
    require(0 in descend(table,"JJJ")[0][0] and 0 not in ref[0][0],"unresponsive cut")


def make_table(x,q,models,g,order):
    original = x[g.ids]
    cues = q[g.rows]
    def scores(v):
        return np.einsum("ik,jk->ij",cues,v,dtype=np.float64)
    bank = dict(fine=scores(original),ids=g.ids,order=order)
    for a,net in models.items():
        stack = net.encode(original)
        for w,v in zip(WIDTH,reversed(stack),strict=True):
            require(v.shape==(SIZE//w,768) and v.dtype==np.float32 and
                    np.max(np.abs(np.linalg.norm(v,axis=1)-1.))<1.e-5,(a,w,"shape"))
            bank[a+str(w)] = scores(v)
    require(np.array_equal(original,x[g.ids]) and all(np.isfinite(v).all() for v in bank.values()),
            "embedding or score drift")
    return bank


def replay(g,bank,ref):
    flat = best(bank["fine"],bank["order"],4)
    require(np.array_equal(bank["ids"][flat],ref["flat"][g.rows]),"flat ranking")
    for a in "JS":
        result = descend(bank,a*3)
        ok = np.stack([(v==g.pos[:,None]//w).any(1) for v,w in zip(result[:3],WIDTH,strict=True)],1)
        require(np.array_equal(result[0],ref[a+"_top"][g.rows]) and
                np.array_equal(ok,ref[a+"_route"][g.rows]) and
                np.array_equal(result[-1],ref[a+"_ranking"][g.rows]),(a,"original F625"))
        for j,w in enumerate(WIDTH):
            ids = best(bank[a+str(w)],bank["order"].reshape(-1,w).min(1),16//w)
            success = (ids==g.pos[:,None]//w).any(1)
            require(np.array_equal(success,ref[a+"_direct16"][g.rows,2-j]),"independent depth")


def gate(work,latent,out):
    fixtures()
    meta = sources(work,latent)
    models = {k:frozen(latent,k,meta) for k in "JS"}
    for split in ("train","dev","test"):
        audit_contexts(work,split,contexts(work,split))
    x,q,pos = dataset(work,"test")
    with np.load(work/"test.npz") as z:
        article = z["article"][pos]
    require(len(x)==2654 and len(q)==8439 and len(set(article))==44,"test coverage")
    groups = partition(x,pos,np.random.default_rng(SEED+2))
    shuffle = np.random.default_rng(SEED+2).permutation(len(x))
    files = {}
    with np.load(latent/"transfer.npz") as ref:
        for i,g in enumerate(groups):
            perm = np.take(shuffle,np.arange(i*SIZE,(i+1)*SIZE),mode="wrap")
            order = np.full(len(x),-1)
            order[perm] = np.arange(SIZE)
            require(np.array_equal(np.sort(order[g.ids]),np.arange(SIZE)),"archive ordering")
            bank = make_table(x,q,models,g,order[g.ids])
            replay(g,bank,ref)
            path = out/f"archive{i}.npz"
            np.savez(path,**bank)
            files[path.name] = digest(path)
        flat = int((ref["flat"]==pos[:,None]).any(1).sum())
        endpoints = {a:int((ref[a+"_ranking"]==pos[:,None]).any(1).sum()) for a in "JS"}
        require(flat==8154 and endpoints=={"J":7948,"S":7913},"earlier counts")
    save(out/"articles_gate.json",dict(flat=flat,endpoints=endpoints,files=files,pins=PINS,
                                      counts=[len(g.rows) for g in groups],articles=44))
    print("F625 article rankings and routing reproduced",flat,endpoints,flush=True)


def test(work,latent,out):
    sources(work,latent)
    gate = load(out/"articles_gate.json")
    for name,h in gate["files"].items():
        path = out/name
        require(digest(path)==h,"changed score bank")
        with np.load(path) as f:
            table = dict(f)
        paths = {key:descend(table,key) for key in PATHS}
        for a in PATHS:
            for b in PATHS:
                for j in range(3):
                    if a[:j+1]==b[:j+1]:
                        require(np.array_equal(paths[a][j],paths[b][j]),"prefix drift")
        np.savez(out/("walk_"+name),**{k+str(j):v for k,steps in paths.items()
                for j,v in enumerate(steps)})
    print("All eight paths recorded for three archives",flush=True)


if __name__=="__main__":
    {"gate":gate,"test":test}[sys.argv[1]](*map(Path,sys.argv[2:]))
