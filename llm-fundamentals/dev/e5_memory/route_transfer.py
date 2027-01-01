"""F619. Test source routing and best-flat-leaf survival at a previously unseen depth.

The independent-level measurements sort all scores for diagnosis only. The live
retrieval budget includes just the reachable nodes. A test question is assigned
once even when some distractors fill more than one archive.
"""
from pathlib import Path
import sys
import numpy as np

from .audit import require, load, save
from .model import digest
from .routing import ARMS, load_merger, SEED
from .route_learn import SIZE, dataset, partition
from .verify_route import means


def best(scores, priority, width):
    tie = np.broadcast_to(priority, scores.shape)
    return np.lexsort((tie,-scores),axis=1)[:,:width]


def cover(chosen, indices, widths):
    return (chosen == (indices//widths)[:,None]).any(axis=1)


def consider(stages, slots, query, gold, peak, index, fine):
    m = len(gold)
    scores = []
    direct, direct_best, direct16, direct16_best = [],[],[],[]
    for j, embeddings in enumerate(stages):
        width = (2<<j)*slots
        keep = (8<<j)//slots
        dots = np.einsum("ik,jk->ij",query,embeddings,dtype=np.float64)
        matrix = dots.reshape(m,-1,slots).max(axis=2)
        priority = index.reshape(-1,width).min(axis=1)
        scores.append((matrix,width,keep,priority))
        chosen = best(matrix,priority,keep)
        direct.append(cover(chosen,gold,width))
        direct_best.append(cover(chosen,peak,width))
        # A constant 16 eligible leaves, to separate a larger nominal beam
        # from the effect of another compression step.
        direct16.append(cover(chosen[:,:16//width],gold,width))
        direct16_best.append(cover(chosen[:,:16//width],peak,width))
    route, route_best = [],[]
    active = None
    for matrix,width,keep,priority in reversed(scores):
        if active is None:
            selected = best(matrix,priority,keep)
        else:
            eligible = (2*active[:,:,None]+np.arange(2)).reshape(m,-1)
            take = best(np.take_along_axis(matrix,eligible,axis=1),priority[eligible],keep)
            selected = np.take_along_axis(eligible,take,axis=1)
        route.append(cover(selected,gold,width))
        route_best.append(cover(selected,peak,width))
        active = selected
    visible = (active[:,:,None]*width+np.arange(width)).reshape(m,-1)
    take = best(np.take_along_axis(fine,visible,axis=1),index[visible],4)
    result = np.take_along_axis(visible,take,axis=1)
    require(np.array_equal(route_best[-1],result[:,0]==peak),"best flat leaf")
    return dict(direct=np.stack(direct,1),direct_best=np.stack(direct_best,1),
                direct16=np.stack(direct16,1),direct16_best=np.stack(direct16_best,1),
                route=np.stack(route,1),route_best=np.stack(route_best,1),ranking=result)


def delta(hit, reference, article):
    # Cluster bootstrap within the 44 reserved articles. Repeated fillers
    # and shared candidates can also couple questions across articles.
    _, group = np.unique(article,return_inverse=True)
    n = len(hit)
    shift = hit.astype(int)-reference.astype(int)
    totals = np.bincount(group,weights=shift)
    sizes = np.bincount(group)
    draws = np.random.default_rng(SEED).integers(0,len(totals),(20000,len(totals)))
    diff = totals[draws].sum(1)/sizes[draws].sum(1)
    return dict(kept=int((hit & reference).sum()),gained=int((shift>0).sum()),
                lost=int((shift<0).sum()),net=int(shift.sum()),change_pp=100*float(shift.mean()),
                ci95_pp=(np.quantile(diff,[.025,.975])*100).tolist(),n=n)


def report(out, arrays, x, pos, articles, archives):
    meta = dict(questions=len(pos),articles=len(np.unique(articles)),windows=len(x),
                archives=len(archives),archive_size=SIZE,arms={})
    flat_ok = (arrays["flat"]==pos[:,None]).any(1)
    meta.update(flat_all=int(flat_ok.sum()),flat_first=int((arrays["flat"][:,0]==pos).sum()))
    win = {a:(arrays[a+"_ranking"]==pos[:,None]).any(1) for a in ARMS}
    for arm in ARMS:
        rank = arrays[arm+"_ranking"]
        counts = {k:arrays[arm+"_"+k].sum(0).tolist()
                  for k in ("direct","direct_best","route","route_best","direct16","direct16_best")}
        match = win[arm]
        ref = "D0" if arm.startswith("D") else "A"
        counts.update(reference=ref,complete=int(match.sum()),first=int((rank[:,0]==pos).sum()),
                      peak=int((rank[:,0]==arrays["flat"][:,0]).sum()),
                      vs=delta(match,win[ref],articles[pos]),vs_A=delta(match,win["A"],articles[pos]),
                      retained_flat=int((flat_ok & match).sum()))
        meta["arms"][arm] = counts
        print(arm,counts["direct"],counts["route"],counts["complete"],counts["vs"],flush=True)
    save(out/"transfer.json",meta)


def run(work,out):
    training = load(out/"training.json")
    require(training["manifest"]==digest(work/"manifest.json"),"different training set")
    x,q,pos = dataset(work,"test")
    with np.load(work/"test.npz") as z:
        articles = z["article"]
    models = {arm:load_merger(arm) for arm in ARMS[1:]}
    archives = partition(x,pos,np.random.default_rng(SEED+2))
    raw = np.random.default_rng(SEED+2).permutation(len(x))
    arrays = {"flat":np.full((len(q),4),-1,dtype=np.int64)}
    for i,a in enumerate(archives):
        original = np.take(raw,np.arange(i*SIZE,(i+1)*SIZE),mode="wrap")
        reverse = np.full(len(x),-1)
        reverse[original] = np.arange(SIZE)
        index = reverse[a.ids]
        require(np.array_equal(np.sort(index),np.arange(SIZE)),"order")
        keys = x[a.ids]
        stacks = {"A":means(keys),**{name:m(keys) for name,m in models.items()}}
        for start in range(0,len(a.rows),256):
            rows = a.rows[start:start+256]
            gold = a.pos[start:start+256]
            queries = q[rows]
            fine = np.einsum("ik,jk->ij",queries,keys,dtype=np.float64)
            flat = best(fine,index,4)
            arrays["flat"][rows] = a.ids[flat]
            for arm,stack in stacks.items():
                result = consider(stack,2 if arm.startswith("D") else 1,queries,gold,flat[:,0],index,fine)
                result["ranking"] = a.ids[result["ranking"]]
                for k,v in result.items():
                    name = arm+"_"+k
                    if name not in arrays:
                        arrays[name] = np.zeros((len(q),v.shape[1]),dtype=v.dtype)
                    arrays[name][rows] = v
    require((arrays["flat"]>=0).all(),"missing held-out rankings")
    np.savez(out/"transfer.npz",**arrays)
    report(out,arrays,x,pos,articles,archives)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
