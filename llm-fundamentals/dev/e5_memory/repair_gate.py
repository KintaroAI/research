"""F621. Validate the three mechanisms before fitting L and M."""
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require, save
from .flat import dot, rank
from .geometry import RUN, inputs as frozen, histories
from .model import digest
from .repair import reference, builders
from .repair_learn import (dataset, partition, schedule, evaluate, layout, layouts,
                           moment_loss, objective, Merger, SEED)
from .route_check import inputs
from .routing import search
from .test_quads import Bank
from .verify_route import descend, SYSTEMS
from memory_eval import longmemeval


def objective_checks():
    choices = np.repeat([0,1,2],[85,85,86])
    ids,owner = layout(choices)
    offset = 0
    for j,depth in enumerate(choices):
        width = 2**depth
        for i in range(4*j,4*j+4,width):
            require(np.all(owner[i:i+width]==offset) and
                    ids[offset]==[0,1024,1536][depth]+i//width,"mixed target")
            offset += 1
    damaged = choices.copy()
    damaged[3] = 1
    try:
        layout(damaged)
    except ValueError:
        pass
    else:
        raise ValueError("incorrect mixture accepted")
    labels = np.arange(1024)
    # Plant a unique highest leaf for every position and independently
    # group the maxima. A row shift must spoil the annotation.
    logits = np.zeros((1024,len(ids)),dtype=bool)
    logits[labels,owner] = True
    grouped = np.eye(1024,dtype=bool)
    other = np.logical_or.reduceat(grouped,np.r_[0,np.flatnonzero(np.diff(owner))+1],axis=1)
    # The original bank sorts by depth. This fixture has depth-sorted quartets.
    require(np.array_equal(logits,other) and not np.array_equal(logits,np.roll(logits,4,axis=0)),
            "damaged target control")
    x = torch.eye(8)
    require(moment_loss(x,[x,x.flip(0)])==0 and moment_loss(x,[x+1,x])>0 and
            moment_loss(x,[2*x-x.mean(0),x])>0, "center or spread ignored")
    return {"coverage":len(owner),"labels":len(owner),"damaged":2,"moments":3}


def gradients(work,base,record):
    train,valid = dataset(work,"train"),dataset(work,"dev")
    stream,signature = schedule(train)
    require(signature==base["stream_sha256"], "archive stream")
    record("pinned","F619 schedule",1.,len(stream[1]))
    groups = partition(valid[0],valid[2],np.random.default_rng(SEED+1))
    fixed = tuple(torch.from_numpy(x).cuda() for x in layouts(len(groups),6211))
    indices,trial,rows,pos = stream
    x,q = (torch.from_numpy(v).cuda() for v in train[:2])
    k = x[indices[trial[0]]]
    old = k.clone()
    mix = tuple(torch.from_numpy(v[0]).cuda() for v in layouts(1,6210))
    detail = {}
    for a in ("L","M"):
        torch.manual_seed(SEED)
        net = Merger("C").cuda()
        stats = evaluate(a,net,valid,groups,fixed)
        require(abs(stats["mean"]-base["arms"]["C"]["initial"])<1e-6, "initial loss")
        stages = net.stack(k,2)
        main,extra,total = objective(a,k,stages,q[rows[0]],pos[0],mix)
        aux = torch.autograd.grad(extra,stages,retain_graph=True)
        grad = torch.autograd.grad(total,stages,retain_graph=True)
        total.backward()
        norm = float(torch.stack([p.grad.norm() for p in net.parameters()]).norm())
        levels = [[float(g.norm()) for g in grads] for grads in (aux,grad)]
        require(np.isfinite([norm,float(total.detach())]).all() and norm>0 and
                np.isfinite(levels).all() and np.min(levels)>0 and torch.equal(k,old)
                and k.grad is None and not k.requires_grad and not q.requires_grad, "learning signal")
        record("finite gradients",a,1.,2)
        detail[a]=dict(initial=stats,gradients=levels,parameter_gradient=norm)
    record("pinned","initial loss",1.,2)
    return detail


def check_route(x,order,q,stack):
    n=len(x)
    first=[np.minimum.reduceat(order,np.arange(0,n,w)) for w in (2,4,8)]
    owners=np.arange(1,n+1)
    keys=x[order.argsort()]
    target=rank(np.arange(n),dot(keys,q),owners,4)
    full=search(keys,order,owners,stack,first,q,4,1,True)
    require(full["ranking"]==target and full["candidates"]==n,"flat opening")
    visited,trace=descend(order.tolist(),stack,q,1)
    chosen=np.array(sorted(visited[-1]))
    predicted=search(keys,order,owners,stack,first,q,4,1)
    require(predicted["ranking"]==rank(chosen,dot(keys[chosen],q),owners,4)
            and predicted["reads"]==sum(trace[k+"_reads"] for k in ("top","middle","bottom","leaf"))
            and predicted["candidates"]==len(chosen), "boundary or tie")
    return visited, predicted, first


def check(work,sources,out,spec):
    require(not (out/"qualification.json").exists(),"choose new destination")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    records=[]
    def record(metric,group,value,count):
        records.append(dict(metric=metric,group=group,value=value,count=count))
        print(metric,group,value,count,flush=True)
    base = reference()
    require(digest(work/"manifest.json")==base["manifest"],"archive manifest")
    inputs(work,record)
    for group,n in objective_checks().items():
        record("objective",group,1.,n)
    bank,sizes,tails,_,_ = frozen(Path(os.environ["E5_CACHE"]),work)
    models = builders(original_only=True)
    record("pinned","F619 checkpoint",1.,1)
    record("pinned","F615 vectors",1.,3)
    ns = [1,2,3,4,7,8,15,16,17,255,*range(256,273)]
    for n in ns:
        b=Bank(n)
        b.rows[:] = b.rows[0].copy()
        for arm,make in models.items():
            check_route(b.rows,np.arange(n),b.rows[0],make(b.rows))
    for a in models:
        record("partial and tied",a,1.,len(ns))
    extremes = sorted(tails,key=lambda k:tails[k]["rank"])
    chosen = {extremes[0],extremes[-1]}
    chosen.update(min(k for k,n in sizes.items() if n%16==i) for i in (0,4))
    wanted = {c.id:c for c in longmemeval.load(sources/"longmemeval/longmemeval_s_cleaned.json")
              if c.id in chosen}
    baseline = {(r["case"],r["system"]):r for r in log(RUN/"public/queries.jsonl")
                if r["dataset"]=="longmemeval" and r["case"] in chosen}
    for k,x,q,order in histories(sources,bank,sizes,chosen):
        stacks = {a:f(x) for a,f in models.items()}
        expected = [*stacks["C"][:2],stacks["A"][2]]
        require(all(np.array_equal(v,w) for v,w in zip(stacks["H"],expected)),"hybrid layers")
        visits={}
        for a,stack in stacks.items():
            visits[a],_,first=check_route(x,order,q[0],stack)
            if a in ("A","C"):
                # Membership, reads and selected original session addresses.
                case = wanted[k]
                cue, = case.queries
                owners = np.repeat(np.arange(1,cue.at+1),[len(bank.get(s)) for s in case.records[:cue.at]])
                got=search(x[order.argsort()],order,owners,stack,first,q[0],4,1)
                old = baseline[k,SYSTEMS[a]]
                require(all(v==old[key] for key,v in got.items()),("F619",k,a))
        require(visits["H"][0]==visits["A"][0],"different top")
    for a in models:
        for label in ("reference","full opening"):
            record(label,a,1.,len(chosen))
    grad = gradients(work,base,record)
    out.mkdir(exist_ok=True,parents=True)
    save(out/"qualification.json",dict(spec_sha256=digest(spec),manifest=base["manifest"],
        observations=records,gradients=grad,public=sorted(chosen)))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
