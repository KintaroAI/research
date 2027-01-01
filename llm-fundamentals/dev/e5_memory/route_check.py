"""Qualify the real stream, training gradients and the five F619 search paths."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require, save
from .flat import cache
from .model import digest
from .octets import Octets
from .octet_check import reference
from .routing import ARMS, Merger, SEED, search
from .route_data import control
from .route_learn import dataset, partition, objectives
from .test_quads import Bank
from .verify_flat import cases, DIGESTS
from .verify_route import means


def constructed(arm, bank):
    a = Octets(bank)
    for i in range(len(bank.rows)):
        a.observe(str(i))
    a.flush()
    if arm == 'A':
        stack = [a.summaries,a.messages,a.octets.copy()]
        slots = 1
    else:
        net = Merger(arm).eval()
        stack = net.encode(a.keys[a.order])
        slots = net.slots
        for v,baseline in zip(stack,means(a.keys[a.order])):
            require(np.allclose(v,baseline,atol=1e-6), ("initialization",arm))
    first = [np.minimum.reduceat(a.order,np.arange(0,len(a.order),w*slots)) for w in (2,4,8)]

    def lookup(i,full=False):
        cue = bank.rows[i]
        if arm == "A" and not full:
            a.octets = stack[-1]
            return a.ask(str(i),4)
        return search(a.keys,a.order,a.owners,stack,first,cue,4,slots,full)

    return lookup, a.order, stack, first, slots


def fixtures(arm):
    # 34 octets or 17 double nodes. Rotate the whole top by one node.
    bank = Bank(272)
    ask, order, stack, first, slots = constructed(arm,bank)
    idx = int(order[8*slots*first[-1].argmax()])
    intact = ask(idx)["ranking"][0] == idx+1
    stack[-1][:] = np.roll(stack[-1], slots,axis=0)
    missing = idx+1 not in ask(idx)["ranking"]
    restored = ask(idx,True)["ranking"][0] == idx+1
    tests = []
    for n in [1,2,3,4,7,8,15,16,17,255,*range(256,273)]:
        bank = Bank(n)
        bank.rows[:] = bank.rows[0].copy()
        ask,order,stack,first,slots = constructed(arm,bank)
        got = ask(0)
        # Identical inputs sort in original order. Select the earliest at each tie.
        dots = (n+7)//8 + min(64,(n+3)//4) + min(32,(n+1)//2) + min(16,n)
        tests.append(got == dict(reads=dots,ranking=list(range(1,min(n,4)+1)),candidates=min(n,16)))
    return int(intact)+int(missing)+int(restored), tests


def inputs(work, record):
    info = load(work/"manifest.json")
    authors,content = set(),set()
    for s in ("train","dev","test"):
        x,q,pos = dataset(work,s)
        ids = set(info["articles"][s])
        require(not ids.intersection(authors),"shared article")
        authors.update(ids)
        file = work/(s+".jsonl")
        require(digest(file)==info["provenance"][file.name],"provenance")
        here = set()
        for i,r in enumerate(log(file)):
            require(pos[i]==r["pos"] and r["article"] in ids,s)
            here.update((r["x_sha256"],r["q_sha256"]))
        require(i+1 == len(q) and len(here)==len(q)+len(x) and not content.intersection(here),s)
        content.update(here)
        check = control(x,q,pos)
        require(info["controls"][s]==check,"setup changed")
        n = check["n"]
        record("top-one fraction",s,check["hits"]/n,n)
        record("gain over rotated",s,(check["hits"]-check["rotated"])/n,n)
    require(len(authors)==442,"title coverage")


def gradients(work, record):
    x,q,pos = dataset(work,"train")
    a = partition(x,pos,np.random.default_rng(SEED))[0]
    keys = torch.from_numpy(x[a.ids]).cuda()
    qs = torch.from_numpy(q[a.rows[:128]]).cuda()
    target = torch.from_numpy(a.pos[:128]).cuda()
    details = {}
    for arm in ("B","C","D"):
        torch.manual_seed(SEED)
        model = Merger(arm).cuda()
        stages = model.stack(keys,2)
        # The second loss must reach both the first and second merge.
        loss = objectives(stages,qs,target,qs@keys.T,model.slots)
        for y in stages:
            y.retain_grad()
        loss[1].mean().backward()
        grads = [float(y.grad.norm()) for y in stages]
        weight_grad = float(torch.stack([p.grad.norm() for p in model.parameters()]).norm())
        require(weight_grad>0 and np.isfinite(weight_grad) and keys.grad is None and
                np.array_equal(keys.cpu().numpy(),x[a.ids]),"frozen inputs or absent gradients")
        record("finite nonzero merge gradients",arm,sum(int(np.isfinite(g) and g>0) for g in grads)/2,2)
        details[arm] = dict(grads=grads,weight=weight_grad,losses=loss.detach().tolist())
    return details


def parity(ref,sources,record):
    bank = cache(os.environ["E5_CACHE"])
    require(load(Path(os.environ["E5_CACHE"])/"meta.json")["files"] == load(ref/"qualification.json")["short"],"wrong short cache")
    for panel,expected in DIGESTS.items():
        old = reference(ref/panel,"octets",expected)
        manifest = []
        total, hits = len(old), 0
        for ds,size,case in cases(panel,sources):
            manifest.append([ds,size,case.digest()])
            model = Octets(bank)
            at = 0
            for j,q in enumerate(case.queries,1):
                if at != q.at:
                    for text in case.records[at:q.at]:
                        model.observe(text)
                    model.flush()
                    at = q.at
                got = model.ask(q.text,4)
                row = old.pop((ds,size,case.id,j))
                hits += int(row["at"] == at and all(got[k]==row[k] for k in ("reads","ranking","candidates")))
        require(not old and sha256(json.dumps(manifest,separators=(",",":")).encode()).hexdigest()==expected,panel)
        record("F618 parity",panel,hits/total,total)


def run(work,sources,ref,out,spec):
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/"qualification.json").exists(),"new output required")
    rows = []
    def record(metric,group,value,count):
        print(group,metric,value,count,flush=True)
        rows.append(dict(metric=metric,group=group,value=value,count=count))
    inputs(work,record)
    for arm in ARMS:
        damage, tests = fixtures(arm)
        record("planted, damaged and restored",arm,damage/3,3)
        record("correct boundary and tie costs",arm,sum(tests)/len(tests),len(tests))
    details = gradients(work,record)
    parity(ref,sources,record)
    save(out/"qualification.json",dict(spec_sha256=digest(spec),observations=rows,
         grad_check=details,manifest=digest(work/"manifest.json"),digests=DIGESTS))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
