"""F625 qualification. Never optimize on the article or conversation checks."""
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require
from .budget_gate import SHORT
from .campaign import Setup, verify
from .flat import cache, dot, rank
from .geometry import centered, spectrum
from .latent_context import MANIFEST, contexts, audit_contexts
from .latent_fit import TRAIN, center, encode, init, objective, stream_ids
from .latent_open import REFS, original, parity
from .middle import prior
from .middle_gate import ARCHIVE
from .model import digest
from .repair import reference
from .route_check import inputs as split_checks
from .route_learn import SEED, dataset, partition, schedule, validation
from .routing import search
from .trial_open import History, evaluate
from .verify_flat import cases

L_META = "e07517810ec31a06e3cd028c6afe012a4bbce5ab01cee797a503ffd04af42394"
INPUTS = {"train":"8cbffea201e2fdacf4a15e19171f25e0c246b406ae6f0ae8923153a435b4cdb8",
          "dev":"2c338011a7d11b73e337aba373bcc042d7f8544c749425acac2ac3b211d4ae9c",
          "test":"11c9df611d0e0d99c4f6069effc13fe579119d01d63ec2b9a8e099a9f3cb6af8"}


def pinned(work):
    require(digest(work/"manifest.json")==MANIFEST==reference()["manifest"],"article inputs")
    meta = load(work/"manifest.json")
    files = meta["files"]|meta["provenance"]
    require(len(files)==6 and all(digest(work/k)==v for k,v in files.items()),"article data")
    require(all(digest(prior()/k)==v for k,v in ARCHIVE.items()),"F621 archive")
    require(prior().resolve()==Path(os.environ["REPAIR_MODELS"]).resolve() and
            digest(prior()/"training.json")==L_META, "L revision")
    path = Path(os.environ["E5_CACHE"])
    info = load(path/"meta.json")
    require(info["files"]==SHORT and (info["width"],info["overlap"])==(120,8),"short inputs")
    return cache(str(path)),original()


def known(x,idx,mu):
    y,z = [x[idx[:,j]].astype(np.float64)-mu for j in (4,5)]
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    z /= np.linalg.norm(z,axis=1,keepdims=True)
    diff = np.einsum("ij,ij->i",y-z,y)
    require(np.min(diff)>1e-6 and np.all(np.einsum("ij,ij->i",z-y,z)>1e-6),"ambiguous controls")
    return float(diff.min())


def positive(tensor):
    return tensor is not None and bool(torch.isfinite(tensor).all()) and bool(tensor.abs().sum()>0)


def path_check(train,valid,idx,record):
    stream,h = schedule(train)
    base = reference()
    require(h==base["stream_sha256"],"changed retrieval stream")
    record("frozen","stream",len(stream[1]))
    valid_groups = partition(valid[0],valid[2],np.random.default_rng(SEED+1))
    mu = center(train[0])
    net,head = init(mu)
    initial = validation(net,valid,valid_groups)
    require(abs(float(initial.mean())-base["arms"]["C"]["initial"])<1e-6,"initial loss")
    record("readout","initial",1)
    x = torch.from_numpy(train[0]).cuda()
    # Intervene on actual hidden rows. Keep the training-wide mean fixed.
    # Choose disjoint examples so a hidden input cannot be a neighbor in another.
    used,sample = set(),[]
    for row in idx:
        if not used.intersection(row):
            sample.append(row)
            used.update(row)
        if len(sample)==128:
            break
    ids = torch.from_numpy(np.stack(sample)).cuda()
    with torch.no_grad():
        original_y = encode(net,head,x,ids)[0]
        broken = x.clone()
        broken[ids[:,4:].reshape(-1)] = float("nan")
        require(torch.isfinite(original_y).all() and
                torch.equal(original_y,encode(net,head,broken,ids)[0]),"hidden leakage")
    record("instrument","hidden",len(ids))
    trace,key = stream_ids(idx)
    ids = trace[0].cuda()
    for arm in TRAIN:
        net,head = init(mu)
        y,one,two = encode(net,head,x,ids)
        one.retain_grad()
        two.retain_grad()
        target = x.detach().requires_grad_(True)
        loss = objective(arm,head,y,target,ids)
        loss.backward()
        require(target.grad is None and not head.center.requires_grad and not x.requires_grad,
                "teacher updated")
        require(all(positive(v.grad) for v in
             [one,two,head.project[-1].weight,net.head[-1].weight]), (arm,"gradient"))
        record("gradients",arm,2)
    record("instrument","stop_gradient",len(TRAIN))
    return key


def pilot(bank,models,sources):
    rows = {r["case"]:r for r in log(prior()/"open/public.jsonl") if r["dataset"]=="longmemeval"}
    chosen = {next(k for k,r in rows.items() if r["arms"]["A"]["trace"]["n_windows"]%8==j
                   and r["arms"]["A"]["scores"].get("all")) for j in (0,1,4,7)}
    done = set()
    for ds,scale,case in cases("public",sources):
        if ds!="longmemeval" or case.id not in chosen:
            continue
        q, = case.queries
        h = History(bank,models)
        h.advance(case.records,q.at,0)
        common,answers,traces = evaluate(h,q,case.records,0,False,True)
        cue, = bank.get(q.text,True)
        ids = np.arange(len(h.keys))
        expected = rank(ids,dot(h.keys,cue),h.owners,4)
        for a,stack in h.stacks.items():
            answers[a]["trace"] = traces[a]
            full = search(h.keys,h.order,h.owners,stack,h.first,cue,4,1,True)
            require(full["ranking"]==expected and full["candidates"]==len(ids), "full opening")
        parity(dict(dataset=ds,scale=scale,case=case.id,index=1,common=common,arms=answers),rows[case.id])
        done.add(case.id)
        if done==chosen:
            break
    require(done==chosen and len(done)==4, "pilot")
    return sorted(done)


def qualify(work,sources,out,spec):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True,exist_ok=True)
    gate = Setup(out,spec)
    bank,models = pinned(work)
    for k,v in dict(short=3,articles=6,archive=len(ARCHIVE),weights=2).items():
        gate.passed("frozen",k,v)
    split_checks(work,lambda *args:None)
    train,valid = dataset(work,"train"),dataset(work,"dev")
    mu = center(train[0]).numpy()
    margins = {}
    for name,expected in INPUTS.items():
        idx = contexts(work,name)
        require(sha256(idx.tobytes()).hexdigest()==expected,"context indices")
        gate.passed("contexts",name,len(idx))
        gate.passed("independent",name,audit_contexts(work,name,idx))
        margins[name] = known(dataset(work,name)[0],idx,mu)
        gate.passed("targets",name,len(idx))
    v = centered(np.ones((12,768)))
    require(spectrum(v@v.T,12)["rank"] is None and
            spectrum(np.eye(12),12)["rank"]>11.9,"spectrum controls")
    gate.passed("instrument","constant",1)
    ids = pilot(bank,models,sources)
    for a in REFS:
        gate.passed("reference",a,len(ids))
    gate.passed("readout","full",len(ids))
    key = path_check(train,valid,contexts(work,"train"),gate.passed)
    gate.finish(manifest=MANIFEST,contexts=INPUTS,aux_sha256=key,pilot=ids,margins=margins)


if __name__=="__main__":
    action = sys.argv[1]
    work,sources,out,spec = map(Path,sys.argv[2:])
    require(action in ("check","verify"),"bad action")
    if action=="check":
        qualify(work,sources,out,spec)
    else:
        verify(out,spec)
        pinned(work)
