"""Qualify contextual targets before fitting a short transfer prefix."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from memory_reader import Reader,START
from .audit import load,save,require
from .bridge_path import replay_first
from .bridge_run import original,prior_inputs
from .campaign import Setup,verify
from .model import digest
from .prefix_model import (TRAIN,LAYERS,axes,configure,direction_sign,fresh,margins,objective,
                           optimizer,order,project,scales,snapshot,states)
from .read_cases import events,grammar
from .read_eval import recall
from .read_fit import load_adapter
from .test_read import fixtures


@torch.no_grad()
def cache_teacher(reader,prior,gate):
    strings = events("train")
    ids = torch.as_tensor(np.load(prior/"train_ids.npy"),device="cuda")
    encoded = reader.tokens([s+"\n" for s in strings])
    require(strings==load(prior/"train_events.json") and len(strings)==2688
            and torch.equal(ids,encoded) and ids[:,-1].eq(624).all().item(),"E5 alignment")
    require(all(grammar(s)==grammar(strings[i^2])[::-1] for i,s in enumerate(strings)),"partners")
    template = reader.tokens([START]).expand(len(ids),-1)
    gold = torch.cat([template,ids],1)
    require(torch.equal(reader.tokens([START+s+"\n" for s in strings]),gold),"teacher template")
    gate.passed("train","events",len(ids))
    first = gold[:32]
    embedded = reader.embed(first)
    hooks,seen = [],{}
    def capture(name):
        def hook(module,args,out):
            seen[name] = out.detach().clone()
        return hook
    body = reader.net.model
    for i,module in ((12,body.layers[11]),(24,body.layers[23]),(36,body.norm)):
        hooks.append(module.register_forward_hook(capture(i)))
    try:
        raw = body(input_ids=first,output_hidden_states=True,use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    require(len(raw.hidden_states)==37 and torch.equal(raw.hidden_states[0],embedded)
            and all(torch.equal(raw.hidden_states[i],seen[i]) for i in LAYERS)
            and torch.equal(raw.hidden_states[-1],raw.last_hidden_state),"state indices")
    top = states(reader,first,True)
    require(torch.equal(top,states(reader,embedded)),"teacher path")
    gate.passed("states","path",len(top))
    start = time.perf_counter()
    values = torch.cat([states(reader,batch,True) for batch in gold.split(32)],0)
    require(values.shape==(2688,3,2048) and torch.isfinite(values).all().item()
            and torch.equal(values[:32],top),"invalid cached states")
    return values,time.perf_counter()-start


def teacher_probe(out,values,gate):
    target = values[order(np.arange(672))]
    scale = scales(target)
    delta = axes(target)[1]
    norm = delta.norm(dim=-1)
    require(torch.isfinite(scale).all().item() and scale.min().item()>0 and norm.min().item()>0,
            "undefined direction")
    np.save(out/"teacher.npy",values.cpu().numpy())
    np.save(out/"scale.npy",scale.cpu().numpy())
    reverse = target.view(-1,2,3,2048).flip(1).reshape_as(target)
    for name,x,expected in (("perfect",target,0),("reverse",reverse,4),
                            ("identical",(target+reverse)/2,1)):
        loss,center,direction = objective(x,target,scale)
        require(abs(direction.item()-expected)<1.e-5 and center.item()<1.e-5,"objective")
        gate.passed("loss",name,len(delta))
    require(torch.equal(objective(target,target,scale,True)[2],
                        objective(reverse,target,scale,True)[2]),"damaged alignment")
    gate.passed("loss","damage",len(delta))
    sims = margins(target).cpu().numpy()
    checks = {}
    for j,k in enumerate(LAYERS):
        for verb in range(2):
            name = f"l{k}v{verb}"
            sim = sims[:,verb,j]
            info = dict(positive=int((sim>0).sum()),n=len(sim),
                        cosine=np.quantile(sim,[0,.05,.50,.95,1]).tolist())
            checks[name] = info
            print(name,info,flush=True)
            gate.rows.append(dict(metric="stable",group=name,count=len(sim),
                                  value=int(info["positive"]>=.9*len(sim))))
    save(out/"teacher.json",dict(scales=scale.cpu().tolist(),cells=checks,
                                  min_norm=norm.amin(0).cpu().tolist()))
    return scale


def prefit(reader,prior,values,scale,gate):
    version = snapshot(reader)
    net = fresh(prior)
    init = [p.detach().clone() for p in net.parameters()]
    opt = optimizer(net)
    ids = order(np.arange(8)*8)
    x = torch.as_tensor(np.load(prior/"train.npy")[ids],device="cuda")
    t = values[ids]
    with torch.no_grad():
        initial = project(reader,net,x)
        initial_loss = objective(initial,t,scale)[0].item()
        require(torch.equal(initial,project(reader,net,x)),"nondeterministic input")
    start = time.perf_counter()
    for step in range(64):
        opt.zero_grad(set_to_none=True)
        loss = objective(project(reader,net,x),t,scale)[0]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if not step:
            require(all(p.grad is not None and p.grad.norm().item()>0 for p in net.parameters()),
                    "missing gradient")
            first = float(norm)
        opt.step()
    with torch.no_grad():
        actual = project(reader,net,x)
        result = objective(actual,t,scale)
        signs = direction_sign(actual,t,scale)
        positive = (signs>0).sum(0).tolist()
    require(snapshot(reader)==version and all(not torch.equal(p,a) for p,a in zip(net.parameters(),init)),
            "updates")
    gate.passed("gradient","frozen",32)
    used = time.perf_counter()-start
    info = dict(initial=initial_loss,terminal=float(result[0]),center=float(result[1]),
                direction=float(result[2]),first_gradient=first,positive=positive,
                signs=signs.tolist(),steps=64,seconds=used)
    print("train-only overfit",info,flush=True)
    gate.rows.append(dict(metric="overfit",group="loss",value=int(info["terminal"]<initial_loss),count=64))
    for key,count in zip(("gave","received"),positive):
        gate.rows.append(dict(metric="overfit",group=key,value=int(count>=6),count=8))
    return info


def check(qwen,prior,out,spec):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh directory")
    gate = Setup(out,spec)
    configure()
    reference = prior_inputs(prior)
    gate.passed("panel","cases",fixtures())
    reader = Reader(qwen)
    require(reference["reader"]==reader.info,"changed reader")
    soft,_,_ = recall(prior,load_adapter(prior,"cuda"),"test")
    owner = load(prior/"test.json")["owner"]["rows"]
    replay_first(reader,owner,original(reader,prior,"test"),soft)
    for k in ("text","empty","soft"):
        gate.passed("reference",k,len(owner))
    values,seconds = cache_teacher(reader,prior,gate)
    scale = teacher_probe(out,values,gate)
    train = {f:digest(prior/f) for f in TRAIN}
    if all(row["value"] for row in gate.rows):
        probe = prefit(reader,prior,values,scale,gate)
    else:
        probe = None
    gate.finish(files=("teacher.npy","scale.npy","teacher.json"),reader=reader.info,train=train,
                probe=probe,seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated())


def run(mode,qwen,prior,out,spec):
    if mode=="check":
        check(qwen,prior,out,spec)
    else:
        proof = verify(out,spec)
        require(mode=="verify" and proof["train"]=={f:digest(prior/f) for f in TRAIN},"prior changed")


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
