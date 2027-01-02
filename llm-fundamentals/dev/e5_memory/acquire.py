"""F646. Extend the failed F643 training diagnostic along one optimizer trajectory."""
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from memory_boxes import COLORS
from memory_reader import Reader, START

from .audit import load, require, save
from .campaign import Setup, verify
from .continue_gate import sources as prior_sources
from .continue_model import (forward, head, labels, objective, read_arrays,
                             role_schedule, suffix_ids, winners)
from .model import digest
from .prefix_fit import initial_hash
from .prefix_model import configure, fresh, optimizer, order, snapshot
from .read_cases import events, grammar

STEPS = (0,128,256,512,768,1024)
PINS = {"audit.json":"4177cd28d7d3a0d4cf968e0c62cad0b329eaf01becc9088c78295cafa2284160",
        "qualification.json":"1be896fa707f109f8c35ce485308f9b2b253ebb95b775347ccca95ea285c3e6b",
        "stride.json":"74934ccc315886129fe172bca92eebc237f7a8fcf86e5bba31b3ad4a8521c069"}
GATE_FILES = ("start.json","step128.json","step128.pt")


def sources(prior,prefix,teacher):
    prior_sources(prior,prefix)
    require(all(digest(teacher/f)==s for f,s in PINS.items()),"F643 archive")
    proof = load(teacher/"qualification.json")
    require(all(digest(teacher/f)==s for f,s in proof["files"].items())
            and all(digest(prior/f)==s for f,s in proof["train"].items()),"teacher data")
    require(proof["probe"]["passed"] is False and load(teacher/"teacher.json")["scores"]["Text"]["rows"]==5376,
            "original F643 result")
    return proof


def group(color):
    return order(np.arange(8)*8+color)


def measures(ids,values,gold):
    require(ids.shape==values.shape==(32,2,2) and gold.shape==(32,2),"panel rows")
    guess = winners(values,ids)
    ok = (guess==gold).reshape(8,2,2,2)  # pair, verb, order, role
    collapsed = guess[torch.arange(32)//2*2]
    return dict(matches=int(ok.sum()),rows=int(ok.sum()),
                cells=ok.sum((0,2)).T.tolist(),panels=int(ok.all((1,2,3)).sum()),
                role_pairs=int(ok.all(3).sum()),reversal_pairs=int(ok.all(2).sum()),
                ties=int((guess==-1).sum()),collapsed_panels=int((collapsed==gold).reshape(8,8).all(1).sum()))


def fixtures():
    y = torch.tensor([[1,2],[2,1],[2,1],[1,2]]*8)
    ids = torch.stack([y,y.flip(1)],-1)
    values = torch.tensor([2.,0.]).expand_as(ids).clone()
    clean = measures(ids,values,y)
    require(clean==dict(matches=64,rows=64,cells=[[16,16],[16,16]],panels=8,
                        role_pairs=32,reversal_pairs=32,ties=0,collapsed_panels=0),"known answer")
    require(measures(ids.flip(2),values,y)["rows"]==0,"reversed address")
    values[0,1,1] = 2.
    tie = measures(ids,values,y)
    require((tie["ties"],tie["matches"],tie["panels"])==(1,63,7),"tie")
    require(tie["cells"]==[[16,16],[15,16]] and tie["role_pairs"]==tie["reversal_pairs"]==31,"axes")
    return 4


@torch.no_grad()
def confirm(reader,prior,arrays,gold):
    ids = torch.tensor(group(0),device="cuda")
    words = reader.tokens([events("train")[j]+"\n" for j in ids.tolist()])
    require(np.array_equal(words.cpu().numpy(),np.load(prior/"train_ids.npy")[group(0)]),"training IDs")
    start = reader.tokens([START]).expand(32,-1)
    for r,query in enumerate(suffix_ids(reader)):
        prompt = torch.cat([start,words,query.expand(32,-1)],1)
        x = reader.net(input_ids=prompt,logits_to_keep=1,use_cache=False).logits[:,-1].float()
        y = head(reader,arrays[1][ids,r],prompt.shape[1])
        require(torch.equal(x,y),"cached teacher")
        scores,top = x.topk(2)
        got = winners(scores,top)
        require(torch.equal(got,gold[ids,r]) and (got!=gold[ids^2,r]).all(),"reversed teacher")


def eligible(s,loss,baseline):
    return (loss<baseline and s["matches"]>=48 and s["panels"]>=1 and min(map(min,s["cells"]))>=9)


@torch.no_grad()
def evaluate(reader,net,arrays,gold,baseline,step):
    colors = []
    for c in range(8):
        indices = torch.as_tensor(group(c),device="cuda")
        fields,vals,losses = [],[],[]
        for r in range(2):
            student,teacher = forward(reader,net,arrays,indices,torch.full_like(indices,r))
            require(torch.equal(winners(*teacher.topk(2)),gold[indices,r]),"teacher mismatch")
            loss,_,_ = objective(student,teacher)
            losses.append(loss)
            values,ids = student.topk(2)
            vals.append(values)
            fields.append(ids)
        decisions,values = torch.stack(fields,1),torch.stack(vals,1)
        scores = measures(decisions,values,gold[indices])
        loss = torch.stack(losses).mean().item()
        require(math.isfinite(loss) and scores["collapsed_panels"]==0,"invalid panel")
        colors.append(dict(archive=indices.tolist(),top=dict(ids=decisions.tolist(),values=values.tolist()),
                           scores=scores,loss=loss,passed=eligible(scores,loss,baseline)))
    print(step,colors[0]["scores"],colors[0]["loss"],colors[0]["passed"],
          "other colors",sum(v["scores"]["rows"] for v in colors[1:]),flush=True)
    return dict(step=step,colors=colors)


def compare(result,ref):
    first = result["colors"][0]
    require(abs(first["loss"]-ref["loss"])<=1.e-5 and all(first["scores"][k]==ref[k]
            for k in ("cells","matches","rows","panels")),"F643 replication")


def extend(reader,net,opt,arrays,start,end):
    schedule = role_schedule(STEPS[-1]).cuda()
    ids = torch.tensor(group(0),device="cuda")
    first = None
    then = perf_counter()
    for i in range(start,end):
        opt.zero_grad(set_to_none=True)
        loss = objective(*forward(reader,net,arrays,ids,schedule[i]))[0]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if first is None:
            first = norm.item()
            require(first>0 and all(p.grad is not None and p.grad.norm().item()>0 for p in net.parameters()),
                    "gradient")
        opt.step()
    torch.cuda.synchronize()
    return dict(start=start,end=end,seconds=perf_counter()-then,first_gradient=first,
                positions=(end-start)*32*26)


def dump(net,opt,path):
    with path.open("xb") as f:
        torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict()),f)


def reload(prior,path,steps):
    net = fresh(prior)
    opt = optimizer(net)
    state = torch.load(path,weights_only=True,map_location="cpu")
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    require(len(opt.state)==len(list(net.parameters())) and all(v["step"].item()==steps
            for v in opt.state.values()),"optimizer step")
    return net,opt


def compare_state(a,b):
    if torch.is_tensor(a):
        require(torch.equal(a.cpu(),b.cpu()),"reloaded tensor")
        return 1
    if type(a) in (tuple,list):
        return sum(compare_state(x,y) for x,y in zip(a,b,strict=True))
    if isinstance(a,dict):
        require(a.keys()==b.keys(),"checkpoint keys")
        return sum(compare_state(v,b[k]) for k,v in a.items())
    require(a==b,"optimizer parameters")
    return 0


def run(mode,qwen,prior,prefix,teacher,out,spec):
    configure()
    ref = sources(prior,prefix,teacher)
    if mode!="check":
        proof = verify(out,spec)
        require(proof["proof"]==PINS,"admission reference changed")
        if mode=="verify":
            return
    reader = Reader(qwen)
    frozen = snapshot(reader)
    require(reader.info==ref["reader"] and not reader.net.training,"reader")
    arrays = read_arrays(reader,prior,teacher)
    strings = events("train")
    gold = labels(reader,strings).cuda()
    baseline = ref["probe"]["initial"]["loss"]
    if mode=="check":
        out.mkdir(parents=True,exist_ok=True)
        require(not list(out.iterdir()),"fresh preflight")
        gate = Setup(out,spec)
        gate.passed("score","fixtures",fixtures())
        require(strings==load(prior/"train_events.json") and len(strings)==2688 and len(COLORS)==8
                and len({tuple(sorted(grammar(strings[g*32]))) for g in range(8)})==8,"distinct groups")
        for c,name in enumerate(COLORS):
            require(all((" the "+name+" box ") in strings[j] and
                        sorted(grammar(strings[j]))==sorted(grammar(strings[j//32*32]))
                        for j in group(c)),"color partition")
        gate.passed("archive","teacher",2*len(strings))
        gate.passed("archive","pairs",8)
        gate.passed("archive","colors",7)
        confirm(reader,prior,arrays,gold)
        gate.passed("teacher","direct",64)
        gate.passed("teacher","reversed",64)
        net = fresh(prior)
        opt = optimizer(net)
        initial = initial_hash(net)
        require(initial==load(prefix/"fit.json")["intact"]["initial_sha256"],"fresh")
        result = evaluate(reader,net,arrays,gold,baseline,0)
        compare(result,ref["probe"]["initial"])
        save(out/"start.json",result)
        gate.passed("anchor","start",64)
        block = extend(reader,net,opt,arrays,0,128)
        result = evaluate(reader,net,arrays,gold,baseline,128)
        compare(result,ref["probe"]["terminal"])
        require(abs(block["first_gradient"]-ref["probe"]["first_gradient"])<1.e-5,"gradient drift")
        gate.passed("anchor","step128",64)
        save(out/"step128.json",result)
        dump(net,opt,out/"step128.pt")
        second,loaded = reload(prior,out/"step128.pt",128)
        n = compare_state(net.state_dict(),second.state_dict()) + compare_state(opt.state_dict(),loaded.state_dict())
        require(initial_hash(second)!=initial and snapshot(reader)==frozen,"update")
        gate.passed("resume","tensors",n)
        gate.finish(files=GATE_FILES,reader=reader.info,train=ref["train"],initial_hash=initial,
                    proof=PINS,block=block,saved_hash=initial_hash(net))
        return
    if mode=="replay":
        result = load(out/"run.json")
        require(all(digest(out/f)==h for f,h in result["files"].items()),"files")
        net,_ = reload(prior,out/"final.pt",1024)
        final = evaluate(reader,net,arrays,gold,baseline,1024)
        require(initial_hash(net)==result["final_hash"] and final==load(out/"step1024.json")
                and snapshot(reader)==frozen,"final replay")
        save(out/"replay.json",dict(run_sha256=digest(out/"run.json"),identical=True,
                                     final_hash=initial_hash(net)))
        return
    require(mode=="train" and not any((out/f).exists() for f in ("run.json","final.pt","step256.json")),
            "fresh continuation")
    net,opt = reload(prior,out/"step128.pt",128)
    require(initial_hash(net)==proof["saved_hash"] and evaluate(reader,net,arrays,gold,baseline,128)==
            load(out/"step128.json"),"trajectory changed")
    blocks = [proof["block"]]
    crossings = []
    files = ["qualification.json",*GATE_FILES,"final.pt"]
    for start,end in zip(STEPS[1:-1],STEPS[2:],strict=True):
        blocks.append(extend(reader,net,opt,arrays,start,end))
        r = evaluate(reader,net,arrays,gold,baseline,end)
        entry = r["colors"][0]
        if entry["passed"]:
            crossings.append(end)
        name = f"step{end}.json"
        save(out/name,r)
        files.append(name)
    require(snapshot(reader)==frozen,"frozen model drift")
    dump(net,opt,out/"final.pt")
    save(out/"run.json",dict(first=crossings[0] if crossings else None,passed=crossings[-2:]==[768,1024],
                            reader=reader.info,frozen=True,blocks=blocks,initial_hash=proof["initial_hash"],
                            final_hash=initial_hash(net),files={f:digest(out/f) for f in files},
                            peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
