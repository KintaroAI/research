"""F648. Same transfer questions and optimizer steps with four training colors."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_boxes import COLORS
from memory_reader import Reader, START

from . import acquire
from .audit import load, require, save
from .campaign import Setup, verify
from .continue_model import forward, head, labels, objective, read_arrays, role_schedule, suffix_ids, winners
from .model import digest
from .prefix_fit import initial_hash
from .prefix_model import configure, fresh, optimizer, snapshot
from .read_cases import events, grammar

RED = "77ee077e21fb182637c06285259d225762183f0255e050a43d6e660eeb4a99cc"
STEPS = acquire.STEPS


def sources(prior,prefix,teacher,red):
    proof = acquire.sources(prior,prefix,teacher)
    require(digest(red/"audit.json")==RED and all(digest(red/f)==h for f,h in
            load(red/"audit.json")["files"].items()),"F646 archive")
    return proof


def schedule():
    groups = torch.arange(8).repeat_interleave(4)
    colors = (torch.arange(1024)[:,None]//2 + groups//2)%4
    base = torch.as_tensor(acquire.group(0))
    result = torch.stack([base+4*colors,role_schedule(1024)],2)
    validate(result)
    return result


def validate(stream):
    require(stream.shape==(1024,32,2) and stream.dtype==torch.int64,"request schedule")
    ids,roles = stream.unbind(2)
    hist = torch.bincount((2*ids+roles).flatten(),minlength=512).reshape(8,8,8)
    require(torch.equal(roles,role_schedule(1024)) and (hist[:,:4]==128).all()
            and (hist[:,4:]==0).all(),"coverage")
    base = torch.as_tensor(acquire.group(0))
    require(torch.equal(ids//32,(base//32).expand_as(ids)) and
            torch.equal(ids%4,(base%4).expand_as(ids)),"roles, pairs or verbs changed")
    color = (ids//4)%8
    require(torch.equal((2*color+roles).sort(1).values,
                        torch.arange(8).repeat_interleave(4).expand_as(ids)),"unbalanced")
    require(torch.equal(ids[::2],ids[1::2]) and (ids[:,::2]^2==ids[:,1::2]).all() and
            torch.equal(color.reshape(128,8,32).sort(1).values,
                        torch.arange(4).repeat_interleave(2)[None,:,None].expand(128,8,32)),
            "two steps per color")


@torch.no_grad()
def teacher_check(reader,prior,arrays,gold):
    strings = events("train")
    require(strings==load(prior/"train_events.json"),"archive order")
    for c,name in enumerate(COLORS):
        ids = torch.tensor(acquire.group(c),device="cuda")
        require(all((" the "+name+" box ") in strings[j] and
                    grammar(strings[j])==grammar(strings[j-c*4]) for j in ids.tolist()),"changed actors")
        words = reader.tokens([strings[j]+"\n" for j in ids.tolist()])
        for role,query in enumerate(suffix_ids(reader)):
            prompt = torch.cat([reader.tokens([START]).expand(32,-1),words,query.expand(32,-1)],1)
            x = reader.net(input_ids=prompt,logits_to_keep=1,use_cache=False).logits[:,-1].float()
            y = head(reader,arrays[1][ids,role],prompt.size(1))
            require(torch.equal(x,y),"cached and direct")
            got = winners(*x.topk(2))
            require(torch.equal(got,gold[ids,role]) and (got!=gold[ids^2,role]).all(),"teacher")


def evaluate(reader,net,arrays,gold,proof,step):
    return acquire.evaluate(reader,net,arrays,gold,proof["probe"]["initial"]["loss"],step)


def condensed(row,gold):
    panels,correct = [],0
    for record in row["colors"][4:]:
        top = record["top"]
        pred = winners(torch.tensor(top["values"]),torch.tensor(top["ids"]))
        same = (pred==gold.cpu()[record["archive"]]).reshape(8,8)
        correct += int(same.sum())
        panels.append(same.all(1))
    return torch.stack(panels),correct


def passes(red,varied,gold):
    a,x = condensed(red,gold)
    b,y = condensed(varied,gold)
    gained = b & ~a
    return (varied["colors"][0]["passed"] and y>=128 and y>x and int(b.sum()-a.sum())>=4
            and int(gained.any(0).sum())>=3 and int(gained.any(1).sum())>=2
            and all(v["scores"]["collapsed_panels"]==0 for v in varied["colors"]))


def block(reader,net,opt,arrays,schedule,start,end):
    first = None
    then = perf_counter()
    for item in schedule[start:end]:
        ids,roles = item.unbind(1)
        opt.zero_grad(set_to_none=True)
        loss = objective(*forward(reader,net,arrays,ids,roles))[0]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        if first is None:
            first = norm.item()
            require(first>0 and all(p.grad is not None and p.grad.norm().item()>0
                                    for p in net.parameters()),"no update")
        opt.step()
    torch.cuda.synchronize()
    return dict(start=start,end=end,seconds=perf_counter()-then,first_gradient=first,
                positions=(end-start)*32*26)


def run(mode,qwen,prior,prefix,teacher,red,out,spec):
    configure()
    proof = sources(prior,prefix,teacher,red)
    if mode!="check":
        gate = verify(out,spec)
        require(gate["red_sha256"]==RED and gate["proof"]==acquire.PINS,"controls")
        if mode=="verify":
            return
    reader = Reader(qwen)
    frozen = snapshot(reader)
    require(reader.info==proof["reader"] and not reader.net.training,"reader")
    arrays = read_arrays(reader,prior,teacher)
    gold = labels(reader,events("train")).cuda()
    if mode=="check":
        out.mkdir(exist_ok=True,parents=True)
        require(not list(out.iterdir()),"fresh run")
        gate = Setup(out,spec)
        gate.passed("score","fixtures",acquire.fixtures())
        s = schedule()
        np.save(out/"schedule.npy",s.numpy(),allow_pickle=False)
        gate.passed("stream","updates",len(s))
        gate.passed("stream","combinations",256)
        gate.passed("stream","held",256)
        teacher_check(reader,prior,arrays,gold)
        gate.passed("archive","pairs",8)
        gate.passed("archive","requests",512)
        gate.passed("teacher","direct",512)
        gate.passed("teacher","reverse",512)
        net = fresh(prior)
        start = evaluate(reader,net,arrays,gold,proof,0)
        require(start==load(red/"start.json"),"initial predictions")
        save(out/"start.json",start)
        gate.passed("repeat","start",512)
        ref,opt = acquire.reload(prior,red/"final.pt",1024)
        require(evaluate(reader,ref,arrays,gold,proof,1024)==load(red/"step1024.json")
                and load(red/"run.json")["initial_hash"]==initial_hash(net)
                and snapshot(reader)==frozen,"red reference")
        require(opt.param_groups[0]["lr"]==optimizer(net).param_groups[0]["lr"],"red optimizer")
        gate.passed("repeat","final",512)
        gate.finish(files=("start.json","schedule.npy"),reader=reader.info,proof=acquire.PINS,
                    train=proof["train"],initial_hash=initial_hash(net),red_sha256=RED)
        return
    if mode=="replay":
        result = load(out/"run.json")
        net,_ = acquire.reload(prior,out/"final.pt",1024)
        require(all(digest(out/f)==h for f,h in result["files"].items()) and
                initial_hash(net)==result["final_hash"] and
                evaluate(reader,net,arrays,gold,proof,1024)==load(out/"step1024.json")
                and snapshot(reader)==frozen,"final replay")
        save(out/"replay.json",dict(run_sha256=digest(out/"run.json"),identical=True,
                                     final_hash=initial_hash(net)))
        return
    require(mode=="train" and not (out/"step128.json").exists(),"fresh fit")
    s = torch.from_numpy(np.load(out/"schedule.npy",allow_pickle=False))
    require(torch.equal(s,schedule()),"schedule drift")
    s = s.cuda()
    net = fresh(prior)
    opt = optimizer(net)
    require(initial_hash(net)==gate["initial_hash"],"initial weights")
    blocks,decisions = [],[]
    files = ["qualification.json","start.json","schedule.npy","final.pt"]
    for start,end in zip(STEPS[:-1],STEPS[1:],strict=True):
        blocks.append(block(reader,net,opt,arrays,s,start,end))
        report = evaluate(reader,net,arrays,gold,proof,end)
        name = f"step{end}.json"
        save(out/name,report)
        files.append(name)
        decisions.append(passes(load(red/name),report,gold))
    require(snapshot(reader)==frozen,"frozen model drift")
    acquire.dump(net,opt,out/"final.pt")
    save(out/"run.json",dict(passed=all(decisions[-2:]),reader=reader.info,frozen=True,blocks=blocks,
                             initial_hash=gate["initial_hash"],final_hash=initial_hash(net),
                             files={f:digest(out/f) for f in files},
                             peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
