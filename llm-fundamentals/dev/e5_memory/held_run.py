"""F660. Frozen prefix readers on transfers with familiar people but new partners."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import START, END, Reader

from . import held_bank, held_pairs
from .audit import load, require, save
from .campaign import Setup, verify
from .continue_model import TRAIN_SUFFIXES, labels, qualify, suffix_ids, winners
from .model import digest
from .persist_colors import restore
from .prefix_model import compose, configure, snapshot


def paths(red,varied,persist):
    return dict(Red1024=(red,1024),Varied1024=(varied,1024),
                Red2048=(persist/"red",2048),Varied2048=(persist/"varied",2048))


def output(scores,name,n):
    ids = torch.zeros((n,2,2),dtype=torch.int64)
    values = torch.full((n,2,2),float("nan"),dtype=torch.float32)
    scores[name+"Ids"],scores[name+"Values"] = ids.numpy(),values.numpy()
    return ids,values


def direct(reader,events,grid,scores):
    n = len(events)
    ids = reader.tokens([s+"\n" for s in events])
    first, suffix = reader.tokens([START]),suffix_ids(reader)
    require(ids.shape==(n,8) and first.shape==(1,3) and n==2112 and
            suffix.shape[0]==2 and (ids[:,-1]==624).all(),"text layout")
    top,values = output(scores,"Text",n)
    for role,prompt in enumerate(TRAIN_SUFFIXES):
        full = torch.cat([first.expand(n,-1),ids,suffix[role].expand(n,-1)],dim=1)
        require(torch.equal(full,reader.tokens([START+e+"\n"+prompt+END for e in events])),
                "prompt tokenization")
        for pos in grid:
            chunk = full[pos]
            ref = reader.net(input_ids=chunk,logits_to_keep=1,use_cache=False).logits[:,-1].float()
            result = reader.logits(reader.embed(chunk))
            require(torch.isfinite(result).all() and torch.equal(ref,result),"text logits")
            v,j = result.topk(2)
            values[pos,role],top[pos,role] = v.cpu(),j.cpu()
    require(torch.isfinite(values).all(),"text coverage")
    bare = torch.cat([first.expand(2,-1),suffix],dim=1)
    blank = reader.logits(reader.embed(bare))
    require(torch.isfinite(blank).all(),"nonfinite empty")
    ev,ei = (z.cpu() for z in blank.topk(2))
    scores["EmptyIds"] = ei.expand(n,-1,-1).numpy()
    scores["EmptyValues"] = ev.expand(n,-1,-1).numpy()
    return winners(values,top),winners(ev,ei)


def recall(reader,net,x,grid,name,result):
    suffix = reader.embed(suffix_ids(reader))
    ids,values = output(result,name,len(x))
    for pos in grid:
        slots = compose(reader,net(x[pos]))
        for role in range(2):
            full = torch.cat([slots,suffix[role].expand(32,-1,-1)],dim=1)
            require(full.shape==(32,26,2048),"reader layout")
            score = reader.logits(full)
            require(torch.isfinite(score).all(),"reader scores")
            v,j = score.topk(2)
            values[pos,role],ids[pos,role] = v.cpu(),j.cpu()
    require(torch.isfinite(values).all(),"request coverage")


def compare(name,result,folder,step,grid):
    saved = load(folder/f"step{step}.json")
    for c,f in enumerate(saved["colors"]):
        for key in ("Ids","Values"):
            require(np.array_equal(result[name+key][grid[c]],np.asarray(f["top"][key.lower()])),
                    (name,c,key,"F654 replay"))


def admission(reader,x,grid,archives,prior,out,spec,bank,frozen):
    gate = Setup(out,spec)
    require(not (out/"baseline.npz").exists(),"fresh admission")
    events = load(out/"grid.json")["events"]
    gold = labels(reader,events)
    require(gold.shape==(2112,2) and torch.equal(gold[torch.arange(len(gold))^2],gold.flip(1)),
            "held-out reversal")
    np.save(out/"gold.npy",gold.numpy(),allow_pickle=False)
    records = {}
    start = perf_counter()
    pred,empty = direct(reader,events,grid,records)
    require(torch.equal(pred[:256],gold[:256]),"original text")
    gate.passed("text","original",512)
    gate.passed("text","logits",4224)
    reports = {}
    for key,selection in (("unused",slice(256,45*32)),("outside",slice(45*32,None)),
                          ("new",slice(256,None))):
        good,report = qualify(pred[selection],empty,gold[selection])
        reports[key] = report
        gate.rows.append(dict(metric="text",group=key,count=gold[selection].numel(),value=int(good)))
    print("Text",reports,flush=True)
    for name,(folder,step) in archives.items():
        net,_,_ = restore(prior,folder,step)
        recall(reader,net,x[:256],grid[:8],name,records)
        compare(name,records,folder,step,grid)
        gate.passed("replay",name,512)
    require(snapshot(reader)==frozen,"frozen reader")
    np.savez(out/"baseline.npz",**records)
    for key,n in (("records",2112),("batches",66),("new",58),("outside",21)):
        gate.passed("grid",key,n)
    gate.finish([*bank["files"],"bank.json","gold.npy","baseline.npz"],reader=reader.info,
                text=reports,seconds=perf_counter()-start)


@torch.no_grad()
def run(mode,qwen,e5,prior,prefix,teacher,red,varied,persist,out,spec):
    configure()
    bank = held_bank.verify(prior,prefix,teacher,red,varied,persist,out,spec)
    files = paths(red,varied,persist)
    if mode=="test":
        gate = verify(out,spec)
        require(not (out/"test.npz").exists() and gate["reader"]==bank["reader"],"fresh transfer")
    reader = Reader(qwen)
    require(reader.info==bank["reader"] and not reader.net.training,"reader")
    frozen = snapshot(reader)
    x = torch.from_numpy(np.load(out/"x.npy",allow_pickle=False)).cuda()
    grid = np.asarray(held_pairs.batches())
    require(grid.shape==(66,32) and np.array_equal(np.sort(grid.flatten()),np.arange(2112)) and
            np.array_equal(np.sort(grid[:8].flatten()),np.arange(256)),"request schedule")
    if mode=="check":
        return admission(reader,x,grid,files,prior,out,spec,bank,frozen)
    require(mode=="test","mode")
    result,timing = {},{}
    for name,(folder,step) in files.items():
        net,_,_ = restore(prior,folder,step)
        start = perf_counter()
        recall(reader,net,x,grid,name,result)
        compare(name,result,folder,step,grid)
        require(snapshot(reader)==frozen,"reader drift")
        timing[name] = perf_counter()-start
        print(name,round(timing[name],2),flush=True)
    np.savez(out/"test.npz",**result)
    verify(out,spec)
    manifest = {k:digest(out/k) for k in (*gate["files"],"test.npz","qualification.json")}
    save(out/"run.json",dict(files=manifest,time=timing,reader=reader.info,
                             peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
