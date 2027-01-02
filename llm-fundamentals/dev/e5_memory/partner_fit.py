"""F664. Repeat F648 with degree-matched partner rotation and frozen F660 readout."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from memory_reader import Reader,START

from . import acquire,colors,held_pairs,held_run,partner_schedule
from .audit import load,require,save
from .campaign import Setup,verify
from .continue_model import head,labels,read_arrays,suffix_ids,winners
from .model import digest
from .persist_colors import VARIED,restore
from .prefix_fit import initial_hash
from .prefix_model import configure,fresh,optimizer,snapshot
from .read_cases import events


HELD = "9bcbc5fa01b54fb845f2b6f7e631e7945e130739e9feebe0bd97dfe91f66fc03"
BASE,ARM = "Varied1024","Partner1024"
ADMISSION = ("schedule.npy","cycles.npy","start.json","proof.json")
FILES = (*ADMISSION,"qualification.json","step1024.json","test.npz","final.pt")


def sources(prior,prefix,teacher,varied,held):
    proof = acquire.sources(prior,prefix,teacher)
    for folder,pin in ((varied,VARIED),(held,HELD)):
        require(digest(folder/"audit.json")==pin,(folder,"audit"))
        require(all(digest(folder/f)==h for f,h in load(folder/"audit.json")["files"].items()),
                (folder,"archive"))
    ref = load(varied/"audit.json")
    old = load(held/"audit.json")
    require(ref["states"]["final"]==old["states"][BASE] and old["prior"]["varied"]==VARIED and
            old["reader"]==proof["reader"] and old["prior"]["train"]==proof["train"] and
            old["prior"]["teacher"]==acquire.PINS,"source lineage")
    previous = np.load(varied/"schedule.npy",allow_pickle=False)
    require(previous.dtype==np.int64 and np.array_equal(previous,colors.schedule().numpy()),
            "F648 request schedule")
    require(load(held/"grid.json")==held_pairs.grid(),"held grid changed")
    return proof


def stream(out,gate):
    require(gate["held_sha256"]==HELD and gate["varied_sha256"]==VARIED,"trajectory drift")
    s = torch.from_numpy(np.load(out/"schedule.npy",allow_pickle=False))
    seq = np.load(out/"cycles.npy",allow_pickle=False)
    require(seq.dtype==np.int64 and np.array_equal(seq,partner_schedule.cycles()) and
            partner_schedule.validate(s)==gate["schedule"],"admitted partners changed")
    return s


@torch.no_grad()
def check_teacher(reader,prior,arrays,gold,held):
    strings = events("train")
    require(strings==load(prior/"train_events.json"),"training order")
    # One original 32-event group per batch. No outside events enter this check.
    bank = partner_schedule.eligible()
    chosen = np.array(list(bank),np.int64)[:,None]*32+np.arange(32)
    selected = [strings[j] for j in chosen.ravel()]
    grid = held_pairs.grid()
    require(selected==grid["events"][:1440] and
            set(grid["events"][1440:]).isdisjoint(strings),"pair separation")
    x = np.load(held/"x.npy",allow_pickle=False)
    require(x.shape==(2112,768) and x.dtype==np.float32 and
            np.array_equal(x[:1440],arrays[0].cpu().numpy()[chosen.ravel()]),"held address alignment")
    words = reader.tokens([s+"\n" for s in selected])
    require(words.shape==(1440,8) and np.array_equal(words.cpu().numpy(),
            np.load(prior/"train_ids.npy",allow_pickle=False)[chosen.ravel()]),"F627 words")
    first = reader.tokens([START]).expand(32,-1)
    count = 0
    for role,suffix in enumerate(suffix_ids(reader)):
        for batch,group in zip(words.split(32),chosen,strict=True):
            ids = torch.as_tensor(group,device=gold.device)
            prompt = torch.cat([first,batch,suffix.expand(32,-1)],dim=1)
            direct = reader.net(input_ids=prompt,logits_to_keep=1,use_cache=False).logits[:,-1].float()
            cached = head(reader,arrays[1][ids,role],prompt.shape[1])
            require(torch.equal(direct,cached) and torch.isfinite(cached).all(),"cached teacher logits")
            top = winners(*cached.topk(2))
            require(torch.equal(top,gold[ids,role]) and (top!=gold[ids^2,role]).all(),"teacher order")
            count += len(ids)
    require(count==2880,"training teacher coverage")
    return count


def held_control(held):
    gold = torch.from_numpy(np.load(held/"gold.npy",allow_pickle=False))
    with np.load(held/"baseline.npz",allow_pickle=False) as z:
        text,empty = [winners(*(torch.from_numpy(z[a+k]) for k in ("Values","Ids")))
                      for a in ("Text","Empty")]
    require(gold.shape==text.shape==empty.shape==(2112,2) and
            torch.equal(gold[torch.arange(len(gold))^2],gold.flip(1)),"evaluation labels")
    reverse = torch.arange(1440,2112)^2
    require(torch.equal(text[1440:],gold[1440:]) and (text[reverse]!=gold[1440:]).all() and
            (empty[1440:]!=gold[1440:]).all(),"outside text or address control")
    return gold[1440:].numel()


@torch.no_grad()
def predict(reader,net,held,name,save_ref):
    # Keep the original 66 full batches, including the eight replay batches.
    x = torch.from_numpy(np.load(held/"x.npy",allow_pickle=False)).cuda()
    grid = held_pairs.batches()
    result = {}
    held_run.recall(reader,net,x,grid,name,result)
    held_run.compare(name,result,save_ref,1024,grid)
    return result


def match(result,path):
    with np.load(path,allow_pickle=False) as z:
        for k,v in result.items():
            old = z[k]
            require(old.shape==v.shape and old.dtype==v.dtype and
                    old.tobytes()==v.tobytes(),(k,"archived top two"))


def check(prior,varied,held,out,spec,reader,frozen,arrays,gold,proof):
    out.mkdir(exist_ok=True,parents=True)
    require(not list(out.iterdir()),"fresh setup")
    gate = Setup(out,spec)
    start = perf_counter()
    s = partner_schedule.schedule()
    summary = partner_schedule.validate(s)
    np.save(out/"schedule.npy",s.numpy(),allow_pickle=False)
    np.save(out/"cycles.npy",partner_schedule.cycles(),allow_pickle=False)
    for k in ("options","cycles","pairs","actors","requests","distinct"):
        gate.passed("schedule",k,summary[k])
    gate.passed("score","fixtures",acquire.fixtures())
    held_n = held_control(held)
    gate.passed("score","text",held_n)
    gate.passed("held","pairs",held_n//64)
    gate.passed("held","requests",held_n)
    direct = check_teacher(reader,prior,arrays,gold,held)
    gate.passed("teacher","direct",direct)
    gate.passed("teacher","reverse",direct)
    reference = load(varied/"run.json")
    net = fresh(prior)
    initial = initial_hash(net)
    before = colors.evaluate(reader,net,arrays,gold,proof,0)
    require(initial==reference["initial_hash"] and before==load(varied/"start.json"),
            "F648 initial weights and predictions")
    save(out/"start.json",before)
    gate.passed("repeat","start",512)
    original,_,tensors = restore(prior,varied,1024)
    require(initial_hash(original)==reference["final_hash"] and
            colors.evaluate(reader,original,arrays,gold,proof,1024)==load(varied/"step1024.json"),
            "F648 endpoint")
    gate.passed("repeat","final",512)
    match(predict(reader,original,held,BASE,varied),held/"test.npz")
    gate.passed("repeat","held",4224)
    # The entire first cycle is identical to F648. Discard this model and
    # optimizer. Training must repeat the same first update from a fresh seed.
    probe = colors.block(reader,net,optimizer(net),arrays,s.cuda(),0,1)
    first = initial_hash(net)
    require(first!=initial and abs(probe["first_gradient"]-
            reference["blocks"][0]["first_gradient"])<1.e-5 and snapshot(reader)==frozen,
            "first F648 gradient or frozen weights")
    gate.passed("repeat","gradient",1)
    evidence = dict(initial_hash=initial,first_hash=first,probe=probe,teacher=direct,
                    outside=held_n,reference_hash=reference["final_hash"],tensors=tensors,
                    reference_gradient=reference["blocks"][0]["first_gradient"],
                    seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())
    save(out/"proof.json",evidence)
    gate.finish(ADMISSION,held_sha256=HELD,varied_sha256=VARIED,reader=reader.info,
                initial_hash=initial,first_hash=first,probe=probe,schedule=summary,
                train=proof["train"],teacher=acquire.PINS)


def run(mode,qwen,prior,prefix,teacher,varied,held,out,spec):
    require(mode in ("check","train","replay"),"expected check, train or replay")
    configure()
    proof = sources(prior,prefix,teacher,varied,held)
    if mode!="check":
        gate = verify(out,spec)
        s = stream(out,gate)
        require(gate["reader"]==proof["reader"] and gate["train"]==proof["train"] and
                gate["teacher"]==acquire.PINS,"qualified inputs")
    reader = Reader(qwen)
    frozen = snapshot(reader)
    require(reader.info==proof["reader"] and not reader.net.training,"frozen reader")
    arrays = read_arrays(reader,prior,teacher)
    gold = labels(reader,events("train")).cuda()
    if mode=="check":
        return check(prior,varied,held,out,spec,reader,frozen,arrays,gold,proof)
    if mode=="replay":
        previous = load(out/"run.json")
        require(not (out/"replay.json").exists() and previous["files"]=={k:digest(out/k) for k in FILES},
                "new replay or changed files")
        net,_,tensors = restore(prior,out,1024)
        require(initial_hash(net)==previous["final_hash"] and colors.evaluate(
                reader,net,arrays,gold,proof,1024)==load(out/"step1024.json"),"endpoint replay")
        match(predict(reader,net,held,ARM,out),out/"test.npz")
        require(snapshot(reader)==frozen,"reader changed")
        save(out/"replay.json",dict(run_sha256=digest(out/"run.json"),identical=True,
                                    final_hash=initial_hash(net),tensors=tensors))
        return
    require(not any((out/k).exists() for k in ("step1024.json","final.pt","test.npz","run.json")),
            "fresh fit")
    start = perf_counter()
    s = s.cuda()
    net = fresh(prior)
    opt = optimizer(net)
    require(initial_hash(net)==gate["initial_hash"],"fresh starting weights")
    blocks = [colors.block(reader,net,opt,arrays,s,0,1)]
    require(initial_hash(net)==gate["first_hash"] and
            blocks[0]["first_gradient"]==gate["probe"]["first_gradient"],"disposable replay")
    blocks.append(colors.block(reader,net,opt,arrays,s,1,1024))
    require(initial_hash(net)!=gate["first_hash"] and snapshot(reader)==frozen,"training update")
    acquire.dump(net,opt,out/"final.pt")
    save(out/"step1024.json",colors.evaluate(reader,net,arrays,gold,proof,1024))
    result = predict(reader,net,held,ARM,out)
    np.savez(out/"test.npz",**result)
    require(snapshot(reader)==frozen,"reader changed")
    save(out/"run.json",dict(files={k:digest(out/k) for k in FILES},reader=reader.info,frozen=True,
                             initial_hash=gate["initial_hash"],first_hash=gate["first_hash"],
                             final_hash=initial_hash(net),blocks=blocks,seconds=perf_counter()-start,
                             peak_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
