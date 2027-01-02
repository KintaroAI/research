"""F654. Continue both F648 trajectories from their archived AdamW states."""
from pathlib import Path
import sys

import numpy as np
import torch
from memory_reader import Reader

from . import acquire, colors
from .audit import load, require, save
from .campaign import verify
from .continue_model import labels, read_arrays, role_schedule
from .model import digest
from .prefix_fit import initial_hash
from .prefix_model import configure, snapshot
from .read_cases import events


RED = colors.RED
VARIED = "81925f8397aa4115ee020d7bf5829d1cc32a40202d106014779ac19344d51fb0"
ARMS = ("red","varied")
START = 1024
STEPS = (1280,1536,1792,2048)
FILES = ("qualification.json","red.npy","varied.npy")+tuple(
    f"{arm}/{f}" for arm in ARMS for f in ["final.pt",*(f"step{s}.json" for s in STEPS)])


def schedules():
    """The second cycle must match the previous one at every absolute update."""
    roles = role_schedule(2048)
    ids = torch.as_tensor(acquire.group(0)).expand(1024,-1)
    red = torch.stack((ids,roles[:1024]),dim=2)
    varied = colors.schedule()
    step = torch.arange(1024,2048)[:,None]
    pair = torch.arange(8).repeat_interleave(4)
    base = 32*pair+torch.tensor([0,2,1,3]).repeat(8)
    for s,shift in ((red,0),(varied,4*((step//2+pair//2)%4))):
        require(s.shape==(1024,32,2) and s.dtype==torch.int64 and s.device.type=="cpu"
                and torch.equal(s[:,:,0],(base+shift).expand_as(ids))
                and torch.equal(s[:,:,1],roles[1024:])
                and torch.equal(s[:,:,1],(step+pair)%2),"broken schedule continuation")
    return dict(red=red,varied=varied)


def sources(prior,prefix,teacher,red,varied):
    proof = colors.sources(prior,prefix,teacher,red)
    require(digest(varied/"audit.json")==VARIED,"F648 audit")
    report = load(varied/"audit.json")
    require(report["red_sha256"]==RED and all(digest(varied/f)==h for f,h in
            report["files"].items()),"F648 archive or red control")
    states = report["states"]
    require(states["red"]==load(red/"run.json")["final_hash"] and
            states["final"]==load(varied/"run.json")["final_hash"] and
            states["initial"]==load(red/"run.json")["initial_hash"],"original states")
    old = np.load(varied/"schedule.npy",allow_pickle=False)
    require(old.dtype==np.int64 and np.array_equal(old,schedules()["varied"].numpy()),
            "original varied schedule")
    return proof


def admission(out,spec,proof):
    gate = verify(out,spec)
    require(gate["reader"]==proof["reader"] and gate["red_sha256"]==RED and
            gate["varied_sha256"]==VARIED,"admitted sources")
    streams = schedules()
    for arm,s in streams.items():
        name = arm+".npy"
        data = np.load(out/name,allow_pickle=False)
        require(digest(out/name)==gate["files"][name] and data.dtype==np.int64 and
                np.array_equal(data,s.numpy()),(arm,"admitted cycle"))
    return streams


def restore(prior,folder,step):
    """Check the entire optimizer, including moments, after a CPU to device reload."""
    path = folder/"final.pt"
    net,opt = acquire.reload(prior,path,step)
    saved = torch.load(path,weights_only=True,map_location="cpu")
    tensors = acquire.compare_state(saved,dict(model=net.state_dict(),optimizer=opt.state_dict()))
    require(tensors==19,(step,"checkpoint tensors"))
    return net,opt,tensors


def decisions(history,gold):
    passes = [bool(colors.passes(history["red"][s],history["varied"][s],gold)) for s in STEPS]
    a,b = (colors.condensed(history["varied"][s],gold)[0] for s in STEPS[-2:])
    # condensed returns rows for white, black, orange and pink in that order.
    shared = sorted([pair,c+4] for c,pair in (a & b).nonzero().tolist())
    stable = len(shared)>=4 and len({p for p,c in shared})>=3 and len({c for p,c in shared})>=2
    return dict(passes=passes,shared=shared,passed=all(passes[-2:]) and stable)


def hashes(out):
    return {name:digest(out/name) for name in FILES}


def train(reader,arrays,gold,proof,prior,folders,out,streams,frozen):
    require(not any((out/name).exists() for name in (*ARMS,"run.json","replay.json")),
            "fresh continuation required")
    modules,arms,history = {},{},{}
    # Match both original 512-request snapshots before either trajectory advances.
    for arm in ARMS:
        folder = folders[arm]
        net,opt,_ = restore(prior,folder,START)
        initial = initial_hash(net)
        require(initial==load(folder/"run.json")["final_hash"] and
                colors.evaluate(reader,net,arrays,gold,proof,START)==load(folder/"step1024.json"),
                (arm,"source trajectory"))
        modules[arm] = net,opt
        history[arm] = {}
        arms[arm] = dict(initial_hash=initial,source_sha256=digest(folder/"final.pt"),blocks=[])
    require(snapshot(reader)==frozen,"reader drift at 1024")
    for arm in ARMS:
        (out/arm).mkdir()
    stream = streams["varied"].cuda()
    for start,end in zip((START,*STEPS[:-1]),STEPS,strict=True):
        for arm in ARMS:
            net,opt = modules[arm]
            # Reuse each original loop, including its index layout. Both loops
            # take offsets within the fully verified second 1,024-step cycle.
            if arm=="red":
                block = acquire.extend(reader,net,opt,arrays,start-START,end-START)
            else:
                block = colors.block(reader,net,opt,arrays,stream,start-START,end-START)
            require(block["start"]==start-START and block["end"]==end-START and
                    block["positions"]==(end-start)*32*26 and
                    all(s["step"].item()==end for s in opt.state.values()),(arm,end,"progress"))
            arms[arm]["blocks"].append(dict(block,start=start,end=end))
            print(arm,"at",end,flush=True)
            row = colors.evaluate(reader,net,arrays,gold,proof,end)
            history[arm][end] = row
            save(out/arm/f"step{end}.json",row)
            require(snapshot(reader)==frozen,(arm,end,"frozen reader"))
    for arm,(net,opt) in modules.items():
        acquire.dump(net,opt,out/arm/"final.pt")
        arms[arm]["final_hash"] = initial_hash(net)
        require(arms[arm]["initial_hash"]!=arms[arm]["final_hash"],(arm,"no change"))
    return dict(arms=arms,reader=reader.info,frozen=True,files=hashes(out),
                peak_bytes=torch.cuda.max_memory_allocated(),**decisions(history,gold))


def replay(reader,arrays,gold,proof,prior,folders,out,frozen):
    result = load(out/"run.json")
    require(result["files"]==hashes(out) and result["reader"]==reader.info and
            result["frozen"] is True,"fitted files")
    arms = {}
    for arm in ARMS:
        origin = folders[arm]
        meta = result["arms"][arm]
        require(meta["source_sha256"]==digest(origin/"final.pt") and
                meta["initial_hash"]==load(origin/"run.json")["final_hash"],(arm,"parent"))
        net,_,tensors = restore(prior,out/arm,STEPS[-1])
        final = initial_hash(net)
        require(final==meta["final_hash"] and
                colors.evaluate(reader,net,arrays,gold,proof,STEPS[-1])==load(out/arm/"step2048.json")
                and snapshot(reader)==frozen,(arm,"replay"))
        arms[arm] = dict(final_hash=final,identical=True,tensors=tensors)
    history = {arm:{s:load(out/arm/f"step{s}.json") for s in STEPS} for arm in ARMS}
    require(all(result[k]==v for k,v in decisions(history,gold).items()),"verdict replay")
    return dict(run_sha256=digest(out/"run.json"),identical=True,arms=arms)


def run(mode,qwen,prior,prefix,teacher,red,varied,out,spec):
    configure()
    require(mode in ("train","replay"),"mode")
    proof = sources(prior,prefix,teacher,red,varied)
    streams = admission(out,spec,proof)
    reader = Reader(qwen)
    require(reader.info==proof["reader"] and not reader.net.training,"reader setup")
    frozen = snapshot(reader)
    arrays = read_arrays(reader,prior,teacher)
    gold = labels(reader,events("train")).cuda()
    args = (reader,arrays,gold,proof,prior,dict(red=red,varied=varied),out)
    if mode=="train":
        report = train(*args,streams,frozen)
        path = out/"run.json"
    else:
        report = replay(*args,frozen)
        path = out/"replay.json"
    require(sources(prior,prefix,teacher,red,varied)==proof,"source drift")
    admission(out,spec,proof)
    save(path,report)
    print(mode,report,flush=True)
    return report


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
