"""F654. Independently recount the Red and Varied continuations on CPU.

Panel IDs are [pair, color] in the original F627 training archive. The
student's top two determine its scored choices, not its full KL divergence.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .acquire_audit import checkpoint, initial, reference, state_hash
from .audit import load, require, save
from .campaign import verify
from .colors_audit import COLORS, GROUPS, evaluate, names, read, schedule, trajectory
from .continue_audit import hashed
from .graph_audit import digest

ARMS = ("red","varied")
STEPS = (1024,1280,1536,1792,2048)
PINS = {"red":"77ee077e21fb182637c06285259d225762183f0255e050a43d6e660eeb4a99cc",
        "varied":"81925f8397aa4115ee020d7bf5829d1cc32a40202d106014779ac19344d51fb0"}


def schedules(red,varied,previous):
    """Reconstruct the entire continuation by absolute step, pair and slot."""
    for stream in (red,varied,previous):
        require(stream.dtype==np.int64 and stream.shape==(1024,32,2),"request schedule shape")
    require(np.array_equal(varied,previous),"F648 schedule changed")
    steps = np.arange(STEPS[0],STEPS[-1])[:,None]
    pair = np.repeat(np.arange(8),4)
    base = 32*pair+np.tile([0,2,1,3],8)
    roles = (steps+pair)%2
    for key,stream,colors in (("red",red,0),("varied",varied,(steps//2+pair//2)%4)):
        require((stream[...,0]==base+4*colors).all() and np.array_equal(stream[...,1],roles),
                (key,"IDs, order or roles"))
    counts = np.bincount((2*red[...,0]+red[...,1]).ravel(),minlength=512).reshape(8,8,4,2)
    require((counts[:,0]==512).all() and not counts[:,1:].any(),"Red repetition")
    return dict(red=dict(steps=len(red),batch=32,requests=roles.size,distinct=64,repeats=512,
                         by_color_role=counts.sum((0,2)).tolist()),varied=schedule(varied))


def panels(row,arm,colors):
    return {(pair,c) for c in colors for pair in row[arm]["colors"][c]["solved"]}


def transitions(history):
    """Record turnover relative to the preceding observation, including the seam at 1024."""
    history[0]["transition"] = None
    for before,after in zip(history,history[1:]):
        change = {"from_step":before["step"]}
        for arm in ARMS:
            change[arm] = {}
            for group,colors in GROUPS.items():
                a,b = (panels(r,arm,colors) for r in (before,after))
                change[arm][group] = dict(kept=sorted(a&b),gained=sorted(b-a),lost=sorted(a-b))
        after["transition"] = change


def decision(history):
    """Intersect all unused Varied successes, not only Varied's gains over Red."""
    require([r["step"] for r in history[-2:]]==list(STEPS[-2:]),"terminal steps")
    terminal = {str(r["step"]):r["decision"] for r in history[-2:]}
    a,b = (panels(r,"varied",GROUPS["unused"]) for r in history[-2:])
    kept = a&b
    pairs = sorted({p for p,c in kept})
    colors = sorted({c for p,c in kept})
    shared = dict(panels=[list(i) for i in sorted(kept)],pairs=pairs,colors=colors,
                  passed=len(kept)>=4 and len(pairs)>=3 and len(colors)>=2)
    return terminal,shared,shared["passed"] and all(d["passed"] for d in terminal.values())


def predictions(out,folders,original,gold,text,vocab,baseline,run):
    # Recount both archived trajectories from the saved logits. F648's CPU
    # scorer serializes ordered (pair, color) tuples as JSON arrays.
    history,old_final,old_pass = trajectory(folders["red"],folders["varied"],original["red"],
                                           gold,text,vocab,baseline)
    archived = original["varied"]
    require(json.loads(json.dumps(history))==archived["history"] and old_final==archived["terminal"]
            and old_pass is archived["passed"],"F648 recount or endpoint")
    require([r["step"] for r in history[-2:]]==[768,1024] and
            [r["varied"]["unused"]["panels"] for r in history[-2:]]==[2,5] and
            [r["red"]["unused"]["panels"] for r in history[-2:]]==[0,0],"previous observations")
    flags = []
    for step in STEPS[1:]:
        arms = [read(load(out/arm/f"step{step}.json"),step,gold,text,vocab,baseline) for arm in ARMS]
        row = evaluate(step,*arms,baseline)
        flags.append(row["decision"]["passed"])
        history.append(row)
    transitions(history)
    terminal,shared,passed = decision(history)
    require(len(run["passes"])==len(flags) and all(a is b for a,b in zip(flags,run["passes"]))
            and run["shared"]==shared["panels"] and run["passed"] is passed,
            "checkpoint or persistence decision")
    return dict(history=history,terminal=terminal,shared=shared,passed=passed)


def manifests(out,gate,proof,folders):
    run,replay = load(out/"run.json"),load(out/"replay.json")
    names = ["qualification.json","red.npy","varied.npy"]
    for arm in ARMS:
        names.extend(f"{arm}/step{s}.json" for s in STEPS[1:])
        names.append(f"{arm}/final.pt")
    files = hashed(out,names)
    require(run["files"]==files and gate["files"]=={k:files[k] for k in ("red.npy","varied.npy")}
            and replay["run_sha256"]==digest(out/"run.json"),"continuation files")
    require(replay["identical"] is True and run["frozen"] is True and
            run["reader"]==gate["reader"]==proof["reader"] and
            run["arms"].keys()==replay["arms"].keys()==set(ARMS),"reader or replay")
    original = {}
    for arm,folder in folders.items():
        require(digest(folder/"audit.json")==gate[arm+"_sha256"]==PINS[arm],(arm,"audit pin"))
        original[arm] = old = load(folder/"audit.json")
        require(hashed(folder,old["files"])==old["files"],(arm,"previous files"))
    require(original["varied"]["red_sha256"]==PINS["red"],"F648 comparator")
    files.update(hashed(out,("run.json","replay.json")))
    return run,replay,files,original


def states(out,folders,original,run,replay,prior,width):
    seed = initial(prior)
    result = dict(initial=state_hash(seed))
    positions = {}
    for arm,folder in folders.items():
        meta = run["arms"][arm]
        saved = replay["arms"][arm]
        before = checkpoint(folder/"final.pt",1024,seed)
        after = checkpoint(out/arm/"final.pt",2048,before)
        start,end = state_hash(before),state_hash(after)
        old = original[arm]
        require(result["initial"]==old["states"]["initial"] and
                start==meta["initial_hash"]==old["states"]["final"] and
                meta["source_sha256"]==old["files"]["final.pt"] and
                end==meta["final_hash"]==saved["final_hash"] and start!=end and
                saved["identical"] is True and saved["tensors"]==19,(arm,"continuation state"))
        result[arm] = dict(initial=start,final=end)
        total = 0
        for s,t,b in zip(STEPS[:-1],STEPS[1:],meta["blocks"],strict=True):
            require(b["start"]==s and b["end"]==t and b["positions"]==(t-s)*32*width and
                    0<b["first_gradient"]<math.inf and 0<b["seconds"]<math.inf,(arm,s,t,"updates"))
            total += b["positions"]
        require(total==old["training_positions"]==1024*32*width,(arm,"position budget"))
        positions[arm] = total
    require(len({result[k][i] for k in ARMS for i in ("initial","final")})==4,"duplicated state")
    return result,positions


def run(qwen,prior,prefix,teacher,red,varied,out,spec):
    from .persist_colors import sources
    torch.set_num_threads(1)
    gate = verify(out,spec)
    proof = sources(prior,prefix,teacher,red,varied)
    folders = dict(red=red,varied=varied)
    capture,replay,files,original = manifests(out,gate,proof,folders)
    streams = schedules(*(np.load(f,allow_pickle=False) for f in
                           (out/"red.npy",out/"varied.npy",varied/"schedule.npy")))
    pairs = names(prior)
    require(streams["varied"]==original["varied"]["schedule"] and
            original["varied"]["pairs"]==pairs and original["varied"]["colors"]==COLORS,
            "archive or training schedule")
    gold,text,vocab,ref = reference(qwen,prior,prefix,teacher,proof)
    require(all(old["reference"]==ref for old in original.values()),"F643 teacher")
    checks = predictions(out,folders,original,gold,text,vocab,ref["probe"]["initial"]["loss"],capture)
    hashes,positions = states(out,folders,original,capture,replay,prior,8+len(proof["suffix_ids"][0]))
    report = dict(files=files,spec_sha256=digest(spec),red_sha256=PINS["red"],varied_sha256=PINS["varied"],
                  states=hashes,training_positions=positions,schedules=streams,pairs=pairs,colors=COLORS,
                  reference=ref,requests_per_arm=512*len(checks["history"]),
                  new_requests_per_arm=512*(len(STEPS)-1),**checks)
    save(out/"audit.json",report)
    print("F654 verified",report["requests_per_arm"],"decisions per arm",report["terminal"],
          "shared",report["shared"],"passed",report["passed"],flush=True)
    return report


if __name__=="__main__":
    if len(sys.argv)!=9:
        sys.exit("usage: python -m e5_memory.persist_audit QWEN PRIOR PREFIX TEACHER RED VARIED OUT SPEC")
    run(*map(Path,sys.argv[1:]))
