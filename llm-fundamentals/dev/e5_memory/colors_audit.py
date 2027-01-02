"""F648. Check scheduled requests and independently pair the saved training decisions.

Use only F627 training data and frozen predictions. As in F646, the student
top two determine exact answers but cannot reconstruct the reported full KL.
"""
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .acquire_audit import (GRID, STEPS, checkpoint, initial, pooled, recount,
                            reference, state_hash)
from .audit import load, require, save
from .campaign import verify
from .continue_audit import hashed, winners
from .graph_audit import digest

COLORS = "red blue green yellow white black orange pink".split()
GROUPS = {"red":range(1),"training":range(4),"unused":range(4,8)}


def schedule(a):
    require(a.dtype==np.int64 and a.shape==(1024,32,2),"request schedule layout")
    index,role = a.transpose(2,0,1)
    # Derive coordinates from the archive IDs instead of using the fit's sampler.
    step = np.arange(1024)[:,None]
    pair = np.repeat(np.arange(8),4)
    color = (index//4)%8
    require((index//32==pair).all() and (index%4==np.tile([0,2,1,3],8)).all() and
            (color==(step//2+pair//2)%4).all() and (role==(step+pair)%2).all(),
            "pair, verb, order, color or question changed")
    require((np.sort(2*color+role,axis=1)==np.repeat(np.arange(8),4)).all() and
            np.array_equal(index[::2],index[1::2]) and
            (role[::2]+role[1::2]==1).all(),"per-update coverage")
    counts = np.bincount((2*index+role).ravel(),minlength=512).reshape(8,8,4,2)
    require((counts[:,:4]==128).all() and not counts[:,4:].any(),"request frequencies")
    return dict(steps=len(a),batch=a.shape[1],requests=index.size,distinct=int((counts>0).sum()),
                repeats=128,by_color_role=counts.sum((0,2)).tolist())


def names(prior):
    events = load(prior/"train_events.json")
    pairs = []
    for g in range(8):
        grid = [e[:-1].split() for e in events[g*32:(g+1)*32]]
        actors = [grid[0][0],grid[0][6]]
        for j,row in enumerate(grid):
            require(row[3]==COLORS[j//4] and row[1]==("gave","received")[j%2] and
                    [row[0],row[6]]==(actors if j%4<2 else actors[::-1]),(g,j,"archive"))
        pairs.append(actors)
    require(len({tuple(sorted(p)) for p in pairs})==8,"pair identities")
    return pairs


def read(doc,step,gold,text,vocab,baseline):
    require(doc["step"]==step and len(doc["colors"])==8,(step,"color coverage"))
    colors = []
    for c,entry in enumerate(doc["colors"]):
        ix = np.array([32*g+4*c+j for g in range(8) for j in (0,2,1,3)])
        require(entry["archive"]==ix.tolist() and np.array_equal(gold[ix^2],gold[ix,::-1]),
                (step,c,"archive order"))
        pred,_,values = winners(entry["top"],(32,2),vocab)
        require(np.array_equal(torch.from_numpy(values).bfloat16().double().numpy(),values),
                (step,c,"non-BF16 logits"))
        scores = recount(pred,gold[ix],text[ix])
        solved = np.flatnonzero((pred==gold[ix]).reshape(8,8).all(1)).tolist()
        require(scores==entry["scores"] and len(solved)==scores["panels"],(step,c,"scores"))
        loss = entry["loss"]
        require(-1.e-5<=loss<math.inf,(step,c,"KL"))
        passed = (scores["matches"]>=48 and min(map(min,scores["cells"]))>=9 and
                  scores["panels"]>=1 and loss<baseline)
        require(entry["passed"] is passed,(step,c,"acquisition gate"))
        colors.append(dict(scores=scores,solved=solved,loss=loss,passed=passed))
    return dict(colors=colors,training=pooled(colors[:4]),unused=pooled(colors[4:]))


def compare(red,varied,group):
    def ids(arm):
        return {(p,c) for c in group for p in arm["colors"][c]["solved"]}
    before,after = ids(red),ids(varied)
    gained = after-before
    delta = sum(varied["colors"][c]["scores"]["rows"]-red["colors"][c]["scores"]["rows"]
                for c in group)
    return dict(gained=sorted(gained),lost=sorted(before-after),common=sorted(before&after),
                net=len(after)-len(before),answer_delta=delta,
                pairs=sorted({p for p,c in gained}),colors=sorted({c for p,c in gained}))


def evaluate(step,red,varied,baseline):
    changes = {name:compare(red,varied,group) for name,group in GROUPS.items()}
    held = changes["unused"]
    trained = varied["colors"][0]
    scores = trained["scores"]
    gates = dict(red_answers=scores["matches"]>=48,red_cells=min(map(min,scores["cells"]))>=9,
                 red_panel=scores["panels"]>=1,red_loss=trained["loss"]<baseline,
                 unused_answers=varied["unused"]["rows"]>=128,unused_better=held["answer_delta"]>0,
                 net_panels=held["net"]>=4,gain_pairs=len(held["pairs"])>=3,
                 gain_colors=len(held["colors"])>=2,
                 collapsed=all(r["scores"]["collapsed_panels"]==0
                               for arm in (red,varied) for r in arm["colors"]))
    return dict(step=step,red=red,varied=varied,changes=changes,decision=dict(gates,passed=all(gates.values())))


def trajectory(red,out,original,gold,text,vocab,baseline):
    history = []
    for (step,file),old in zip(GRID.items(),original["history"],strict=True):
        ref,now = load(red/file),load(out/file)
        require(step!=0 or ref==now,"initial predictions changed")
        arms = [read(doc,step,gold,text,vocab,baseline) for doc in (ref,now)]
        colors = arms[0]["colors"]
        previous = [{k:v for k,v in item.items() if k!="solved"} for item in colors]
        require(old==dict(step=step,colors=previous,unused=pooled(colors[1:])),
                (step,"F646 recount"))
        history.append(evaluate(step,*arms,baseline))
    terminal = {str(r["step"]):r["decision"] for r in history if r["step"] in (768,1024)}
    return history,terminal,all(v["passed"] for v in terminal.values())


def run(qwen,prior,prefix,teacher,red,out,spec):
    from .colors import sources
    torch.set_num_threads(1)
    gate = verify(out,spec)
    old = sources(prior,prefix,teacher,red)
    original = load(red/"audit.json")
    run,replay = load(out/"run.json"),load(out/"replay.json")
    files = hashed(out,("qualification.json","schedule.npy","final.pt",*GRID.values()))
    require(run["files"]==files and replay["run_sha256"]==digest(out/"run.json") and
            replay["identical"] is True and run["frozen"] is True,"capture or replay hashes")
    require(gate["files"]=={k:files[k] for k in ("start.json","schedule.npy")} and
            gate["proof"]==hashed(teacher,("qualification.json","audit.json","stride.json")) and
            gate["reader"]==run["reader"]==old["reader"] and gate["train"]==old["train"],
            "preflight manifest")
    require(digest(red/"audit.json")==gate["red_sha256"] and
            hashed(red,original["files"])==original["files"],"F646 baseline")

    work = schedule(np.load(out/"schedule.npy",allow_pickle=False))
    pairs = names(prior)
    gold,text,vocab,ref = reference(qwen,prior,prefix,teacher,old)
    require(ref==original["reference"],"F643 training teacher")
    history,terminal,passed = trajectory(red,out,original,gold,text,vocab,ref["probe"]["initial"]["loss"])
    require(run["passed"] is passed,"F648 terminal decision")

    seed = initial(prior)
    states = dict(initial=state_hash(seed),red=state_hash(checkpoint(red/"final.pt",1024,seed)),
                  final=state_hash(checkpoint(out/"final.pt",1024,seed)))
    require(states["initial"]==run["initial_hash"]==gate["initial_hash"]==original["states"]["initial"]
            and states["red"]==original["states"]["final"] and
            states["final"]==run["final_hash"]==replay["final_hash"],"projection states")
    positions = 0
    width = 8+len(old["suffix_ids"][0])
    for s,t,b in zip(STEPS[:-1],STEPS[1:],run["blocks"],strict=True):
        require(b["start"]==s and b["end"]==t and b["positions"]==(t-s)*32*width and
                0<b["seconds"]<math.inf and 0<b["first_gradient"]<math.inf,(s,t,"update block"))
        positions += b["positions"]
    require(positions==original["training_positions"]==work["requests"]*width,"training budget")
    files.update(hashed(out,("run.json","replay.json")))
    report = dict(files=files,spec_sha256=digest(spec),red_sha256=gate["red_sha256"],states=states,
                  training_positions=positions,schedule=work,pairs=pairs,colors=COLORS,reference=ref,
                  history=history,requests_per_arm=len(history)*512,terminal=terminal,passed=passed)
    save(out/"audit.json",report)
    print("F648 verified",report["requests_per_arm"],"decisions per arm",terminal,flush=True)
    return report


if __name__=="__main__":
    if len(sys.argv)!=8:
        sys.exit("usage: python -m e5_memory.colors_audit QWEN PRIOR PREFIX TEACHER RED OUT SPEC")
    run(*map(Path,sys.argv[1:]))
