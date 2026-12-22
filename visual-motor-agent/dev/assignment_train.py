"""Tasks 00295–296, 00300. Assign the next episode from its first 24 frames, then learn online."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from correction_model import check_base
import cross_data as data
from priming_audit import require
from recall_train import read_tape
import shared_vision
import shift_train as T
from suffix_model import costs, predict
from trace_train import original

ARMS = ("Single", "Random", "Error")
CAPACITY = ("Error", "Three", "RandomThree")
MARGINS = {"Ten":.1, "Quarter":.25, "Half":.5}


def copies(arm):
    if arm=="Single":
        return 1
    if arm in ("Random","Error"):
        return 2
    if arm in ("Three","RandomThree",*MARGINS):
        return 3
    raise ValueError("Unknown assignment")


def generator(arm):
    return np.random.default_rng(296 if arm=="RandomThree" else 295)


# Rule, first training episode, number of episodes. Only the generator uses the rule.
VISITS = (("D",0,192), ("Discs",960,480), ("A",1920,480), ("D",192,480))
GRID = (500,3000,6000,12000,24000,48000,96000,120000,192000,216000,240000)
TAPE_DIGEST = "4f3973fcb146ad4e9467c3b5f69612f0db6e96633e5bc11588edf06e38a50433"
PRIOR = 900480


def schedule(visits):
    plan, saves = [], [0]
    for world,first,n in visits:
        start = 500*len(plan)
        saves.extend(start+t for t in GRID if t <= n*500)
        if saves[-1] != start+n*500:
            saves.append(start+n*500)
        plan.extend((world,i) for i in range(first,first+n))
    return tuple(plan), tuple(saves)


PLAN, SAVES = schedule(VISITS)


def board_key(board):
    rank = data.RANK[board]
    rotations = rank[(np.arange(16)[:,None]+np.arange(16))%16]
    return min(line.tobytes() for line in ((rotations-rotations[:,:1])%16).astype(np.uint8))


def check_schedule(plan):
    # Remove both cyclic actions, including their compositions. Include the parent's
    # training set and the 128 held-out boards shared by the two letter tests.
    boards = [data.grid("A",i) for i in range(0,1920,2)]
    boards.extend(data.grid(w,i) for w,i in plan if w!="Discs")
    boards.extend(data.exam("A")["history"][0,:,-1])
    require(len(set(map(board_key,boards)))==len(boards),"Letter boards overlap")
    discs = [i for w,i in plan if w=="Discs"]
    require(len(discs)==len(set(discs)) and all(960<=i<1440 for i in discs),"Repeated or invalid motion")


def initialize(vision,discs,n):
    codec,net,first = T.setup("Pixels",vision,None)
    state,source = original(discs,960000)
    require(state["updates"]==PRIOR,"Wrong starting clock")
    trainers = [first]+[T.M.Trainer(codec,net,None) for _ in range(n-1)]
    for learner in trainers:
        bank = learner.bank
        require(bank.direct and bank.opt.param_groups[0]["lr"]==3.e-5,"Unexpected optimizer")
        bank.rows[0,0].copy_(state["weights"])
        bank.rows[0,1:].copy_(state["moments"])
        bank.steps.fill_(PRIOR)
    require(len({l.bank.rows.data_ptr() for l in trainers})==n,"Shared model storage")
    return codec,trainers,source


@torch.no_grad()
def evidence(codec,trainers,observed):
    """The only data received here are the 24 input frames."""
    require(tuple(observed.shape)==(24,64,64),"Expected 24 visible frames")
    z = codec.codes(observed[None,:16])
    target = codec.codes(observed[None,16:])
    rows = []
    for learner in trainers:
        y,p = predict(codec,learner.bank.slots[0],z)
        rows.append(costs(y,p,target,observed[None,16:])[0])
    return torch.stack(rows).cpu().numpy()


def choose(arm,loss,rng,previous=None):
    require(loss.shape==(copies(arm),2) and np.isfinite(loss).all(),
            "Invalid evidence")
    if arm in ("Random","RandomThree"):
        return int(rng.integers(copies(arm)))
    if arm in MARGINS:
        total = loss.sum(1)
        best = int(total.argmin())
        if previous is None:
            return best
        require(0<=previous<len(total),"Unknown previous writer")
        if float(total[best]) < (1-MARGINS[arm])*float(total[previous]):
            return best
        return previous
    if arm in ("Single","Error","Three"):
        return int(loss.sum(1).argmin())
    raise ValueError("Unknown assignment")


def save_snapshot(folder,tick,trainers,full):
    rows = np.stack([t.bank.rows[0].cpu().numpy() for t in trainers])
    steps = np.array([int(t.bank.steps.item()) for t in trainers],np.int64)
    require(np.isfinite(rows).all() and (rows[:,2]>=0).all(),"Invalid model")
    args = dict(weights=rows[:,0],steps=steps)
    if full:
        args["moments"] = rows[:,1:]
    # Make complete snapshots visible to read-only scorers atomically.
    tmp = folder/f"{tick}.pending"
    with tmp.open("xb") as f:
        np.savez(f,**args)
    tmp.rename(folder/f"{tick}.npz")


def train(out,arm,vision,discs,tape,*,selection=None,saves=SAVES,moments=()):
    check_schedule(PLAN)
    frames = read_tape(tape,True)
    fit(out,arm,vision,discs,frames,TAPE_DIGEST,VISITS,saves,selection=selection,moments=moments)


def fit(out,arm,vision,discs,frames,digest,visits,saves,*,selection=None,moments=(),motion_seed=None):
    """The same assignment and optimization for an independently checked visit order."""
    plan,required = schedule(visits)
    require(tuple(sorted(set(saves)))==tuple(saves) and set(required)<=set(saves)
            and saves[-1]==len(plan)*500,"Missing or invalid readings")
    require(hashlib.sha256(frames).hexdigest()==digest,"Wrong extended tape")
    n = copies(arm) if selection is None else selection["counts"].shape[-1]
    if selection is not None:
        picks = selection["chosen"]
        require(picks.shape==(len(plan),) and picks.dtype==np.uint8 and picks.max()<n,
                "Invalid writer schedule")
    codec,trainers,source = initialize(vision,discs,n)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    info = dict(arm=arm,source=source,seed=1,visits=visits,saves=saves,base_sha256=shared_vision.SHA256,
                frames_sha256=digest,prior_updates=PRIOR,model=codec.cfg,lr=T.M.LR,
                torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    if motion_seed is not None:
        info["motion_seed"] = motion_seed
    if selection is not None:
        np.savez(folder/"selection.npz",**selection)
    if arm in MARGINS:
        info["margin"] = MARGINS[arm]
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    rng = generator(arm)
    chosen = np.empty(len(plan),np.uint8)
    scores = np.empty((len(plan),n,2),np.float32) if selection is None else None
    hashes = np.empty((len(plan),32),np.uint8)
    losses = trainers[0].bank.rows.new_empty((len(plan),469,2))
    ends = set(500*np.cumsum([v[2] for v in visits]))
    save_snapshot(folder,0,trainers,True)
    start = time.monotonic()
    for i,task in enumerate(plan):
        x = data.frames(*task,frames)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(),np.uint8)
        batch = torch.from_numpy(x).cuda()
        if selection is None:
            scores[i] = evidence(codec,trainers,batch[:24].clone())
            winner = choose(arm,scores[i],rng,int(chosen[i-1]) if i else None)
        else:
            winner = int(picks[i])
        chosen[i] = winner
        frozen = [(t.bank,t.bank.rows.clone()) for j,t in enumerate(trainers) if j!=winner]
        for j in range(469):
            losses[i,j].copy_(trainers[winner].step(batch[None,j:j+32])[2:4])
        for bank,before in frozen:
            require(torch.equal(bank.rows,before),"Idle model or moments changed")
        for j,t in enumerate(trainers):
            count = int((chosen[:i+1]==j).sum())*469
            require(count==t.count and t.bank.steps.item()==PRIOR+count,"Wrong clock")
        tick = (i+1)*500
        if tick in saves:
            check_base(codec,visual)
            require(torch.isfinite(losses[:i+1]).all().item(),"Invalid update loss")
            save_snapshot(folder,tick,trainers,tick in ends or tick in moments)
        if tick in saves or tick%10000==0:
            print(arm,tick,[t.count for t in trainers],round(time.monotonic()-start,2),"seconds",flush=True)
    extra = {} if scores is None else dict(scores=scores)
    np.savez(folder/"training.npz",sha256=hashes,chosen=chosen,losses=losses.cpu().numpy(),**extra)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("out","vision","discs","tape"):
        p.add_argument("--"+item,type=Path,required=True)
    p.add_argument("--arm",choices=(*ARMS,"Three","RandomThree",*MARGINS),required=True)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args))
