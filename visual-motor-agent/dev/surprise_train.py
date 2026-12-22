"""Task 00308. A familiar visual pattern can still surprise its closest predictor."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import assignment_train as base
import cross_data as data
from correction_model import check_base
from priming_audit import require
import shared_vision
from spread_inputs import chunks, feature
from spread_run import winner
from stream_live import save
from suffix_model import WORLDS, visible


ARMS = ("Near","Surprise")
VISITS = (("A",5000,480),("D",8000,192),("Discs",120,480),("A",5480,240),("D",8192,240))
PLAN,SAVES = base.schedule(VISITS)
ENDS = (240000,336000,576000,696000,816000)
TAPE = "368ff38caff451b8485c55012a23bc43574baa9965f5e572b3914d06924d10d3"


def recording(tape):
    x = np.load(tape,mmap_mode="r",allow_pickle=False)
    require(x.shape==(300000,64,64) and x.dtype==np.uint8 and hashlib.sha256(x).hexdigest()==TAPE,
            "Expected 300k frames from the second training seed")
    return x


def check_inputs():
    old = [data.grid("A",i) for i in range(0,1920,2)]
    old.extend(data.exam("A")["history"][0,:,-1])
    old.extend(data.grid(w,j) for w,j in base.PLAN if w!="Discs")
    old.extend(data.grid(w,j) for w,j in PLAN if w!="Discs")
    orbits = set(map(base.board_key,old))
    require(len(orbits)==len(old),"Repeated letter grid")
    require([i for w,i in PLAN if w=="Discs"]==list(range(120,600)),"Repeated motion")


def observed(frames):
    for w,i in PLAN:
        if w=="Discs":
            yield frames[500*i:500*i+24]
        else:
            yield data.render(data.episode(w,i)[:24])


@torch.inference_mode()
def prepare(out,vision,tape):
    check_inputs()
    codec = shared_vision.load("cpu",folder=vision)

    def encode(x):
        return np.concatenate([feature(codec.codes(b).numpy()) for b in chunks(x)])

    arrays = dict(features=encode(np.stack(list(observed(recording(tape))))))
    for w in WORLDS:
        arrays[w] = encode(visible(w))
    out.mkdir(exist_ok=True,parents=True)
    save(out/"features.npz",arrays)


def near(sums,counts,key,previous):
    choice = winner("Half",sums,counts,key)
    if previous is not None and choice!=previous and counts[choice]>0:
        pair = sums[[choice,previous]]
        a,b = (pair @ key)/np.linalg.norm(pair,axis=1)
        if a-b<=.05:
            return previous
    return choice


def gate(arm,proposal,counts,means,score):
    """Use only statistics available before any updates on the new episode."""
    if arm=="Near" or counts[proposal]<32 or score[proposal]<=3*means[proposal]:
        return proposal,False
    eligible = (counts>=32) & (score<=3*means) & (score<score[proposal])
    if eligible.any():
        return int(np.where(eligible,score,np.inf).argmin()),True
    free = np.flatnonzero(counts==0)
    return (int(free[0]) if len(free) else proposal),True


def lookup(sums,counts,keys):
    known = np.flatnonzero(counts)
    if not known.size:
        return np.zeros(len(keys),np.uint8)
    v = sums[known]
    scores = (v @ keys.T)/np.linalg.norm(v,axis=1,keepdims=True)
    result = known[scores.argmax(0)]
    free = np.flatnonzero(counts==0)
    if free.size:
        result[scores.max(0)<.50] = free[0]
    return result.astype(np.uint8)


class Selector:
    def __init__(self,arm):
        require(arm in ARMS,"Unknown rule")
        self.arm = arm
        self.sums = np.zeros((3,4096),np.float64)
        self.counts = np.zeros(3,np.int64)
        self.means = np.zeros(3,np.float64)
        self.previous = None

    def observe(self,key,costs):
        score = costs.sum(1).astype(np.float64)
        require(np.isfinite(score).all(),"Invalid evidence")
        proposal = near(self.sums,self.counts,key,self.previous)
        j,alarm = gate(self.arm,proposal,self.counts,self.means,score)
        self.counts[j] += 1
        self.sums[j] += key
        self.means[j] += (score[j]-self.means[j])/min(32,int(self.counts[j]))
        self.previous = j
        return j,proposal,alarm


def train(out,arm,vision,discs,tape):
    check_inputs()
    frames = recording(tape)
    codec,trainers,source = base.initialize(vision,discs,3)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    folder = out/arm
    folder.mkdir(parents=True,exist_ok=False)
    info = dict(arm=arm,source=source,seed=1,motion_seed=2,visits=VISITS,saves=SAVES,
                base_sha256=shared_vision.SHA256,frames_sha256=TAPE,prior_updates=base.PRIOR,model=codec.cfg,
                lr=base.T.M.LR,torch=str(torch.__version__),cuda=torch.version.cuda,device=torch.cuda.get_device_name())
    (folder/"info.json").write_text(json.dumps(info,indent=2)+"\n")
    with np.load(out/"features.npz") as f:
        keys,held = f["features"],{w:f[w] for w in WORLDS}
    route = Selector(arm)
    chosen = np.empty(len(PLAN),np.uint8)
    scores = np.empty((len(PLAN),3,2),np.float32)
    hashes = np.empty((len(PLAN),32),np.uint8)
    losses = trainers[0].bank.rows.new_empty((len(PLAN),469,2))
    # Publish only the observed prefix at each completed visit. Evaluation
    # lookups are read-only and have no effect on the route or the predictors.
    log = dict(near=np.zeros(len(PLAN),np.uint8),alarm=np.zeros(len(PLAN),bool))
    for k in ("sums","counts","means"):
        a = getattr(route,k)
        log[k] = np.zeros((len(SAVES),*a.shape),a.dtype)
    for w in WORLDS:
        log[w+"_route"] = np.zeros((len(SAVES),len(held[w])),np.uint8)

    def snapshot(tick):
        idx = SAVES.index(tick)
        for k in ("sums","counts","means"):
            log[k][idx] = getattr(route,k)
        for w in WORLDS:
            log[w+"_route"][idx] = lookup(route.sums,route.counts,held[w])
        if tick in ENDS:
            tmp = folder/"selection.pending"
            with tmp.open("xb") as f:
                np.savez(f,**log)
            tmp.replace(folder/"selection.npz")
        base.save_snapshot(folder,tick,trainers,tick in ENDS or tick==0)

    snapshot(0)
    start = time.monotonic()
    for i,task in enumerate(PLAN):
        x = data.frames(*task,frames)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(),np.uint8)
        batch = torch.from_numpy(x).cuda()
        scores[i] = base.evidence(codec,trainers,batch[:24].clone())
        pick,log["near"][i],log["alarm"][i] = route.observe(keys[i],scores[i])
        chosen[i] = pick
        idle = [(t.bank,t.bank.rows.clone()) for j,t in enumerate(trainers) if j!=pick]
        for j in range(469):
            losses[i,j].copy_(trainers[pick].step(batch[None,j:j+32])[2:4])
        for bank,before in idle:
            require(torch.equal(bank.rows,before),"Idle model or moments changed")
        for j,t in enumerate(trainers):
            count = int(route.counts[j])*469
            require(count==t.count and t.bank.steps.item()==base.PRIOR+count,"Wrong optimizer clock")
        tick = (i+1)*500
        if tick in SAVES:
            check_base(codec,visual)
            require(torch.isfinite(losses[:i+1]).all().item(),"Invalid training loss")
            snapshot(tick)
        if tick in SAVES or tick%10000==0:
            print(arm,tick,route.counts.tolist(),int(log["alarm"].sum()),round(time.monotonic()-start,2),
                  "seconds",flush=True)
    np.savez(folder/"training.npz",sha256=hashes,chosen=chosen,scores=scores,losses=losses.cpu().numpy())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","tape"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--discs",type=Path)
    p.add_argument("--arm",choices=ARMS)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.arm is None:
        prepare(args.out,args.vision,args.tape)
    else:
        if args.discs is None:
            p.error("--discs is required for training")
        with torch.cuda.stream(torch.cuda.Stream()):
            train(**vars(args))
