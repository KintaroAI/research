"""F621. Two independent changes to the F619 single-vector objective."""
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .audit import load, require, save
from .model import digest
from .repair import TRAIN, reference
from .route_learn import (dataset, schedule, partition, objectives, SEED, STEPS, BATCH,
                          SIZE, REPEATS, TEMP, Merger)


def layout(choices):
    """Index the concatenated raw/pair/quartet bank. Each leaf gets one owner."""
    n = 4*len(choices)
    require(n==SIZE and np.array_equal(np.bincount(choices),[85,85,86]), "bad mixed counts")
    leaf = np.arange(n)
    depth = choices[leaf//4]
    slot = np.array([0,n,n+n//2])[depth] + (leaf >> depth)
    ids, owner, counts = np.unique(slot,return_inverse=True,return_counts=True)
    require(len(ids)==596 and np.array_equal(counts[owner],1<<depth)
            and np.array_equal(ids[owner],slot), "overlap or missing leaf")
    return ids,owner


def layouts(n, seed):
    rng = np.random.default_rng(seed)
    template = np.repeat([0,1,2],[85,85,86])
    return tuple(np.stack(t) for t in zip(*(layout(rng.permutation(template)) for _ in range(n))))


def moment_loss(x, stages):
    def stats(rows):
        var,mean = torch.var_mean(rows,dim=0,correction=0)
        return mean,(var+1e-8).sqrt()
    center,scale = stats(x.detach())
    penalties = []
    for z in stages:
        mean,std = stats(z)
        penalties.append((mean-center).square().sum()+(std-scale).square().sum())
    return torch.stack(penalties).mean()


def mixed_loss(stages, q, fine, pos, ids, owners):
    # Distill the maximum original score in each disjoint candidate.
    m = len(q)
    maxima = torch.cat([fine]+[fine.reshape(m,-1,w).amax(-1) for w in (2,4)],dim=1)
    all_scores = torch.cat([fine]+[q@v.T for v in stages],dim=1)
    logits = F.log_softmax(all_scores.index_select(1,ids)/TEMP,dim=1)
    target = F.softmax(maxima.index_select(1,ids)/TEMP,dim=1)
    hard = F.nll_loss(logits,owners[pos])
    return (hard-(target*logits).sum(1).mean())*.5


def objective(arm, x, stages, q, pos, mix=None):
    fine = q@x.T
    parts = objectives(stages,q,pos,fine,1)
    main = parts.mean()
    if arm=="L":
        aux = moment_loss(x,stages)
        total = main+aux
    else:
        require(arm=="M","unknown objective")
        aux = mixed_loss(stages,q,fine,pos,*mix)
        total = .5*(main+aux)
    return parts,aux,total


@torch.no_grad()
def evaluate(arm,net,valid,groups,fixed):
    net.eval()
    x,qs,_ = valid
    main,extra = 0,0
    for i,a in enumerate(groups):
        keys = torch.from_numpy(x[a.ids]).cuda()
        stages = net.stack(keys,2)
        for start in range(0,len(a.rows),512):
            q = torch.from_numpy(qs[a.rows[start:start+512]]).cuda()
            pos = torch.from_numpy(a.pos[start:start+512]).cuda()
            dev,aux,_ = objective(arm,keys,stages,q,pos,(fixed[0][i],fixed[1][i]))
            main = main + len(q)*dev
            extra = extra + len(q)*aux
    net.train()
    scores = (main/len(qs)).cpu().numpy()
    return dict(dev=scores.tolist(), mean=float(scores.mean()), aux=float(extra/len(qs)))


def fit(arm,stream,data,valid,groups,mixtures,fixed,out,baseline):
    torch.manual_seed(SEED)
    net = Merger("C").cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    checkpoint = out/(arm+".pt")
    require(not checkpoint.exists(),"new destination required")
    ids,trial,rows,positions = stream
    x,q = data
    best = math.inf
    history = [dict(step=0,**evaluate(arm,net,valid,groups,fixed))]
    require(abs(history[0]["mean"]-baseline)<1e-6, "initial loss drift")
    print(arm,history[0],flush=True)
    torch.cuda.reset_peak_memory_stats()
    tracker = torch.zeros(6,device="cuda")
    start = perf_counter()
    last = 0
    for i in range(STEPS):
        step = i+1
        lr = 3e-4*min(step/128,1)*(.55+.45*math.cos(math.pi*max(0,step-128)/(STEPS-128)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        keys = x[ids[trial[i]]]
        stages = net.stack(keys,2)
        parts,extra,total = objective(arm,keys,stages,q[rows[i]],positions[i],
                                      (mixtures[0][i],mixtures[1][i]))
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        tracker[:4] += parts.detach().flatten()
        tracker[4] += extra.detach()
        tracker[5] += total.detach()
        if step in (16,64,128) or step%256==0:
            stats = evaluate(arm,net,valid,groups,fixed)
            train = (tracker/(step-last)).cpu().numpy()
            require(np.isfinite(train).all() and math.isfinite(stats["mean"]+stats["aux"]),
                    "nonfinite loss")
            if stats["mean"]<best:
                torch.save(net.state_dict(),checkpoint)
                best,chosen = stats["mean"],step
            history.append(dict(step=step,**stats,train=train[:4].reshape(2,2).tolist(),
                                train_aux=float(train[4]),train_total=float(train[5]),
                                lr=lr,grad_norm=float(grad),seconds=perf_counter()-start))
            save(out/(arm+"_curve.json"),history)
            print(arm,step,"dev",round(stats["mean"],6),"aux",round(stats["aux"],6),
                  "selected",chosen,"seconds",round(history[-1]["seconds"],1),flush=True)
            tracker.zero_()
            last = step
    return dict(step=chosen,initial=history[0]["mean"],best=best,sha256=digest(checkpoint),
                parameters=sum(p.numel() for p in net.parameters()),bytes=checkpoint.stat().st_size,
                seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())


def qualified(work,out,spec):
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(root))
    from research_lab.preflight import Requirement, assess
    doc,evidence = load(spec),load(out/"qualification.json")
    require(evidence["spec_sha256"]==digest(spec) and doc["plan_sha256"]==digest(root/doc["plan"])
            and evidence["manifest"]==digest(work/"manifest.json")==reference()["manifest"],
            "changed plan or input")
    tests = [Requirement(**v) for t in ("input","control","measurement") for v in doc[t]]
    obs = {(v["metric"],v["group"]):(v["value"],v["count"]) for v in evidence["observations"]}
    require(len(tests)==len(obs)==len(evidence["observations"]) and
            assess(doc["claim"],tests,obs)["passed"],"setup failed")


def run(work,out,spec):
    qualified(work,out,spec)
    require(not (out/"training.json").exists(),"fresh training destination")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    base = reference()
    train,valid = dataset(work,"train"),dataset(work,"dev")
    stream, signature = schedule(train)
    require(signature==base["stream_sha256"], "different archive stream")
    groups = partition(valid[0], valid[2], np.random.default_rng(SEED+1))
    vectors = tuple(torch.from_numpy(x).cuda() for x in train[:2])
    rng = layouts(STEPS,6210)
    layout_hash = sha256(b"".join(v.tobytes() for v in rng)).hexdigest()
    mixtures = tuple(torch.from_numpy(x).cuda() for x in rng)
    fixed = tuple(torch.from_numpy(x).cuda() for x in layouts(len(groups),6211))
    meta = dict(seed=SEED,steps=STEPS,archives=REPEATS,queries=BATCH,windows=SIZE,
                temp=TEMP,stream_sha256=signature,manifest=base["manifest"],layout_sha256=layout_hash,
                torch=torch.__version__,device=torch.cuda.get_device_name(),arms={})
    for arm in TRAIN:
        meta["arms"][arm] = fit(arm,stream,vectors,valid,groups,mixtures,fixed,out,
                                base["arms"]["C"]["initial"])
        save(out/"training.json",meta)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
