"""F619. Fit a shared merge at two levels only. No suite labels enter this module."""
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from recsa_partition import levels
from .audit import load, require, save
from .model import digest, REV
from .routing import Merger, SEED

SIZE, BATCH, STEPS, REPEATS = 1024, 128, 4096, 8
TEMP = .015


@dataclass
class Archive:
    ids: np.ndarray  # original window ids, in tree order
    rows: np.ndarray  # query ids with an assigned answer in this archive
    pos: np.ndarray  # corresponding position in tree order


def dataset(work, name):
    meta = load(work/"manifest.json")
    p = work/(name+".npz")
    require(meta["revision"] == REV and meta["seed"] == SEED and
            digest(p) == meta["files"][p.name], "changed training vectors")
    with np.load(p) as z:
        x,q,pos = z["x"],z["q"],z["pos"]
    require(len(q) == len(pos) and np.array_equal(np.unique(pos),np.arange(len(x)))
            and len(x) >= SIZE, "unassigned answers")
    for arr in (x,q):
        require(arr.shape[1] == 768 and arr.dtype == np.float32 and
                np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-5), "invalid E5 vectors")
    return x,q,pos


def partition(x,pos,rng):
    # Each query belongs to one archive per pass. Complete a short final
    # archive with *distractors only* from the start of this permutation.
    order = rng.permutation(len(x))
    bucket = np.empty_like(order)
    bucket[order] = np.arange(len(order))//SIZE
    output = []
    for i, start in enumerate(range(0,len(order),SIZE)):
        ids = np.take(order,np.arange(start,start+SIZE),mode="wrap")
        require(len(np.unique(ids)) == SIZE, "repeated distractor")
        ids = ids[levels(x[ids],"Group",610,order_only=True)[1]]
        rows = np.flatnonzero(bucket[pos] == i)
        reverse = np.full(len(order),-1)
        reverse[ids] = np.arange(SIZE)
        local = reverse[pos[rows]]
        require(len(rows) and local.min() >= 0 and np.array_equal(ids[local],pos[rows]), "bad target")
        output.append(Archive(ids, rows, local))
    require(sum(len(a.rows) for a in output) == len(pos), "question coverage")
    return output


def objectives(stages, queries, pos, true_scores, slots):
    """Listwise retrieval. Equal weights for annotated evidence and flat-score distillation."""
    losses = []
    for depth, v in enumerate(stages,1):
        width = (2**depth)*slots
        teacher = true_scores.reshape(len(queries),-1,width).amax(-1)
        student = (queries @ v.T).reshape(len(queries),-1,slots).amax(-1)
        logp = F.log_softmax(student/TEMP,dim=1)
        soft = F.softmax(teacher/TEMP,dim=1)
        hard = F.nll_loss(logp, pos//width)
        distill = -(soft*logp).sum(1).mean()
        losses.append(torch.stack((hard,distill)))
    return torch.stack(losses)


def loss(net, x, q, pos):
    return objectives(net.stack(x,2), q, pos, q @ x.T, net.slots)


@torch.no_grad()
def validation(net, val, groups):
    net.eval()
    x, qs, _ = val
    total = 0
    for a in groups:
        trainable = torch.from_numpy(x[a.ids]).cuda()
        stages = net.stack(trainable,2)
        for start in range(0,len(a.rows),512):
            q = torch.from_numpy(qs[a.rows[start:start+512]]).cuda()
            pos = torch.from_numpy(a.pos[start:start+512]).cuda()
            total = total + len(q)*objectives(stages,q,pos,q @ trainable.T,net.slots)
    net.train()
    return (total/len(qs)).cpu().numpy()


def schedule(data):
    x,_,pos = data
    rng = np.random.default_rng(SEED)
    groups = []
    for i in range(REPEATS):
        groups.extend(partition(x,pos,rng))
    # Use the identical stream of positive question ids across models.
    weights = np.asarray([len(a.rows) for a in groups], dtype=float)
    trial = rng.choice(len(groups),STEPS,p=weights/weights.sum())
    ids = np.vstack([a.ids for a in groups])
    rows, loc = [],[]
    for group in trial:
        a = groups[group]
        selected = rng.integers(len(a.rows),size=BATCH)
        rows.append(a.rows[selected])
        loc.append(a.pos[selected])
    arrays = [ids,trial,np.stack(rows),np.stack(loc)]
    require(np.array_equal(pos[arrays[2]],ids[trial[:,None],arrays[3]]), "bad stream")
    fingerprint = sha256()
    for v in arrays:
        fingerprint.update(v.tobytes())
    return tuple(torch.from_numpy(t).cuda() for t in arrays), fingerprint.hexdigest()


def fit(arm, stream, data, valid, groups, out):
    torch.manual_seed(SEED)
    net = Merger(arm).cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=.01)
    x,q = data
    ids,trial,rows,positions = stream
    first = validation(net,valid,groups)
    path = out/(arm+".pt")
    require(not path.exists(), "fresh destination required")
    best = math.inf
    history = [dict(step=0, dev=first.tolist(), mean=float(first.mean()))]
    print(arm, "initial", history[0], flush=True)
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    tracker = torch.zeros(2,2, device="cuda")
    last = 0
    for i in range(STEPS):
        step = i+1
        # 128-step warmup and cosine decay to 10% of peak.
        lr = 3e-4*min(step/128,1)*(.55+.45*math.cos(math.pi*max(0,step-128)/(STEPS-128)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        scores = loss(net, x[ids[trial[i]]], q[rows[i]], positions[i])
        objective = scores.mean()
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        tracker += scores.detach()
        if step in (16,64,128) or step%256 == 0:
            current = validation(net,valid,groups)
            metric = float(current.mean())
            train = (tracker/(step-last)).cpu().numpy()
            require(np.isfinite(current).all() and np.isfinite(train).all(), "nonfinite")
            tracker.zero_()
            last = step
            if metric < best:
                torch.save(net.state_dict(), path)
                best, chosen = metric, step
            row = dict(step=step,dev=current.tolist(),mean=metric,train=train.tolist(),
                       lr=lr,grad_norm=float(norm),seconds=perf_counter()-start)
            print(arm,step,"train",round(float(train.mean()),6),"dev",round(metric,6),
                  "best",chosen,"seconds",round(row["seconds"],1),flush=True)
            history.append(row)
            save(out/(arm+"_curve.json"),history)
    return dict(step=chosen, initial=float(first.mean()),best=best, sha256=digest(path),
                parameters=sum(p.numel() for p in net.parameters()),bytes=path.stat().st_size,
                seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())


def run(work,out):
    require(not (out/"training.json").exists(),"training already exists")
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    train,valid = dataset(work,"train"),dataset(work,"dev")
    print("Window and query counts",[(len(a[0]),len(a[1])) for a in (train,valid)],flush=True)
    start = perf_counter()
    stream, signature = schedule(train)
    groups = partition(valid[0], valid[2],np.random.default_rng(SEED+1))
    vectors = tuple(torch.from_numpy(x).cuda() for x in train[:2])
    info = dict(seed=SEED,steps=STEPS,archives=REPEATS,queries=BATCH,windows=SIZE,
                temp=TEMP,stream_sha256=signature,manifest=digest(work/"manifest.json"),
                torch=torch.__version__,device=torch.cuda.get_device_name(),
                prep_s=perf_counter()-start,arms={})
    print("Stream",signature,info["prep_s"],flush=True)
    for arm in ("B","C","D"):
        info["arms"][arm] = fit(arm,stream,vectors,valid,groups,out)
        save(out/"training.json",info)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
