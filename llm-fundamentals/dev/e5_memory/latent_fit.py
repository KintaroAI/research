"""F625. Keep F619 C retrieval fixed and add a masked or visible latent target."""
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audit import load, require, save
from .campaign import verify
from .latent_context import contexts
from .model import digest
from .repair import reference
from .route_learn import (BATCH, REPEATS, SEED, SIZE, STEPS, TEMP, dataset, loss,
                          partition, schedule, validation)
from .routing import D, Merger

TRAIN = ("J","S","R")
AUX_SEED = 625


def center(x):
    return torch.from_numpy(x.mean(0,dtype=np.float64).astype(np.float32))


class Predictor(nn.Module):
    """The online tree never receives this training-only decoder."""
    def __init__(self, mu):
        super().__init__()
        self.register_buffer("center",mu.detach().clone())
        self.project = nn.Sequential(nn.Linear(D,96),nn.GELU(),nn.LayerNorm(96),nn.Linear(96,4*D))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self,z):
        anchor = z-self.center
        correction = self.project(anchor*D**.5).reshape(-1,4,D)/D**.5
        return F.normalize(anchor[:,None,:]+correction,dim=-1)


def predictor(out,arm):
    info = load(out/"training.json")["arms"][arm]
    path = out/f"{arm}_predictor.pt"
    require(digest(path)==info["head_sha256"],"predictor changed")
    head = Predictor(torch.zeros(D))
    head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return head.eval().requires_grad_(False)


def encode(net,head,x,ids):
    # Restrict reads before any grouping. Four consecutive rows form
    # one example, with two binary merges and no interaction across rows.
    visible = x[ids[:,:4].reshape(-1)]
    first,second = net.stack(visible,2)
    return head(second),first,second


def objective(arm,head,y,x,ids):
    if arm not in TRAIN:
        raise ValueError(arm)
    with torch.no_grad():
        cols = {"J":slice(4,5),"S":slice(5,6),"R":slice(0,4)}[arm]
        targets = F.normalize(x[ids[:,cols]]-head.center,dim=-1)
    return 1-(y*targets).sum(-1).mean()


def stream_ids(idx):
    sample = np.random.default_rng(AUX_SEED).integers(len(idx),size=(STEPS,BATCH))
    return torch.from_numpy(idx[sample]),sha256(idx[sample].tobytes()).hexdigest()


def init(mu):
    torch.manual_seed(SEED)
    model = Merger("C").cuda()
    torch.manual_seed(AUX_SEED)
    head = Predictor(mu).cuda()
    return model,head


@torch.no_grad()
def evaluate(arm,net,head,valid,groups,dev_x,dev_idx):
    dev = validation(net,valid,groups)
    net.eval()
    head.eval()
    aux = 0
    for ids in dev_idx.split(256):
        y = encode(net,head,dev_x,ids)[0]
        aux = aux + len(ids)*objective(arm,head,y,dev_x,ids)
    net.train()
    head.train()
    return dict(dev=dev.tolist(),mean=float(dev.mean()),aux=float(aux/len(dev_idx)))


def fit(arm,stream,auxiliary,x,q,mu,valid,groups,dev,baseline,out):
    net,head = init(mu)
    params = list(net.parameters())+list(head.parameters())
    opt = torch.optim.AdamW(params,lr=3.e-4,weight_decay=.01)
    checkpoint = out/f"{arm}.pt"
    extra = out/f"{arm}_predictor.pt"
    require(not checkpoint.exists() and not extra.exists(),"fresh fit required")
    ids,trial,rows,positions = stream
    def measure():
        return evaluate(arm,net,head,valid,groups,*dev)
    best = math.inf
    hist = [dict(step=0,**measure())]
    require(abs(hist[0]["mean"]-baseline)<1.e-6,"initial loss drift")
    print(arm,"initial",hist[0],flush=True)
    tracker = torch.zeros(6,device="cuda")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    last = 0
    for i in range(STEPS):
        step = i+1
        lr = 3e-4*min(step/128,1)*(.55+.45*math.cos(math.pi*max(0,step-128)/(STEPS-128)))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        parts = loss(net,x[ids[trial[i]]],q[rows[i]],positions[i])
        context = auxiliary[i]
        y = encode(net,head,x,context)[0]
        aux = objective(arm,head,y,x,context)
        total = parts.mean()+aux
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        tracker[:4] += parts.detach().flatten()
        tracker[4] += aux.detach()
        tracker[5] += total.detach()
        if step in (16,64,128) or step%256==0:
            stats = measure()
            train = (tracker/(step-last)).cpu().numpy()
            require(np.isfinite(train).all() and math.isfinite(stats["mean"]+stats["aux"]),
                    "nonfinite loss")
            if stats["mean"]<best:
                torch.save(net.state_dict(),checkpoint)
                torch.save(head.state_dict(),extra)
                best,chosen = stats["mean"],step
            hist.append(dict(step=step,**stats,train=train[:4].reshape(2,2).tolist(),
                       train_aux=float(train[4]),train_total=float(train[5]),
                       lr=lr,grad_norm=float(grad),seconds=perf_counter()-start))
            save(out/(arm+"_curve.json"),hist)
            print(arm,step,"dev",round(stats["mean"],6),"aux",round(stats["aux"],6),
                  "selected",chosen,"seconds",round(hist[-1]["seconds"],1),flush=True)
            tracker.zero_()
            last = step
    require(not x.requires_grad and not q.requires_grad and not head.center.requires_grad,
            "unfrozen E5")
    return dict(step=chosen,initial=hist[0]["mean"],best=best,sha256=digest(checkpoint),
                parameters=sum(p.numel() for p in net.parameters()),bytes=checkpoint.stat().st_size,
                head_parameters=sum(p.numel() for p in head.parameters()),head_sha256=digest(extra),
                seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated())


def run(work,out,spec):
    proof = verify(out,spec)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    base = reference()
    require(digest(work/"manifest.json")==base["manifest"]==proof["manifest"],"manifest")
    train,valid = dataset(work,"train"),dataset(work,"dev")
    stream,signature = schedule(train)
    require(signature==base["stream_sha256"],"changed retrieval sampler")
    groups = partition(valid[0],valid[2],np.random.default_rng(SEED+1))
    vectors = tuple(torch.from_numpy(x).cuda() for x in train[:2])
    mu = center(train[0])
    aux,key = stream_ids(contexts(work,"train"))
    require(key==proof["aux_sha256"],"auxiliary schedule changed")
    aux = aux.cuda()
    dev = (torch.from_numpy(valid[0]).cuda(),torch.from_numpy(contexts(work,"dev")).cuda())
    meta = dict(seed=SEED,aux_seed=AUX_SEED,steps=STEPS,archives=REPEATS,queries=BATCH,
                windows=SIZE,temp=TEMP,stream_sha256=signature,manifest=base["manifest"],
                aux_sha256=key,torch=torch.__version__,device=torch.cuda.get_device_name(),arms={})
    require(not (out/"training.json").exists(),"existing fits")
    for arm in TRAIN:
        meta["arms"][arm] = fit(arm,stream,aux,*vectors,mu,valid,groups,dev,
                                base["arms"]["C"]["initial"],out)
        save(out/"training.json",meta)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
