"""Fit one shared parent on TinyStories and select checkpoints only on held-out stories."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .audit import load, save, require
from .model import REV, digest
from .parents import Parent

SEED = 617
BATCH = 256


@torch.inference_mode()
def score(model,data):
    model.eval()
    pred = torch.cat([model(z[:,:2]) for z in data.split(BATCH)])
    targets = data[:,2]
    require(torch.isfinite(pred).all() and torch.allclose(pred.norm(dim=1),
            torch.ones_like(pred[:,0]),atol=1e-5), "broken prediction")
    cos = (pred*targets).sum(1).view(-1,2,BATCH)
    # Rotate entire archives. Preserve ordering type and offset.
    damaged = (pred*targets.roll(512,0)).sum(1).mean()
    return dict(valid=cos.mean().item(),time=cos[:,0].mean().item(),
                group=cos[:,1].mean().item(),rotated=damaged.item(),
                dispersion=(pred-pred.mean(0)).norm(dim=1).mean().item())


def run(work,out):
    out.mkdir(exist_ok=True,parents=True)
    checkpoint = out/"parent.pt"
    require(not checkpoint.exists() and not (out/"training.json").exists(),"fresh output needed")
    src = load(work/"manifest.json")
    require(src["revision"] == REV, "encoder revision")
    for name, expected in src["files"].items():
        require(digest(work/name)==expected, name)
    train, valid = [torch.from_numpy(np.load(work/f"{part}.npy")).cuda()
                    for part in ("train","valid")]
    for rows, n in ((train,32768),(valid,4096)):
        require(rows.shape==(n,3,768) and torch.allclose(rows.norm(dim=2),
                torch.ones_like(rows[:,:,0]),atol=1e-5), "input")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = Parent().cuda()
    init = {k:t.detach().clone() for k,t in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.0005,weight_decay=.01)
    with torch.inference_mode():
        pred = model(valid[:256,:2])
        require(torch.allclose(pred,F.normalize(valid[:256,:2].sum(1),dim=1),atol=1e-6),
                "zero-start residual")
        zero = (F.normalize(train[:,:2].sum(1),dim=1)*train[:,2]).sum(1).mean().item()
    rows = [dict(epoch=0,train=zero,**score(model,valid))]
    require(rows[0]["valid"] > rows[0]["rotated"], "damaged teacher alignment")
    print(rows[-1], flush=True)
    best, epoch_best, state = -float("inf"), 0, None
    start = perf_counter()
    for epoch in range(1,21):
        model.train()
        seen = 0
        total = torch.zeros((),device="cuda")
        for ids in torch.randperm(len(train), device="cuda").split(BATCH):
            batch = train[ids]
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch[:,:2])
            cosine = (pred*batch[:,2]).sum(1)
            (1-cosine.mean()).backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.,error_if_nonfinite=True)
            if epoch==1 and seen==0:
                require(norm.item()>0, "missing gradient")
            optimizer.step()
            total += cosine.detach().sum()
            seen += len(ids)
        cur = score(model,valid)
        require(seen == len(train), "incomplete epoch")
        rows.append(dict(epoch=epoch,train=total.item()/seen,**cur))
        print(rows[-1],flush=True)
        if cur["valid"] > best:
            best, epoch_best = cur["valid"], epoch
            state = {k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
        if epoch-epoch_best >= 3:
            break
    elapsed = perf_counter()-start
    for part in ("project.", "block.self_attn.", "block.linear1.", "out."):
        require(any(not torch.equal(init[k].cpu(),v) for k,v in state.items() if k.startswith(part)),
                ("no change in",part))
    model.load_state_dict(state)
    confirm = score(model,valid)
    require(abs(confirm["valid"]-best)<1e-6 and best > confirm["rotated"], "bad checkpoint")
    torch.save(state,checkpoint)
    info = dict(seed=SEED,device=torch.cuda.get_device_name(),torch=torch.__version__,
                count=sum(t.numel() for t in model.parameters()),batch=BATCH,lr=.0005,
                seconds=elapsed,epochs=rows,best_epoch=epoch_best,sha256=digest(checkpoint),
                data=src)
    save(out/"training.json",info)
    print("Selected",epoch_best,best,info["count"],elapsed,info["sha256"],flush=True)


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
