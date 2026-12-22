"""Tasks 00295–296, 00300. Read open histories with each copy, then score fixed or routed forecasts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

from assignment_train import ARMS, CAPACITY, MARGINS, PRIOR, SAVES, copies
import cross_discs
import cross_scores
from folio_eval import archive
from folio_train import initial
import joint_scores
from priming_audit import require
from shift_train import M
from stream_live import save
from suffix_model import WORLDS, costs, image, predict, visible


SAMPLES = {"A":(0,384), "D":(0,384), "Discs":(0,)}
ROWS = {"A":896, "D":896, "Discs":1024}
HORIZON = {"A":7, "D":7, "Discs":8}
FORCED = ("First","Second","Third")


def choose(loss):
    """One decision per history from its two observed mean squared errors."""
    require(loss.ndim==3 and 1<=loss.shape[0]<=len(FORCED) and loss.shape[2]==2
            and loss.dtype==np.float32 and np.isfinite(loss).all() and (loss>=0).all(),
            "Invalid evidence")
    total = loss.sum(-1)
    require(np.isfinite(total).all(),"Invalid combined cost")
    return total.argmin(0).astype(np.uint8)


def inputs(codec,world):
    history = visible(world)
    require(history.shape==(ROWS[world],24,64,64),"Unexpected open histories")
    chunks = []
    for i in range(0,len(history),64):
        x = torch.from_numpy(history[i:i+64]).cuda()
        # Match the batch shape used to obtain vm-00279 evidence. Check once
        # that the fixed encoder mixes no information across the split.
        masked = x.clone()
        masked[:,16:] = 0
        prefix = codec.codes(masked)[:,:4].contiguous()
        masked[:,:16] = 0
        masked[:,16:] = x[:,16:]
        target = codec.codes(masked)[:,4:]
        whole = codec.codes(x)
        require(torch.equal(torch.cat((prefix,target),1),whole),"Evidence depends on hidden pixels")
        chunks.append((prefix,target,x[:,16:],whole))
    return chunks


def candidate(codec,net,weights,cases):
    M.bind(torch.from_numpy(weights).cuda(),net.parameters())
    arrays = {}
    for w,chunks in cases.items():
        losses,forecasts = [],[]
        for prefix,target,observed,whole in chunks:
            y,pixels = predict(codec,net,prefix)
            losses.append(costs(y,pixels,target,observed))
            forecasts.append(predict(codec,net,whole)[1])
        full = torch.cat(forecasts)
        require(torch.isfinite(full).all().item(),"Invalid forecast")
        arrays[w+"_loss"] = torch.cat(losses).cpu().numpy()
        arrays[w+"_pixels"] = image(full[:,HORIZON[w]-1])
        arrays[w+"_sample"] = image(full[list(SAMPLES[w])])
    return arrays


def snapshot(folder,tick,n,width):
    with np.load(folder/f"{tick}.npz",allow_pickle=False) as f:
        weights,steps = f["weights"],f["steps"]
    require(weights.shape==(n,width) and weights.dtype==np.float32
            and np.isfinite(weights).all(),"Invalid model")
    require(steps.shape==(n,) and steps.dtype==np.int64 and (steps>=PRIOR).all()
            and ((steps-PRIOR)%469==0).all() and (steps-PRIOR).sum()==469*(tick//500),
            "Invalid update clocks")
    return weights


@torch.inference_mode()
def evaluate(folder,vision,ticks,n,restore=snapshot):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cuda")
    width = sum(p.numel() for p in net.parameters())
    cases = {w:inputs(codec,w) for w in WORLDS}
    cache = {}
    for tick in ticks:
        weights = restore(folder,tick,n,width)
        # The copies start identical and often only one changes. Keep one
        # checkpoint of results, keyed by the exact predictor bytes.
        keys = [hashlib.sha256(w).digest() for w in weights]
        for key,w in zip(keys,weights):
            if key not in cache:
                cache[key] = candidate(codec,net,w,cases)
        cache = {k:cache[k] for k in keys}
        arrays = {name:np.stack([cache[k][name] for k in keys]) for name in cache[keys[0]]}
        for world in WORLDS:
            arrays[world+"_choice"] = choose(arrays[world+"_loss"])
        save(folder/f"test_{tick}.npz",arrays)
        print(folder.name,tick,"forecasts saved",flush=True)


def read(path,n):
    """Verify the saved decisions and alignment of full and scored frames."""
    choices,pixels = {},{}
    with np.load(path,allow_pickle=False) as f:
        for w,size in ROWS.items():
            loss = f[w+"_loss"]
            require(loss.shape==(n,size,2),"Wrong observation count")
            choices[w] = choose(loss)
            np.testing.assert_array_equal(f[w+"_choice"],choices[w],strict=True)
            pixels[w] = f[w+"_pixels"]
            sample = f[w+"_sample"]
            require(pixels[w].shape==(n,size,64,64) and pixels[w].dtype==np.uint8
                    and sample.shape==(n,len(SAMPLES[w]),8,64,64),"Invalid candidate images")
            np.testing.assert_array_equal(sample[:,:,HORIZON[w]-1],pixels[w][:,SAMPLES[w]],strict=True)
    return choices,pixels


def scores(choices,pixels,targets,keys=None):
    """Auto sees only observation errors. Informed uses forced test scores per world."""
    n = len(pixels["A"])
    cache = {}

    def measure(indices):
        key = tuple(indices[w].tobytes() for w in WORLDS)
        if key not in cache:
            selected = {w:pixels[w][a,np.arange(len(a))] for w,a in indices.items()}
            for w in ("A","D"):
                selected[w] = selected[w].reshape(7,128,64,64)
            # Feed the established scorer without saving four redundant archives.
            with BytesIO() as f:
                np.savez(f,**selected)
                f.seek(0)
                row = joint_scores.score(f,targets)
            poison = row["Discs"]["poison"]
            require(poison["n"]==2048,"Wrong poison denominator")
            row["pct"]["poison"] = 100*poison["hits"]/poison["n"]
            row["choice"] = {w:np.bincount(a,minlength=n).tolist() for w,a in indices.items()}
            cache[key] = row
        return cache[key]

    rows = {"Auto":measure(choices)}
    if keys is not None:
        rows["Key"] = measure(keys)
    forced = FORCED[:n]
    for i,name in enumerate(forced):
        rows[name] = measure({w:np.full_like(a,i) for w,a in choices.items()})
    best = {w:np.argmax([rows[name]["pct"][w] for name in forced]) for w in WORLDS}
    rows["Informed"] = measure({w:np.full_like(a,best[w]) for w,a in choices.items()})
    return rows


def score(folder,ticks,n,workers,selection=None):
    targets = cross_scores.targets()
    cross_discs.cases()  # Warm the common read-only recording cache before creating threads.

    def one(tick):
        path = folder/f"test_{tick}.npz"
        keys = None if selection is None else selection[tick]
        rows = scores(*read(path,n),targets,keys)
        archive(path.with_suffix(".json"),rows,False)
        return tick,rows["Auto"]["pct"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tick,pct in pool.map(one,ticks):
            print(folder.name,tick,pct,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=tuple(dict.fromkeys((*ARMS,*CAPACITY,*MARGINS))),required=True)
    p.add_argument("--vision",type=Path)
    p.add_argument("--ticks",type=int,choices=SAVES,nargs="+",default=SAVES)
    p.add_argument("--only",choices=("eval","score"))
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    if len(set(args.ticks))!=len(args.ticks) or args.workers<1:
        p.error("Require unique ticks and a positive worker count")
    folder = args.out/args.arm
    n = copies(args.arm)
    if args.only!="score":
        if args.vision is None:
            p.error("Evaluation requires --vision")
        evaluate(folder,args.vision,args.ticks,n)
    if args.only!="eval":
        score(folder,args.ticks,n,args.workers)
