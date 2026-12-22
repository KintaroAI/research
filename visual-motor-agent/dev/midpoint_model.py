"""Task 00299. Use one representative forecast per inferred stable interval."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from alignment_run import join, shift, stream_input
import cross_data as data
from folio_train import initial
from priming_audit import require
from priming_scores import _read
from shift_train import M, checkpoint
from stream_live import save
from suffix_model import DIGESTS, costs, image, predict, visible

NAMES = ("Raw","Alignment","Middle","Combined")
PERIODS = (5,7,9)
WORLDS = tuple(w+str(d) for d in PERIODS for w in ("A","D")) + ("Discs",) + tuple(f"Stream{j}" for j in range(4))


def pages(rule,period):
    require(rule in ("A","D") and period in PERIODS,"Unknown series")
    last = data.exam("A")["history"][0,:,-1]
    offset = (np.arange(period)[:,None]+np.arange(-23,9))//period
    if rule=="A":
        ids = last[:,(np.arange(16)-offset[:,:,None])%16].transpose(1,0,2,3)
    else:
        ids = data.substitute(last[None,:,None],offset[:,None,:,None])
    return ids[:,:,:24].copy(),ids[:,:,24:].copy()


def draw(crossing):
    with np.load(crossing/"rapid_short.npz") as f:
        actions = f["actual"][1]
        require(f["base"][1,0]==1 and actions.shape==(512,),"Expected D opening")
    current = data.exam("A")["history"][0,:4,-1]
    series = [data.substitute(current,t) for t in range(-4,1)]
    for action in actions:
        prior = series[-1]
        series.append(data.substitute(prior,1) if action else np.roll(prior,1,axis=1))
    return np.stack(series,1),actions


def cadence(x):
    require(x.ndim==4 and x.shape[1:]==(24,64,64) and x.dtype==np.uint8,"Invalid observed frames")
    changes = (x[:,1:]!=x[:,:-1]).any(axis=(2,3))
    period,age = np.zeros((2,len(x)),np.uint8)
    for j,change in enumerate(changes):
        ticks = np.flatnonzero(change)+1
        if len(ticks)>=3:
            a,b,c = ticks[-3:]
            if b-a==c-b and c-b>=4:
                period[j],age[j] = c-b,23-c
    return period,age


def times(period,age,copies):
    """One-based position in the model outputs. Zero means the last observed image."""
    d = period.astype(int)[:,None]
    a = age.astype(int)[:,None]
    step = np.arange(1,9)
    phase = (a+step)//np.maximum(1,d)
    center = phase*d+d//2-a-copies.astype(int)[:,None]
    return np.where(d==0,step,np.where(phase==0,0,center.clip(1,8)))


def read(x,y,indices):
    p = np.concatenate((x[:,-1:],y),1)
    return p[np.arange(len(y))[:,None],indices]


@torch.inference_mode()
def forecasts(codec,net,weights,x):
    raw = torch.from_numpy(x)
    prefix = codec.codes(raw[:,:16])
    target = codec.codes(raw[:,16:])
    period,age = cadence(x)
    copies = np.where(period>0,np.maximum(0,3-age.astype(int)),0).astype(np.uint8)
    unshifted = codec.codes(raw)
    shifted = codec.codes(torch.from_numpy(shift(x,copies))) if copies.any() else unshifted
    direct = times(period,age,np.zeros_like(copies))
    aligned = times(period,age,copies)
    losses,outputs = [],[]
    for w in weights:
        M.bind(w,net.parameters())
        y,p = predict(codec,net,prefix)
        losses.append(costs(y,p,target,raw[:,16:]).numpy())
        original = image(predict(codec,net,unshifted)[1])
        padded = image(predict(codec,net,shifted)[1]) if copies.any() else original
        outputs.append(np.stack((original,join(x,padded,copies),read(x,original,direct),read(x,padded,aligned))))
    return dict(period=period,age=age,copies=copies,loss=np.stack(losses,1)),np.stack(outputs,2)


def run(out,vision,source,crossing,world):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    root = source/"Reduced"
    weights = []
    for t,digest in DIGESTS.items():
        require(hashlib.sha256((root/f"{t}.pt").read_bytes()).hexdigest()==digest,"Wrong predictor")
        weights.append(checkpoint(root,t,"Pixels")["weights"])
    stream,disc = world.startswith("Stream"),world=="Discs"
    if stream:
        inputs = stream_input(draw(crossing)[0]).reshape(7,4,512,24,16)[:,int(world[-1])].reshape(-1,24,16)
    elif disc:
        inputs = visible(world)
    else:
        inputs = pages(world[0],int(world[1]))[0].reshape(-1,24,16)
    fields,frames,guesses,sample = [],[],[],[]
    for i in range(0,len(inputs),64):
        chunk = inputs[i:i+64]
        x = chunk if disc else data.render(chunk)
        row,y = forecasts(codec,net,weights,x)
        fields.append(row)
        frames.append(y[:,:,:,7 if disc else 6].copy())
        if not (disc or stream):
            guesses.append(_read(y.reshape(-1,64,64)).reshape(4,len(x),2,8,16))
        if not stream and (i==0 or (not disc and i%128==0)):
            sample.append(y[:,0].copy())
        if i%512==0:
            print(world,i+len(x),flush=True)
    arrays = {k:np.concatenate([r[k] for r in fields]) for k in fields[0]}
    require(np.isfinite(arrays["loss"]).all(),"Invalid evidence")
    arrays["pixels"] = np.concatenate(frames,1)
    if sample:
        arrays["sample"] = np.stack(sample,1)
    if guesses:
        arrays["guesses"] = np.concatenate(guesses,1)
    out.mkdir(parents=True,exist_ok=True)
    save(out/(world+".npz"),arrays)
    print(world,"period detected in",int((arrays["period"]>0).sum()),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source","crossing"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--world",choices=WORLDS,required=True)
    run(**vars(p.parse_args()))
