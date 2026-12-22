"""Task 00298. Align a partly observed display to the last four-frame input clip."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data as data
from folio_train import initial
from priming_audit import require
from priming_scores import _read
from shift_train import M, checkpoint
from stream_live import save
from suffix_model import DIGESTS, costs, image, predict, visible

NAMES = ("Raw","Alignment","Fixed")
WORLDS = ("A","D","Discs","Stream")


def trajectory(crossing):
    """Repeat the fixed continuous stream. Include an earlier board for ages 0 and 1."""
    with np.load(crossing/"rapid_short.npz") as f:
        actions = f["actual"][0]
        require(f["base"][0,0]==0 and actions.shape==(512,),"Wrong opening")
    start = data.exam("A")["history"][0,:4,-1]
    pages = [np.roll(start,i,axis=1) for i in range(-4,1)]
    for a in actions:
        old = pages[-1]
        pages.append(data.substitute(old,1) if a else np.roll(old,1,axis=1))
    return np.stack(pages,1),actions


def stream_input(pages):
    age = np.arange(7)[:,None,None,None]
    boards = np.arange(4)[None,:,None,None]
    step = 4+np.arange(512)[None,None,:,None]
    index = step+(age+np.arange(-23,1))//7
    return pages[boards,index].reshape(-1,24,16)


def extension(history):
    """Only call on observed images. The interval has to be seen twice in full."""
    require(history.ndim==4 and history.shape[1:]==(24,64,64) and history.dtype==np.uint8,
            "Expected a 24-frame history")
    changed = (history[:,1:]!=history[:,:-1]).any(axis=(2,3))
    result = np.zeros(len(history),np.uint8)
    for i,flags in enumerate(changed):
        starts = np.flatnonzero(flags)+1
        if len(starts)<3:
            continue
        a,b,c = starts[-3:]
        if b-a==c-b and c-b>=4:
            result[i] = max(0,4-(24-c))
    return result


def shift(x,k):
    # Clip at the last OBSERVATION. No index refers to a future frame.
    idx = np.minimum(np.arange(24)+k[:,None],23)
    return x[np.arange(len(x))[:,None],idx]


def join(x,y,k):
    # The first k predictions assume a static image. Relative step k+1 reads
    # the predictor's first forecast for the shifted window.
    steps = np.arange(8)-k[:,None]
    src = y[np.arange(len(y))[:,None],steps.clip(min=0)]
    return np.where(steps[:,:,None,None]<0,x[:,-1:],src)


def ask(codec,net,w,z):
    M.bind(w,net.parameters())
    return image(predict(codec,net,z)[1])


@torch.inference_mode()
def forecasts(codec,net,weights,x):
    inputs = torch.from_numpy(x)
    prefix,target = codec.codes(inputs[:,:16]),codec.codes(inputs[:,16:])
    loss = []
    for w in weights:
        M.bind(w,net.parameters())
        y,p = predict(codec,net,prefix)
        loss.append(costs(y,p,target,inputs[:,16:]).numpy())
    advance = extension(x)
    def propose(k):
        z = codec.codes(torch.from_numpy(shift(x,k)))
        return np.stack([join(x,ask(codec,net,w,z),k) for w in weights],1)
    raw = propose(np.zeros_like(advance))
    fixed = propose(np.full_like(advance,3))
    if (advance==0).all():
        aligned = raw
    elif (advance==3).all():
        aligned = fixed
    else:
        aligned = propose(advance)
    return np.stack(loss,1),advance,np.stack((raw,aligned,fixed))


def run(out,vision,source,crossing,world):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    root = source/"Reduced"
    weights = []
    for t,digest in DIGESTS.items():
        require(hashlib.sha256((root/f"{t}.pt").read_bytes()).hexdigest()==digest,"Wrong predictor")
        weights.append(checkpoint(root,t,"Pixels")["weights"])
    stream = world=="Stream"
    disc = world=="Discs"
    inputs = stream_input(trajectory(crossing)[0]) if stream else visible(world)
    sample = [] if stream else ([0] if disc else list(range(0,len(inputs),128)))
    losses,copies,frames,guesses,examples = [],[],[],[],[]
    for i in range(0,len(inputs),64):
        x = inputs[i:i+64]
        if stream:
            x = data.render(x)
        loss,advance,y = forecasts(codec,net,weights,x)
        losses.append(loss)
        copies.append(advance)
        frames.append(y[:,:,:,7 if disc else 6].copy())
        if not (disc or stream):
            guesses.append(_read(y.reshape(-1,64,64)).reshape(3,len(x),2,8,16))
        if i in sample:
            examples.append(y[:,0].copy())
        if i%1024==0:
            print(world,i+len(x),flush=True)
    arrays = dict(loss=np.concatenate(losses),copies=np.concatenate(copies),pixels=np.concatenate(frames,1))
    require(np.isfinite(arrays["loss"]).all(),"Invalid observed costs")
    if guesses:
        arrays["guesses"] = np.concatenate(guesses,1)
    if sample:
        arrays["sample"] = np.stack(examples,1)
    out.mkdir(parents=True,exist_ok=True)
    save(out/(world+".npz"),arrays)
    print(world,"extensions",np.bincount(arrays["copies"],minlength=4))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source","crossing"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--world",choices=WORLDS,required=True)
    run(**vars(p.parse_args()))
