"""Task 00303. Predict eight future images using one or two observed intervals."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_check
import cross_data as data
from events_model import compose, display
from folio_train import initial
from priming_audit import require
from priming_scores import _read
from shift_train import M, checkpoint
from stream_live import save
from suffix_model import DIGESTS, costs, image, predict

FIXED = dict(Four=4,Six=6,Eight=8,Ten=10)
WORLDS = (*FIXED,"Alternating","Jitter")
NAMES = ("Raw","Two","One")


def draws(world):
    require(world in WORLDS,"Invalid display schedule")
    rng = np.random.default_rng(303)
    starts = np.array([rng.permutation(16) for _ in range(64)],np.uint8)
    known = list(cross_check.C.grids())
    known.extend(data.grid("A",i) for i in range(0,1920,2))
    known.extend(data.grid("D",i) for i in range(192))
    ids = {cross_check.identity(x) for x in known}
    for board in starts:
        key = cross_check.identity(board)
        require(key not in ids,"Repeated board orbit")
        ids.add(key)
    jitter = np.random.default_rng([303,1])
    rows = []
    for i in range(len(starts)):
        for b in range(1 if world in FIXED else 8):
            if world in FIXED:
                widths = np.full(9,FIXED[world])
            elif world=="Alternating":
                widths = np.where((np.arange(9)+b)%2==0,6,10)
            else:
                widths = jitter.choice([5,7,9],9)
            rows.extend((i,widths,t) for t in range(widths[6]))
    board,intervals,age = zip(*rows)
    return dict(starts=starts,board=np.asarray(board),intervals=np.array(intervals,np.uint8),
                age=np.array(age,np.uint8))


def positions(intervals,age):
    edges = intervals.astype(np.int64).cumsum(-1)
    now = edges[:,5:6]+age[:,None]
    times = now+np.arange(-23,9)
    require((times[:,0]>=0).all() and (times[:,-1]<edges[:,-1]).all(),"Incomplete schedule")
    return (times[:,:,None]>=edges[:,None,:]).sum(-1)-6


def pages(rule,boards,offsets):
    if rule=="A":
        return boards[np.arange(len(boards))[:,None,None],(np.arange(16)-offsets[:,:,None])%16]
    if rule=="D":
        return data.substitute(boards[:,None,:],offsets[:,:,None])
    raise ValueError("Invalid rule")


def observe(x):
    """Read the clock from the observed frames. No rule, phase or duration label."""
    require(x.shape[1:]==(24,64,64) and x.dtype==np.uint8,"Need 24 visible frames")
    change = (x[:,1:]!=x[:,:-1]).any(axis=(2,3))
    period = np.zeros((3,len(x)),np.uint8)
    missing = np.zeros_like(period,bool)
    jumps = np.full((3,len(x),8),-1,np.int8)
    indices = np.zeros((len(x),4),int)
    for i,mask in enumerate(change):
        ticks = np.flatnonzero(mask)+1
        if len(ticks)<2:
            continue
        a,b = ticks[-2:]
        d = b-a
        if d<4:
            continue
        if len(ticks)==2:
            missing[2,i] = True
            indices[i] = 0,0,a,b
        else:
            prev = ticks[-3]
            indices[i] = prev-1,prev,a,b
        first = 1 if len(ticks)>2 and a-ticks[-3]==d else 2
        period[first:,i] = d
        phase = min(d-1,23-b)
        jumps[first:,i] = (phase+np.arange(1,9))//d
    seen = x[np.arange(len(x))[:,None],indices]
    return seen,dict(period=period,missing=missing,jumps=jumps)


@torch.inference_mode()
def predict_batch(codec,net,weights,x,seen,jumps,detected):
    batch = torch.from_numpy(x)
    prefix = codec.codes(batch[:,:16])
    last = codec.codes(batch[:,16:])
    full = codec.codes(batch)
    losses,movies = [],[]
    for w in weights:
        M.bind(w,net.parameters())
        y,p = predict(codec,net,prefix)
        losses.append(costs(y,p,last,batch[:,16:]).numpy())
        first = image(predict(codec,net,full)[1])
        second = first[:,6]
        if (jumps==2).any():
            continued = np.concatenate((seen[:,1:],first[:,6:7]),axis=1)
            again = codec.codes(torch.from_numpy(display(continued)))
            second = image(predict(codec,net,again)[1][:,6])
        movies.append(compose(x[:,-1],first,second,jumps,detected)[1])
    loss = np.stack(losses,1)
    require(np.isfinite(loss).all(),"Invalid evidence")
    route = loss.sum(-1).argmin(-1).astype(np.uint8)
    return loss,route,np.stack(movies,1)[np.arange(len(x)),route]


def forecast(codec,net,weights,x):
    seen,fields = observe(x)
    # All Two detections are One detections with the same translated image history.
    # Keep both batches at the same size. Reuse raw forecasts when the clock is unknown.
    raw = predict_batch(codec,net,weights,x,seen,fields["jumps"][0],fields["period"][0]>0)
    active = fields["period"][2]>0
    if active.any():
        translated = x.copy()
        translated[active] = display(seen[active])
        alt = predict_batch(codec,net,weights,translated,seen,fields["jumps"][2],active)
    else:
        alt = raw
    for k,r,a in zip(("loss","route","images"),raw,alt,strict=True):
        result = np.stack([r]*3)
        for j in (1,2):
            use = fields["period"][j]>0
            result[j,use] = a[use]
        fields[k] = result
    pixels = fields.pop("images")
    fields["guesses"] = _read(pixels.reshape(-1,64,64)).reshape(3,len(x),8,16)
    return fields,pixels


def run(out,vision,source,world):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    weights = []
    for t,digest in DIGESTS.items():
        root = source/"Reduced"
        require(hashlib.sha256((root/f"{t}.pt").read_bytes()).hexdigest()==digest,"Wrong predictor")
        weights.append(checkpoint(root,t,"Pixels")["weights"])
    arrays = draws(world)
    inputs = positions(arrays["intervals"],arrays["age"])[:,:24]
    for rule in ("A","D"):
        boards = pages(rule,arrays["starts"][arrays["board"]],inputs)
        rows = []
        for i in range(0,len(boards),64):
            fields,pixels = forecast(codec,net,weights,data.render(boards[i:i+64]))
            if not i:
                arrays[rule+"_sample"] = pixels[:,:10].copy()
            rows.append(fields)
            if i%512==0:
                print(world,rule,i+len(pixels[0]),flush=True)
        for k in rows[0]:
            arrays[rule+"_"+k] = np.concatenate([row[k] for row in rows],axis=1)
    out.mkdir(parents=True,exist_ok=True)
    save(out/(world+".npz"),arrays)
    print(world,"complete",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--world",choices=WORLDS,required=True)
    run(**vars(p.parse_args()))
