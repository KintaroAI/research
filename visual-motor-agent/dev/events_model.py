"""Task 00301. Ask a fixed image predictor for one visible change at a time."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from alignment_run import stream_input
import cross_data as data
from folio_train import initial
from midpoint_model import WORLDS, cadence, draw, pages
from priming_audit import require
from priming_scores import _read
from shift_train import M, checkpoint
from stream_live import save
from suffix_model import DIGESTS, costs, image, predict, visible

NAMES = ("Hold","Events","OriginalChoice")


def display(images):
    require(images.ndim==4 and images.shape[1:]==(4,64,64),"Expected four successive images")
    return np.repeat(images,(6,7,7,4),axis=1)


def normalize(x):
    period,age = cadence(x)
    # Ages measured from the newest visible change. The first of the four
    # images may have appeared before our observation window began.
    n = len(x)
    last = 23-age.astype(int)
    starts = last[:,None]-period[:,None]*np.arange(2,-1,-1)
    idx = np.column_stack((starts[:,0]-1,starts))
    detected = period>0
    require((idx[detected]>=0).all(),"Missing observed image")
    observed = x[np.arange(n)[:,None],idx]
    result = x.copy()
    result[detected] = display(observed[detected])
    jumps = (age[:,None]+np.arange(1,9))//np.maximum(1,period[:,None])
    jumps[~detected] = 0
    require(jumps.max()<=2,"More than two changes requested")
    return result,observed,period,age,jumps


def compose(current,model,second,jumps,detected):
    """For irregular rows retain all eight original forecasts."""
    hold = np.where((jumps==0)[:,:,None,None],current[:,None],model[:,6:7])
    hold[~detected] = model[~detected]
    rollout = np.where((jumps==2)[:,:,None,None],second[:,None],hold)
    return np.stack((hold,rollout))


@torch.inference_mode()
def forecasts(codec,net,weights,x):
    z,observed,period,age,jumps = normalize(x)
    batch = torch.from_numpy(z)
    prefix = codec.codes(batch[:,:16])
    target = codec.codes(batch[:,16:])
    whole = codec.codes(batch)
    losses,outputs = [],[]
    for w in weights:
        M.bind(w,net.parameters())
        y,p = predict(codec,net,prefix)
        losses.append(costs(y,p,target,batch[:,16:]).numpy())
        first = image(predict(codec,net,whole)[1])
        second = first[:,6]
        if (jumps==2).any():
            # Only a rendered prediction is fed back. Keep the same predictor.
            imagined = np.concatenate((observed[:,1:],first[:,6:7]),axis=1)
            nxt = codec.codes(torch.from_numpy(display(imagined)))
            second = image(predict(codec,net,nxt)[1][:,6])
        outputs.append(compose(x[:,-1],first,second,jumps,period>0))
    return dict(period=period,age=age,loss=np.stack(losses,1)),np.stack(outputs,2)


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
            guesses.append(_read(y.reshape(-1,64,64)).reshape(2,len(x),2,8,16))
        if not stream and (i==0 or (not disc and i%128==0)):
            sample.append(y[:,0].copy())
        if i%1024==0:
            print(world,i+len(x),flush=True)
    arrays = {k:np.concatenate([r[k] for r in fields]) for k in fields[0]}
    require(np.isfinite(arrays["loss"]).all(),"Invalid observed errors")
    arrays["pixels"] = np.concatenate(frames,1)
    if sample:
        arrays["sample"] = np.stack(sample,1)
    if guesses:
        arrays["guesses"] = np.concatenate(guesses,1)
    out.mkdir(parents=True,exist_ok=True)
    save(out/(world+".npz"),arrays)
    print(world,"complete",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source","crossing"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--world",choices=WORLDS,required=True)
    run(**vars(p.parse_args()))
