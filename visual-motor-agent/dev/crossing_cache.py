"""Task 00297. All visible 24-frame histories of four cyclic boards at age three."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data as data
from folio_train import initial
from priming_audit import require
from priming_scores import _read
from shift_check import IDS
from shift_train import M, checkpoint
from stream_live import save
from suffix_model import DIGESTS, costs, image, predict

COUNT = 4
SIZE = 16*16*8


def catalogue():
    """Index by initial board, A phase, D phase and last three actions in time order."""
    seeds = data.exam("A")["history"][3,:COUNT,-1]
    i,a,d,h = np.unravel_index(np.arange(COUNT*SIZE),(COUNT,16,16,8))
    past = ((h[:,None] >> np.arange(2,-1,-1)) & 1).astype(np.uint8)
    boards = data.substitute(seeds[i[:,None],(np.arange(16)-a[:,None])%16],d[:,None])
    require(len(np.unique(boards,axis=0))==COUNT*256,"Board orbits overlap")
    return boards,past


def history(board,past):
    """Undo the three *observed* actions. The newest board has appeared four times."""
    pages = [board]
    for action in past.T[::-1]:
        x = pages[-1]
        pages.append(np.where(action[:,None],data.substitute(x,-1),np.roll(x,-1,axis=1)))
    return np.repeat(np.stack(pages[::-1],axis=1),[6,7,7,4],axis=1)


@torch.inference_mode()
def evaluate(codec,net,weights,observed):
    x = torch.from_numpy(data.render(observed))
    prefix,target = codec.codes(x[:,:16]),codec.codes(x[:,16:])
    whole = codec.codes(x)
    np.testing.assert_allclose(torch.cat((prefix,target),1).numpy(),whole.numpy(),rtol=1.e-4,atol=1.e-4)
    losses,pixels = [],[]
    for w in weights:
        M.bind(w,net.parameters())
        y,p = predict(codec,net,prefix)
        losses.append(costs(y,p,target,x[:,16:]).numpy())
        pixels.append(image(predict(codec,net,whole)[1][:,6]))
    return np.stack(losses,1),np.stack(pixels,1)


def outcomes(board,pixels):
    """Score both possible next observations only after both forecasts are fixed."""
    correct = np.stack((np.roll(board,1,axis=1),data.substitute(board,1)),axis=1)
    glyphs = _read(pixels.reshape(-1,64,64)).reshape(len(pixels),2,16)
    miss = (glyphs[:,None]!=IDS[correct][:,:,None]).sum(-1).astype(np.uint8)
    mse = np.empty((len(pixels),2,2),np.float64)
    for i in range(0,len(pixels),64):
        s = slice(i,i+64)
        delta = data.render(correct[s])[:,:,None].astype(float)-pixels[s,None]
        mse[s] = (delta**2).mean((-1,-2))/(255**2)
    return mse,miss


def run(out,vision,source):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    weights = []
    for t,digest in DIGESTS.items():
        root = source/"Reduced"
        require(hashlib.sha256((root/f"{t}.pt").read_bytes()).hexdigest()==digest,"Wrong model")
        weights.append(checkpoint(root,t,"Pixels")["weights"])
    boards,past = catalogue()
    samples = history(boards,past)
    losses,pixels = [],[]
    for i in range(0,len(boards),64):
        loss,frames = evaluate(codec,net,weights,samples[i:i+64])
        losses.append(loss)
        pixels.append(frames)
        if not i%512:
            print("Scored",i+len(loss),flush=True)
    loss,pixels = map(np.concatenate,(losses,pixels))
    require(np.isfinite(loss).all(),"Invalid suffix evidence")
    cue = loss.sum(-1).argmin(1).astype(np.uint8)
    mse,miss = outcomes(boards,pixels)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"cache.npz",dict(boards=boards,past=past,loss=loss,cue=cue,pixels=pixels,costs=mse,miss=miss))
    print("Complete",len(boards))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","source"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
