"""Task 00304. Distill a prediction-error choice into channel correlations."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cadence_tape
import cross_check
import cross_data
from folio_train import initial
from priming_audit import require
from shift_train import M
from stream_live import save
from suffix_model import WORLDS, costs, predict, visible
from world import make_config, make_world

SNAPSHOT = "f5d260fb88495e8e12d2ca3146814fb2f9b14beb11c2a6f19833742158e5adc8"
READINGS = (24,96,336)
METHODS = ("Lag","Static","Scrambled")


def motion():
    config = make_config(cadence_tape.environments()["discs"],auto_reset=True)
    env = make_world(1,config,seed=2)
    action = np.zeros((1,3))
    x = np.empty((112,24,64,64),np.uint8)
    for i in range(112*500):
        obs = env.observe() if not i else env.step(action)[0]
        if 200<=i%500<224:
            x[i//500,i%500-200] = obs["image"][0,...,0]
    return x


def calibration():
    rng = np.random.default_rng(304)
    boards = np.array([rng.permutation(16) for _ in range(224)],np.uint8)
    known = list(cross_check.C.grids())
    for w,indices in (("A",range(0,1920,2)),("A",range(1920,2400)),("D",range(672))):
        known.extend(cross_data.grid(w,i) for i in indices)
    identities = {cross_check.identity(b) for b in known}
    for board in boards:
        key = cross_check.identity(board)
        require(key not in identities,"Calibration orbit overlaps a prior board")
        identities.add(key)
    turns = (np.arange(112)[:,None,None]%7+np.arange(-23,1)[None,:,None])//7
    a = boards[np.arange(112)[:,None,None],(np.arange(16)-turns)%16]
    d = cross_data.substitute(boards[112:,None,:],turns)
    order = rng.permutation(336)
    x = np.concatenate((cross_data.render(a),cross_data.render(d),motion()))
    require(len({hashlib.sha256(h).digest() for h in x})==len(x),"Repeated calibration input")
    return x[order],order


def unit(x):
    norms = np.linalg.norm(x,axis=-1,keepdims=True)
    require(np.isfinite(norms).all() and (norms>0).all(),"Empty or invalid key")
    return x/norms


def correlate(x,y):
    n = len(x)
    a = x.reshape(n,-1,64)
    b = y.reshape(n,-1,64)
    return unit((a.swapaxes(1,2) @ b).reshape(n,-1))


def keys(z,rng):
    require(z.ndim==5 and z.shape[1:]==(6,64,4,4),"Expected six 4 by 4 visual clips")
    x = z.astype(np.float64).reshape(len(z),6,64,16).transpose(0,1,3,2)
    x -= x.mean((1,2),keepdims=True)
    ids = np.stack([rng.permutation(6) for _ in range(len(x))])
    scrambled = x[np.arange(len(x))[:,None],ids]
    return np.stack((correlate(x[:,:-1],x[:,1:]),correlate(x,x),
                     correlate(scrambled[:,:-1],scrambled[:,1:])))


def accumulate(vectors,teacher):
    sums = np.zeros((len(METHODS),3,4096),np.float64)
    reads = []
    for i,(v,j) in enumerate(zip(vectors.transpose(1,0,2),teacher,strict=True),1):
        sums[:,j] += v
        if i in READINGS:
            reads.append(sums.copy())
    return np.stack(reads)


def select(sums,vectors):
    norms = np.linalg.norm(sums,axis=-1)
    require(np.isfinite(norms).all() and (norms>0).any(-1).all(),"Invalid prototypes")
    scores = (sums @ vectors.swapaxes(-1,-2)[None])/np.where(norms>0,norms,1)[...,None]
    scores[norms==0] = -np.inf
    return scores.argmax(2).astype(np.uint8)


def chunks(x):
    for i in range(0,len(x),64):
        yield torch.from_numpy(x[i:i+64])


def teach(codec,net,weights,x):
    rows = []
    for batch in chunks(x):
        past = codec.codes(batch[:,:16])
        observed = codec.codes(batch[:,16:])
        losses = []
        for w in weights:
            M.bind(torch.from_numpy(w),net.parameters())
            y,p = predict(codec,net,past)
            losses.append(costs(y,p,observed,batch[:,16:]).numpy())
        rows.append(np.stack(losses,1))
    result = np.concatenate(rows)
    require(np.isfinite(result).all(),"Invalid observed errors")
    return result


@torch.inference_mode()
def run(out,vision,parent):
    torch.use_deterministic_algorithms(True)
    codec,net = initial(vision,"cpu")
    path = parent/"Three"/"816000.npz"
    require(hashlib.sha256(path.read_bytes()).hexdigest()==SNAPSHOT,"Wrong frozen predictors")
    with np.load(path) as f:
        weights = f["weights"]
    x,order = calibration()
    loss = teach(codec,net,weights,x)
    teacher = loss.sum(-1).argmin(-1).astype(np.uint8)
    rng = np.random.default_rng(305)

    def encode(history):
        return np.concatenate([keys(codec.codes(b).numpy(),rng) for b in chunks(history)],axis=1)

    sums = accumulate(encode(x),teacher)
    arrays = dict(order=order,loss=loss,teacher=teacher,sums=sums)
    print("Calibration",np.bincount(teacher,minlength=3),flush=True)
    used = {hashlib.sha256(h).digest() for h in x}
    for w in WORLDS:
        history = visible(w)
        require(all(hashlib.sha256(h).digest() not in used for h in history),"Repeated open case")
        arrays[w+"_route"] = select(sums,encode(history))
        print(w,"choices saved",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"keys.npz",arrays)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","vision","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
