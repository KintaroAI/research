"""Task 00297. Replay continuous boards and recount the routes without either gate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_data
from priming_audit import read, require
import shift_train
from suffix_model import DIGESTS
from world.printed_world import ALPHABET


NAMES = ("Suffix","One","Two","Four","Supported","Provisional","Delayed","Informed")
GLYPHS = np.array([ALPHABET.index(x) for x in "abcdefghijklmnop"])
CYCLE = np.random.default_rng(255).permutation(16).astype(np.uint8)
SUB = np.roll(CYCLE,-1)[np.argsort(CYCLE)]
AGE = 3
PAGE = 3+(AGE+np.arange(-23,1))//7


def opening():
    return cross_data.exam("A")["history"][AGE,:4,-1]


def actions(x):
    return np.stack((np.roll(x,1,axis=-1),SUB[x]),axis=-2)


def histories(boards,past):
    """Rebuild four distinct time positions of each 24-frame observation window."""
    frames = np.empty((len(boards),4,16),np.uint8)
    frames[:,-1] = boards
    undo = np.argsort(SUB)
    for i in (2,1,0):
        page = frames[:,i+1]
        frames[:,i] = np.where(past[:,i,None],undo[page],np.roll(page,-1,axis=1))
    return frames


def catalogue(cache,parent):
    boards,past = cache["boards"],cache["past"]
    require(boards.shape==(8192,16) and boards.dtype==np.uint8
            and past.shape==(8192,3) and past.dtype==np.uint8 and past.max()==1,
            "Unexpected board catalogue")
    unique = np.unique(np.column_stack((boards,past)),axis=0)
    require(len(unique)==8192,"Repeated history")
    seeds = opening()
    expected = []
    for _ in range(16):
        expected.extend(np.roll(seeds,i,axis=1) for i in range(16))
        seeds = SUB[seeds]
    np.testing.assert_array_equal(np.unique(boards,axis=0),np.unique(np.concatenate(expected),axis=0))
    windows = histories(boards,past)
    loss = cache["loss"]
    require(loss.shape==(8192,2,2) and np.isfinite(loss).all() and (loss>=0).all(),
            "Invalid suffix evidence")
    cue = (loss[:,1].sum(1)<loss[:,0].sum(1)).astype(np.uint8)
    np.testing.assert_array_equal(cue,cache["cue"],strict=True)
    with np.load(parent/"choices.npz",allow_pickle=False) as prior:
        for j,world in enumerate(("A","D")):
            original = cross_data.exam(world)["history"][AGE,:4]
            for k,row in enumerate(original):
                match = (boards==row[-1]).all(1)&(past==j).all(1)
                require(match.sum()==1,"Missing stable history")
                np.testing.assert_array_equal(windows[match][0,PAGE],row)
                require(cue[match].item()==prior["Suffix_"+world][AGE*128+k],"Parent cue mismatch")
    return windows


@torch.inference_mode()
def predict(cache,windows,vision,source):
    """Run a fresh batch with all eight histories for each of eight distinct boards."""
    torch.use_deterministic_algorithms(True)
    codec,net = shift_train.initial(vision,"cpu")
    selected = np.concatenate((opening(),SUB[np.roll(opening(),3,axis=1)]))
    which = np.flatnonzero((cache["boards"][:,None]==selected).all(-1).any(1))
    require(len(which)==64,"Missing direct check histories")
    x = torch.from_numpy(cross_data.render(windows[which][:,PAGE]))
    z = codec.codes(x)
    root = source/"Reduced"
    for model,(tick,digest) in enumerate(DIGESTS.items()):
        require(hashlib.sha256((root/f"{tick}.pt").read_bytes()).hexdigest()==digest,"Wrong snapshot")
        w = shift_train.checkpoint(root,tick,"Pixels")["weights"]
        shift_train.M.bind(w,net.parameters())
        future = codec.paint(z[:,5:] + net.ahead_block(z))
        pixels = (future[:,6]*255).round().clamp(0,255).byte().numpy()
        np.testing.assert_array_equal(pixels,cache["pixels"][which,model],strict=True)
        # Split one encoding of the full window, independently of the two encoder calls.
        latent = z[:,3:4] + net.ahead_block(z[:,:4].contiguous())
        a = (latent-z[:,4:]).double().square().flatten(1).mean(1)
        b = (codec.paint(latent).double()-x[:,16:].double()/255).square().flatten(1).mean(1)
        np.testing.assert_allclose(np.column_stack((a,b)),cache["loss"][which,model],
                                   rtol=1.e-5,atol=1.e-8)


def outcomes(cache):
    """Re-read every cell with the standard reader. Compare integer pixel distances."""
    targets = actions(cache["boards"])
    images = cache["pixels"]
    require(images.shape==(len(targets),2,64,64) and images.dtype==np.uint8,"Invalid pixels")
    guessed = read(images.reshape(-1,64,64)).reshape(len(images),2,16)
    miss = (GLYPHS[targets][:,:,None]!=guessed[:,None]).sum(-1)
    np.testing.assert_array_equal(miss,cache["miss"])
    sums = np.empty(miss.shape,np.int64)
    for i in range(0,len(images),128):
        rows = slice(i,i+128)
        raw = cross_data.render(targets[rows]).astype(np.int32)
        sums[rows] = ((images[rows,None]-raw[:,:,None])**2).sum((-1,-2))
    np.testing.assert_array_equal(sums/(4096*255**2),cache["costs"])
    return targets,sums,miss


def runs(x):
    edges = np.flatnonzero(np.diff(np.r_[0,x,0]))
    return edges[::2],edges[1::2]-edges[::2]


def schedule(data,pace,noise):
    base,actual,burst = (data[k] for k in ("base","actual","burst"))
    require(all(x.shape==(128,512) and x.dtype==np.uint8 and x.max()<=1
                for x in (base,actual,burst)) and base[:,0].sum()==64,"Invalid schedule")
    np.testing.assert_array_equal(base^burst,actual)
    lo,hi = (48,80) if pace=="stable" else (8,16)
    for row in base:
        lengths = np.diff(np.r_[0,np.flatnonzero(np.diff(row))+1,len(row)])
        require((lengths[:-1]>=lo).all() and (lengths<=hi).all(),"Invalid dwell times")
    if noise=="clean":
        require(not burst.any(),"Bursts in clean stream")
        return None
    starts = []
    small = 2 if noise=="short" else 4
    for row in burst:
        first,lengths = runs(row)
        require((lengths==small).sum()==8 and (lengths==small+1).sum()==8 and len(first)==16
                and first[0]>=8 and first[-1]+lengths[-1]<=504
                and (np.diff(first)-lengths[:-1]>=8).all(),"Invalid burst layout")
        starts.append(first)
    return np.stack(starts)


def replay(data,windows,targets):
    """Advance actual boards only. Check each cached window and its next observation."""
    index,actual,base = (data[k] for k in ("index","actual","base"))
    n,t = actual.shape
    require(index.shape==(n,4,t) and index.dtype.kind in "iu"
            and index.min()>=0 and index.max()<len(windows),"Invalid cache index")
    pages = np.empty((n,4,t+4,16),np.uint8)
    for code,world in enumerate(("A","D")):
        sample = cross_data.exam(world)["history"][AGE,:4]
        pages[base[:,0]==code,:,:4] = sample[:,[0,6,13,20]]
    for i in range(t):
        old = pages[:,:,3+i]
        pages[:,:,4+i] = np.where(actual[:,i,None,None],SUB[old],np.roll(old,1,axis=-1))
    for j in range(4):
        np.testing.assert_array_equal(windows[index,j],pages[:,:,j:j+t])
    np.testing.assert_array_equal(targets[index,actual[:,None,:]],pages[:,:,4:])


def routes(cue,costs,actual):
    """Consecutive raw wins, including runs while a copy is already incumbent."""
    result = np.empty((*cue.shape[:-1],len(NAMES),cue.shape[-1]),np.uint8)
    result[...,0,:] = cue
    result[...,-1,:] = actual
    result[...,1:-1,0] = cue[...,0,None]
    winner = (costs[...,1]<costs[...,0]).astype(np.int8)
    winner[costs[...,1]==costs[...,0]] = -1
    last,count = -1,0
    early = [False,False]
    for t in range(1,cue.shape[-1]):
        w = winner[...,t-1]
        count = np.where(w==-1,0,np.where(w==last,count+1,1))
        last = w
        for j,needed in enumerate((1,2,4,4),1):
            result[...,j,t] = np.where(count>=needed,w,result[...,j,t-1])
        for j,delay in enumerate((0,8)):
            s = t-delay
            pair = (count==2)&(cue[...,s]==w)&(cue[...,s-1]==w) if s>=1 else False
            if not j:
                result[...,4,t] = np.where(pair,w,result[...,4,t])
            provisional = pair | ((count==3)&early[j])
            result[...,5+j,t] = np.where(provisional,w,result[...,3,t])
            early[j] = pair
    return result


def readings(route,base,errors):
    """Recovery concerns the underlying rule, while misses concern the actual board."""
    changed = np.zeros_like(base,bool)
    changed[:,1:] = base[:,1:]!=base[:,:-1]
    # First future match at every time. Discard any that fall in a later visit.
    n = base.shape[1]
    when = np.where(route==base[:,None,:],np.arange(n),n)
    arrival = np.minimum.accumulate(when[...,::-1],axis=-1)[...,::-1]
    draw,start = np.nonzero(changed)
    end = np.full_like(start,n)
    end[:-1] = np.where(draw[1:]==draw[:-1],start[1:],n)
    first = arrival[draw,:,start]
    resolved = first<end[:,None]
    lag = (first-start[:,None])[resolved]
    totals = errors.sum(-1)
    return dict(misses=totals.mean(),by_draw=totals.mean(1),
                switches=(route[...,1:]!=route[...,:-1]).sum(-1).mean(),
                first_misses=(errors*changed[:,None,:]).sum(-1).mean(),unresolved=int((~resolved).sum()),
                lag=lag.mean() if lag.size else None,recovered=lag.size,within100=int((lag<=14).sum()))


def diagnostic(base,actual,cue,costs,errors):
    padded = np.column_stack((np.repeat(base[:,:1],3,axis=1),actual))
    mixed = np.logical_or.reduce([actual!=padded[:,i:i+actual.shape[1]] for i in range(3)])
    different = np.broadcast_to(mixed[:,None,:],errors.shape)
    a,d = costs[...,:-1,0],costs[...,:-1,1]
    return dict(mixed=int(different.sum()),mixed_misses=int(errors[different].sum()),
                steady_misses=int(errors[~different].sum()),disagree=int((cue[...,1:]!=(d<a)).sum()),
                comparisons=a.size,ties=int((a==d).sum()))


def comparisons(draws):
    trial = draws["Provisional"]
    return {name:dict(gain=float(x.mean()-trial.mean()),wins=int((trial<x).sum()),
                      losses=int((trial>x).sum()),ties=int((trial==x).sum()))
            for name,x in draws.items() if name not in ("Provisional","Informed")}


def check(out,vision,source,parent):
    with np.load(out/"cache.npz",allow_pickle=False) as f:
        cache = dict(f)
    windows = catalogue(cache,parent)
    predict(cache,windows,vision,source)
    targets,sums,miss = outcomes(cache)
    print("Verified all cache targets and decisions, eight parent choices and 64 CPU histories",flush=True)
    summary = json.loads((out/"summary.json").read_text())
    shared,advance = {},True
    for pace in ("stable","rapid"):
        for noise in ("clean","short","long"):
            key = pace+"_"+noise
            with np.load(out/(key+".npz"),allow_pickle=False) as f:
                data = dict(f)
            starts = schedule(data,pace,noise)
            np.testing.assert_array_equal(data["burst"],shared.setdefault(noise,data["burst"]))
            if noise=="clean":
                base = data["base"]
            np.testing.assert_array_equal(base,data["base"])
            if noise=="short":
                first = starts
            if noise=="long":
                np.testing.assert_array_equal(first,starts)
            replay(data,windows,targets)
            idx,actual = data["index"],data["actual"][:,None,:]
            cue,costs = cache["cue"][idx],sums[idx,actual]
            paths = routes(cue,costs,actual)
            np.testing.assert_array_equal(paths,data["route"],strict=True)
            rows = summary["results"][key]
            detail = diagnostic(base,data["actual"],cue,costs,miss[idx,actual,actual])
            np.testing.assert_equal(detail,rows["diagnostic"])
            draws = {}
            for i,name in enumerate(NAMES):
                path = paths[:,:,i]
                counts = readings(path,base,miss[idx,actual,path])
                draws[name] = counts["by_draw"]
                for field,value in counts.items():
                    np.testing.assert_equal(value,rows[name][field],err_msg=f"{key} {name} {field}")
            paired = comparisons(draws)
            np.testing.assert_equal(paired,summary["pairs"][key])
            if noise=="short":
                advance &= (paired["Supported"]["wins"]>=96 and paired["Supported"]["gain"]>0
                            and paired["Four"]["gain"]>0)
            print(key,"all trajectories, routes and counts matched",flush=True)
    require(summary["advance"] is advance,"Decision mismatch")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","vision","source","parent"):
        p.add_argument("--"+name,type=Path,required=True)
    torch.set_num_threads(4)
    check(**vars(p.parse_args()))
