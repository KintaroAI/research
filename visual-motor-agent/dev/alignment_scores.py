"""Task 00298. Compare the three estimates at identical physical target times."""
import argparse
from pathlib import Path

import numpy as np

from alignment_run import NAMES, trajectory
import cross_data as data
import cross_discs
from folio_eval import archive
from priming_audit import require
from priming_scores import _read
from shift_check import IDS
from stream_live import save


def route(f):
    scores = f["loss"].sum(-1)
    require(np.isfinite(scores).all(),"Non-finite comparison")
    return scores.argmin(1).astype(np.uint8)


def track(pixels,observed,initial):
    """Compare each previous +7 prediction to the current board before choosing."""
    n = len(pixels)
    require(observed.shape==(n,64,64) and pixels.shape==(n,2,64,64),"History shape")
    errors = (pixels[:-1].astype(np.int32)-observed[1:,None])**2
    sums = errors.sum(axis=(-1,-2))
    path = np.empty(n,np.uint8)
    path[0] = initial
    for i,(a,d) in enumerate(sums,1):
        path[i] = path[i-1] if a==d else int(d<a)
    return path


def stream_results(out,crossing,rows,routes):
    boards,actions = trajectory(crossing)
    with np.load(out/"Stream.npz") as f:
        initial = route(f).reshape(7,4,512)[:,:,0]
        pixels = f["pixels"].reshape(3,7,4,512,2,64,64)
        shifts = f["copies"]
    selections = np.empty((3,7,4,512),np.uint8)
    current = data.render(boards[:,4:-1])
    target = IDS[boards[:,5:]]
    for m,name in enumerate(NAMES):
        errors,informed = [],[]
        for age in range(7):
            misses,ideal = 0,0
            for b,images in enumerate(pixels[m,age]):
                path = track(images,current[b],initial[age,b])
                selections[m,age,b] = path
                decoded = _read(images.reshape(-1,64,64)).reshape(512,2,16)
                wrong = (decoded!=target[b,:,None]).sum(-1)
                misses += int(wrong[np.arange(512),path].sum())
                ideal += int(wrong[np.arange(512),actions].sum())
            errors.append(misses)
            informed.append(ideal)
        rows[name]["Stream"] = dict(misses=sum(errors),by_age=errors,informed=informed)
    with np.load(crossing/"rapid_short.npz") as f:
        np.testing.assert_array_equal(f["route"][0,:,1],selections[0,3],strict=True)
    routes["Stream"] = selections.reshape(3,-1)
    return shifts


def passes(rows):
    before,now = rows["Raw"],rows["Alignment"]
    delta = np.subtract(now["joint"]["by_age"],before["joint"]["by_age"])
    food = now["Discs"]["food"]["hits"]-before["Discs"]["food"]["hits"]
    return bool(delta[0]>=0.30*1907 and delta[1:].sum()>=-0.01*11442 and abs(food)<=0.01*2048
                and now["Stream"]["misses"]<before["Stream"]["misses"])


def score(out,crossing,parent):
    routes,extensions = {},{}
    rows = {k:{} for k in NAMES}
    answers = {}
    for key in ("A","D","Discs"):
        with np.load(out/(key+".npz")) as f:
            routes[key] = idx = route(f)
            extensions[key] = f["copies"]
            with np.load(parent/"choices.npz") as p:
                np.testing.assert_array_equal(p["Suffix_"+key],idx,strict=True)
            if key=="Discs":
                frames = f["pixels"][:,np.arange(len(idx)),idx]
                for name,images in zip(NAMES,frames,strict=True):
                    rows[name][key] = cross_discs.score(np.broadcast_to(images[:,None],(len(images),8,64,64)))
                continue
            pred = f["guesses"][:,np.arange(len(idx)),idx]
            target = IDS[data.exam(key)["future"].reshape(-1,8,16)]
            right = pred==target
            answers[key] = (right[:,:,6],target[:,6])
            for name,flags in zip(NAMES,right,strict=True):
                counts = flags.sum((0,2)).tolist()
                rows[name][key] = dict(total=14336,correct=counts[6],horizons=counts)
    (a,ta),(d,td) = answers["A"],answers["D"]
    different = ta!=td
    require((different.reshape(7,-1).sum(1)==1907).all(),"Changed conflicts")
    for name,hits in zip(NAMES,a & d & different,strict=True):
        rows[name]["joint"] = dict(total=13349,correct=int(hits.sum()),by_age=hits.reshape(7,-1).sum(1).tolist())
    extensions["Stream"] = stream_results(out,crossing,rows,routes)
    counts = {k:np.bincount(v,minlength=4).tolist() for k,v in extensions.items()}
    save(out/"routes.npz",routes)
    archive(out/"summary.json",dict(results=rows,advance=passes(rows),extensions=counts),False)
    print("Inferred extension counts",counts)
    for k,v in rows.items():
        print(k,v["joint"],v["Discs"]["food"]["hits"],v["Stream"])
    print("Advance",passes(rows))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","crossing","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    score(**vars(p.parse_args()))
