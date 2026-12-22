"""Task 00301. Separate the effect of a second imagined change from route selection."""
import argparse
import json
from pathlib import Path

import numpy as np

from alignment_scores import route,track
import cross_data as data
import cross_discs
from events_model import NAMES
from folio_eval import archive
from midpoint_model import PERIODS, WORLDS, draw, pages
from priming_audit import require
from priming_scores import _read
from shift_check import IDS
from stream_live import save


def choices(out,parent,world):
    with np.load(out/(world+".npz")) as f,np.load(parent/(world+".npz")) as p:
        for field in ("period","age"):
            np.testing.assert_array_equal(f[field],p[field],strict=True)
        inferred = route(f)
        return np.stack((inferred,inferred,route(p)))


def boards(out,d,rows,routes):
    both = []
    targets = []
    for w in ("A","D"):
        key = w+str(d)
        correct = IDS[pages(w,d)[1].reshape(-1,8,16)]
        targets.append(correct[:,6])
        with np.load(out/(key+".npz")) as f:
            g = f["guesses"]
        answers = []
        for j,name in enumerate(NAMES):
            chosen = routes[key][j]
            prediction = g[min(j,1),np.arange(len(chosen)),chosen]
            flags = prediction==correct
            answers.append(flags[:,6])
            hits = flags.sum((0,2)).tolist()
            rows[name][str(d)][w] = dict(total=correct[:,6].size,correct=hits[6],horizons=hits)
        both.append(np.stack(answers))
    mask = targets[0]!=targets[1]
    for name,hits in zip(NAMES,both[0] & both[1] & mask,strict=True):
        row = rows[name][str(d)]
        row["joint"] = dict(total=int(mask.sum()),correct=int(hits.sum()),by_age=hits.reshape(d,-1).sum(1).tolist(),
                            denominators=mask.reshape(d,-1).sum(1).tolist())
        row["mean"] = 100*(sum(row["A"]["horizons"])+sum(row["D"]["horizons"]))/(16*row["A"]["total"])


def motion(out,rows,routes):
    with np.load(out/"Discs.npz") as f:
        pixels = f["pixels"]
    for j,name in enumerate(NAMES):
        p = pixels[min(j,1),np.arange(1024),routes["Discs"][j]]
        rows[name]["Discs"] = cross_discs.score(np.broadcast_to(p[:,None],(1024,8,64,64)))


def stream(out,crossing,rows,routes):
    history,actions = draw(crossing)
    errors = np.zeros((3,2,7),np.int64)
    for b in range(4):
        key = "Stream"+str(b)
        current = data.render(history[b,4:-1])
        target = IDS[history[b,5:]]
        with np.load(out/(key+".npz")) as f:
            images = f["pixels"].reshape(2,7,512,2,64,64)
        selected = routes[key].reshape(3,7,512)
        for j in range(3):
            for age in range(7):
                p = images[min(j,1),age]
                s = track(p,current,selected[j,age,0])
                selected[j,age] = s
                g = _read(p.reshape(-1,64,64)).reshape(512,2,16)
                misses = (g!=target[:,None]).sum(-1)
                errors[j,0,age] += misses[np.arange(512),s].sum()
                errors[j,1,age] += misses[np.arange(512),actions].sum()
    for name,(live,informed) in zip(NAMES,errors,strict=True):
        rows[name]["Stream"] = dict(misses=int(live.sum()),by_age=live.tolist(),informed=informed.tolist())


def compare(row,raw):
    good = all(row[k]["mean"]>=raw[k]["mean"]+5 and
               row[k]["joint"]["correct"]>=raw[k]["joint"]["correct"]-.01*raw[k]["joint"]["total"]
               for k in ("5","9"))
    familiar = row["7"]["joint"]
    food = row["Discs"]["food"]["hits"]-raw["Discs"]["food"]["hits"]
    success = (good and familiar["correct"]>=.95*familiar["total"] and abs(food)<=.01*2048
               and row["Stream"]["misses"]<=raw["Stream"]["misses"])
    quick = row["5"]["joint"]
    require(sum(quick["denominators"][3:])==3810,"Changed two-step conflicts")
    hits = sum(quick["by_age"][3:])
    return dict(transfer=success,two=hits>=.75*3810,hits=hits)


def score(out,parent,crossing):
    routes = {w:choices(out,parent,w) for w in WORLDS}
    rows = {name:{str(d):{} for d in PERIODS} for name in NAMES}
    for d in PERIODS:
        boards(out,d,rows,routes)
    motion(out,rows,routes)
    stream(out,crossing,rows,routes)
    raw = json.loads((parent/"summary.json").read_text())["results"]["Raw"]
    comparison = {k:compare(v,raw) for k,v in rows.items()}
    usage = {w:{k:np.bincount(r,minlength=2).tolist() for k,r in zip(NAMES,paths,strict=True)}
             for w,paths in routes.items()}
    advance = comparison["Events"]["transfer"] and comparison["Events"]["two"]
    save(out/"routes.npz",routes)
    archive(out/"summary.json",dict(results=rows,comparison=comparison,usage=usage,advance=advance),False)
    for k,r in rows.items():
        print(k,[(d,round(r[d]["mean"],3),r[d]["joint"]["correct"]) for d in ("5","7","9")],r["Stream"])
    print(comparison,advance)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent","crossing"):
        p.add_argument("--"+key,type=Path,required=True)
    score(**vars(p.parse_args()))
