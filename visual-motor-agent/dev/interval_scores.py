"""Task 00303. Separate incorrect timing from incorrect content at all eight horizons."""
import argparse
from pathlib import Path

import numpy as np

from alignment_scores import route
import cross_discs
from folio_eval import archive
from interval_model import FIXED, NAMES, WORLDS, observe, pages, positions
from priming_audit import require
from shift_check import IDS


def results(f):
    boards = f["starts"][f["board"]]
    future = positions(f["intervals"],f["age"])[:,24:]
    targets = {w:IDS[pages(w,boards,future)] for w in ("A","D")}
    mask = targets["A"][:,6]!=targets["D"][:,6]
    for k in ("period","jumps","missing"):
        np.testing.assert_array_equal(f["A_"+k],f["D_"+k])
    rows = {}
    for j,name in enumerate(NAMES):
        period = f["A_period"][j]
        active = period>0
        wrong = active[:,None] & (f["A_jumps"][j]!=future)
        row = dict(covered=int(active.sum()),wrong_period=int((active & (period!=f["intervals"][:,6])).sum()),
                   missing=int(f["A_missing"][j].sum()),wrong_timing=int(wrong.sum()))
        joint = mask.copy()
        misses = np.zeros_like(future)
        for k,(w,correct) in enumerate(targets.items()):
            hits = f[w+"_guesses"][j]==correct
            row[w] = dict(horizons=hits.sum((0,2)).tolist(),total=hits[:,6].size,
                          choice=int((f[w+"_route"][j]==k).sum()))
            joint &= hits[:,6]
            misses += (~hits).sum(-1)
        row.update(mean=100*(32*future.size-int(misses.sum()))/(32*future.size),
                   joint=dict(correct=int(joint.sum()),total=int(mask.sum())),
                   misses_fallback=int(misses[~active].sum()),misses_wrong_timing=int(misses[wrong].sum()),
                   misses_right_timing=int(misses[active[:,None] & ~wrong].sum()))
        rows[name] = row
    return rows


def motion(parent):
    x = cross_discs.cases()[0]
    for i in range(0,len(x),64):
        require(not observe(x[i:i+64])[1]["period"].any(),"A trigger fired on motion")
    with np.load(parent/"Discs.npz") as f:
        require(not f["period"].any(),"Parent changed motion")
        selected = f["pixels"][1,np.arange(1024),route(f)]
    return cross_discs.score(np.broadcast_to(selected[:,None],(1024,8,64,64)))


def joint(row):
    return 100*row["joint"]["correct"]/row["joint"]["total"]


def decision(rows):
    fixed = rows["Ten"]["One"]["mean"]>=rows["Ten"]["Two"]["mean"]+5
    for kind in FIXED:
        one,two = (rows[kind][k] for k in ("One","Two"))
        fixed &= joint(one)>=95
        if kind!="Ten":
            fixed &= one["mean"]>=two["mean"]-1 and joint(one)>=joint(two)-1
    robust = all(rows[kind]["One"]["mean"]>=rows[kind][ref]["mean"]-2
                 for kind in ("Alternating","Jitter") for ref in ("Two","Raw"))
    return dict(regular=fixed,general=fixed and robust)


def score(out,parent):
    rows = {}
    for world in WORLDS:
        with np.load(out/(world+".npz")) as f:
            rows[world] = results(f)
        print(world,[(name,round(r["mean"],3),round(joint(r),3)) for name,r in rows[world].items()])
    flags = decision(rows)
    print(flags)
    archive(out/"summary.json",dict(results=rows,Discs=motion(parent),**flags),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent"):
        p.add_argument("--"+key,type=Path,required=True)
    score(**vars(p.parse_args()))
