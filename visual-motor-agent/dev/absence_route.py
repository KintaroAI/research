"""Task 00332. Continue the committed vm-00315 router through the absence."""
import argparse
import json
from pathlib import Path

import numpy as np

import absence_inputs as I
from familiarity_run import select
from priming_audit import require
from spread_inputs import feature
from spread_run import read
from stream_live import save
from suffix_model import WORLDS


def history(start):
    return np.load(I.verify(start/"Steady/selection.npz",I.SELECTION))


def advance(clips, flags, sums, counts, high, previous, ticks):
    """Each key uses the input part of the just completed example."""
    n = len(flags)
    require(len(clips)==n+28 and ticks[0]==0 and ticks[-1]==n
            and all(a<b for a,b in zip(ticks,ticks[1:])), "Invalid observation schedule")
    require((counts>0).all() and (high<=counts).all() and (high>=0).all(),
            "The continuation requires three committed writers")
    chosen = np.empty(n,np.uint8)
    snapshots = []
    def snapshot():
        snapshots.append((sums.copy(), counts.copy(), high.copy()))
    snapshot()
    for a in range(0,n,64):
        offsets = np.arange(a,min(a+64,n))[:,None]
        keys = feature(clips[offsets+4*np.arange(6)])
        for j,x in enumerate(keys,a):
            # With all slots committed, Provisional uses select on every tick.
            # There is no pending request and no further admission delay.
            slot = select(sums,counts,high,x,flags[j],previous)
            previous = slot
            chosen[j] = slot
            sums[slot] += x
            counts[slot] += 1
            high[slot] += flags[j]
            if j+1 in ticks:
                snapshot()
    return dict(chosen=chosen, **{k:np.stack(rows) for k,rows in
                                zip(("sums","counts","high"), zip(*snapshots), strict=True)})


def route(out,start,prior,cal,parent):
    info = json.loads(I.verify(prior/"summary.json",I.ROUTER).read_text())
    stats = info["results"][0]["Provisional"]
    threshold = json.loads(I.verify(cal/"bounds.json",I.CAL).read_text())["thresholds"]["Maximum"]
    clips = np.load(out/"clips.npy",mmap_mode="r")
    loss = np.load(out/"loss.npy")
    require(loss.shape==(I.LENGTH,2) and np.isfinite(loss).all() and (loss>=0).all()
            and clips.shape==(I.LENGTH+28,64,4,4),"Invalid frozen observations")
    flags = loss.sum(axis=1)>threshold
    with history(start) as old, np.load(I.verify(parent/"keys.npz",I.KEYS)) as cases:
        counts = old["counts"][-1].copy()
        np.testing.assert_array_equal(counts,stats["counts"])
        result = advance(clips,flags,old["sums"][-1].copy(),counts,np.array(stats["high"]),
                         int(old["chosen"][-1]), I.SAVES)
        for w in WORLDS:
            result[w+"_route"] = read(result["sums"],cases[w])
            np.testing.assert_array_equal(result[w+"_route"][0],old[w+"_route"][-1],strict=True)
    np.testing.assert_array_equal(result["counts"].sum(axis=1)-sum(stats["counts"]), I.SAVES)
    save(out/"routing.npz",result)
    print("Writer counts", np.bincount(result["chosen"],minlength=3),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","start","prior","cal","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    route(**vars(p.parse_args()))
