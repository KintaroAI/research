"""Task 00324. Locked admission methods on fresh starts and a brief interruption."""
import argparse
import json
from pathlib import Path

import numpy as np

from entry_inputs import PATCH
from folio_eval import archive
from priming_audit import require
from probation_run import committed,outcome,provisional
from patience_run import route
from spread_run import read
from stream_live import save
import unbroken_run as U

METHODS = ("One","Wait24","Provisional")
STARTS = (0,3000,2500,0)
CASES = ("A","D","Motion","Pulse")


def sequence(out,i,field):
    if field in ("labels","pace"):
        with np.load(out/"stream.npz") as f:
            x = f[field]
    else:
        x = np.load(out/f"{field}.npy")
    if i==3:
        with np.load(out/"pulse.npz") as f:
            x[:PATCH] = f[field]
    require(0<=i<len(STARTS) and len(x)==U.LENGTH,"Unknown stream")
    return np.roll(x,-STARTS[i],axis=0)


def run(out,parent,cal):
    with np.load(parent/"keys.npz") as f:
        held = {w:f[w] for w in U.WORLDS}
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    keys = U.features(np.load(out/"clips.npy",mmap_mode="r"))
    shape = (len(STARTS),len(METHODS))
    size = (*shape,U.LENGTH-37)
    dest = dict(chosen=np.empty(size,np.uint8),request=np.empty(size,bool),
                held=np.empty(size,bool),sums=np.empty((*shape,3,4096),np.float64))
    dest.update({w:np.empty((*shape,len(x)),np.uint8) for w,x in held.items()})
    stats = []
    for i,start in enumerate(STARTS):
        # Rows through the 32nd-from-last start are entirely in this order.
        # The first eligible update occurs on observation 38.
        flags = sequence(out,i,"loss")[6:U.LENGTH-31].sum(1)>threshold
        if i==3:
            # The affected observations begin well after the first 31 frames.
            # Only keys starting in the first piece can change.
            clips = sequence(out,i,"clips")
            keys[:PATCH] = U.features(clips[:PATCH+24])[:PATCH]
        visible = keys[U.indices(start)[6:]]
        stats.append([])
        for j,name in enumerate(METHODS):
            if name=="Provisional":
                values = provisional(visible,flags)
            else:
                values = (*route(visible,flags,1 if name=="One" else 24),0)
            chosen,request,wait,final,counts,high,abandoned = values
            dest["chosen"][i,j] = chosen
            dest["request"][i,j],dest["held"][i,j] = request,wait
            dest["sums"][i,j] = final
            for w,x in held.items():
                dest[w][i,j] = read(final[None],x)[0]
            stats[i].append(dict(counts=counts.tolist(),high=high.tolist(),held=int(wait.sum()),
                                 requests=int(request.sum()),committed=committed(request,wait,chosen),
                                 abandoned=abandoned))
            print(CASES[i],name,stats[i][-1],flush=True)
        del visible
    save(out/"routes.npz",dest)
    results = []
    for i,case in enumerate(CASES):
        labels,pace = sequence(out,i,"labels"),sequence(out,i,"pace")
        rows = {}
        for j,name in enumerate(METHODS):
            opened = {w:dest[w][i,j] for w in U.WORLDS}
            row = outcome(labels,pace,dest["chosen"][i,j],opened,stats[i][j])
            rows[name] = row
            print(case,name,row["first"],row["pure"],row["open"],row["passed"],flush=True)
        results.append(rows)
    transfer = {m:all(r[m]["passed"] for r in results[:3]) for m in METHODS}
    stress = {m:results[-1][m]["passed"] for m in METHODS}
    archive(out/"summary.json",dict(results=results,transfer=transfer,stress=stress),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","cal"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
