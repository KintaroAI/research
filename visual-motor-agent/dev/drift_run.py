"""Task 00328. Retrospective recognition and writing on the two display clocks."""
import argparse
import json
from pathlib import Path

import numpy as np

from drift_inputs import CLOCKS
from entry_run import STARTS
from folio_eval import archive
from priming_audit import require
from probation_run import committed, outcome, provisional
from spread_run import read
from stream_live import save
import unbroken_run as U

METHODS = ("Live","Probe","Aligned")


def pure38(labels,choices,mapping):
    single = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,38),axis=1)==0
    assigned = np.argsort(mapping)[choices]
    hist = np.bincount(3*labels[37:][single]+assigned[single],minlength=9)
    return hist.reshape(3,3).tolist()


def proposals(method,start,keys,errors,views,threshold):
    # i denotes the start of a 38-frame observation. The actual training
    # example starts at i+6. No window crosses the start of this rotation.
    n = len(keys)
    span = (start+np.arange(n-37))%n
    real = (span+6)%n
    codes = keys[real]
    loss = errors[real]
    if method!="Live":
        rows = views["id"][span]
        ok = rows>=0
        loss[ok] = views["loss"][rows[ok]]
        if method=="Aligned":
            codes[ok] = views["keys"][rows[ok]]
    return codes,loss.sum(1)>threshold


def criteria(report):
    def errors(m):
        return sum(int(np.sum(v)-np.trace(v)) for row in report["Jitter"]
                   for v in [np.asarray(row[m]["pure"])])
    cost = errors("Live")
    passed = {m:all(row[m]["passed"] for c in CLOCKS for row in report[c])
              and cost>0 and 2*errors(m)<=cost for m in METHODS[1:]}
    return dict(advance=passed,preferred=next((k for k,v in passed.items() if v),None))


def clock(out,source,held,threshold):
    with np.load(source/"stream.npz") as f:
        labels,pace = f["labels"],f["pace"]
    keys = U.features(np.load(source/"clips.npy",mmap_mode="r"))
    errors = np.load(source/"loss.npy")
    with np.load(out/"views.npz") as f:
        views = dict(f)
    shape = (3,len(METHODS))
    size = (*shape,U.LENGTH-37)
    dest = dict(chosen=np.empty(size,np.uint8),request=np.empty(size,bool),
                held=np.empty(size,bool),sums=np.empty((*shape,3,4096),np.float64))
    dest.update({w:np.empty((*shape,len(x)),np.uint8) for w,x in held.items()})
    results = []
    for i,start in enumerate(STARTS[:3]):
        truth,speeds = np.roll(labels,-start),np.roll(pace,-start)
        rows = {}
        for j,name in enumerate(METHODS):
            codes,flags = proposals(name,start,keys,errors,views,threshold)
            chosen,request,wait,final,counts,high,abandoned = provisional(codes,flags)
            del codes
            dest["chosen"][i,j] = chosen
            dest["request"][i,j],dest["held"][i,j] = request,wait
            dest["sums"][i,j] = final
            opened = {w:read(final[None],x)[0] for w,x in held.items()}
            for w,x in opened.items():
                dest[w][i,j] = x
            stats = dict(counts=counts.tolist(),high=high.tolist(),held=int(wait.sum()),
                         requests=int(request.sum()),committed=committed(request,wait,chosen),
                         abandoned=abandoned)
            row = outcome(truth,speeds,chosen,opened,stats)
            row["pure38"] = pure38(truth,chosen,row["mapping"])
            rows[name] = row
            print(out.name,i,name,row["pure"],row["open"],row["passed"],flush=True)
        results.append(rows)
    if out.name=="Regular":
        with np.load(source/"routes.npz") as f:
            require(set(f.files)==set(dest),"Unexpected control fields")
            for k,x in dest.items():
                np.testing.assert_array_equal(f[k][:3,2],x[:,0],strict=True)
    save(out/"routes.npz",dest)
    return results


def run(out,parent,cal,prior):
    with np.load(parent/"keys.npz") as f:
        held = {w:f[w] for w in U.WORLDS}
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    report = {c:clock(out/c,prior if c=="Regular" else out/c,held,threshold) for c in CLOCKS}
    decision = criteria(report)
    archive(out/"summary.json",dict(**report,**decision),False)
    print(decision,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","cal","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
