"""Task 00323. Activate a possible new writer before committing any routing statistics."""
import argparse
import json
from pathlib import Path

import numpy as np

from familiarity_run import select
from folio_eval import archive
import patience_run as P
from priming_audit import require
from spread_run import read
from stream_live import save
import unbroken_run as U

METHODS = ("ThirtyTwo","Wait24","Provisional")


def provisional(keys,flags,delay=32):
    """Output a proposed writer every time. Admit a new center only on confirmation."""
    require(delay>=1 and len(keys)==len(flags),"Invalid hold or flags")
    sums = np.zeros((3,keys.shape[1]),np.float64)
    counts,high = np.zeros((2,3),np.int64)
    chosen = np.empty(len(keys),np.uint8)
    requests,temporary = np.zeros((2,len(keys)),bool)
    prev,pending,abandoned = None,0,0
    for i,(x,flag) in enumerate(zip(keys,flags,strict=True)):
        j = select(sums,counts,high,x,flag,prev)
        chosen[i] = prev = j
        requests[i] = counts[j]==0
        if i and requests[i] and pending+1<delay:
            temporary[i] = True
            pending += 1
            continue
        if not requests[i]:
            abandoned += pending
        pending = 0
        counts[j] += 1
        high[j] += flag
        sums[j] += x
    return chosen,requests,temporary,sums,counts,high,abandoned+pending


def committed(request,held,choices):
    return [int(hit[0])+38 if len(hit) else -1
            for j in range(3) for hit in [np.flatnonzero(request&~held&(choices==j))]]


def false_recovery(labels,choices,row):
    """A quick run counts as false when every pure training example in that visit misses."""
    onsets = np.flatnonzero(np.diff(labels))+1
    wrong = 0
    for a,b,lag in zip(onsets,np.r_[onsets[1:],len(labels)],row["lags"],strict=True):
        first = max(37,int(a)+31)
        if 0<=lag<=31 and first<b:
            target = row["mapping"][labels[a]]
            wrong += int(not np.any(choices[first-37:b-37]==target))
    return wrong


def outcome(labels,pace,chosen,opened,stats):
    row = U.score(labels,pace,chosen,opened,False)
    misses = false_recovery(labels,chosen,row)
    row.update(stats,false_recovery=misses,passed=row["passed"] and not misses)
    return row


def run(out,prior,parent,cal,delay):
    with np.load(parent/"keys.npz") as f:
        held = {w:f[w] for w in U.WORLDS}
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    probe = np.load(prior/"loss.npy").sum(1)>threshold
    keys = U.features(np.load(prior/"clips.npy",mmap_mode="r"))
    shape = (len(U.STARTS),len(METHODS))
    size = (*shape,U.LENGTH-37)
    dest = dict(chosen=np.empty(size,np.uint8),request=np.empty(size,bool),
                held=np.empty(size,bool),sums=np.empty((*shape,3,4096),np.float64))
    dest.update({w:np.empty((*shape,len(x)),np.uint8) for w,x in held.items()})
    stats = []
    for i,start in enumerate(U.STARTS):
        ix = U.indices(start)[6:]
        flags = probe[ix]
        visible = keys[ix]
        stats.append([])
        for j,name in enumerate(METHODS):
            if name=="Provisional":
                values = provisional(visible,flags)
            else:
                values = (*P.route(visible,flags,32 if name=="ThirtyTwo" else 24),0)
            choices,request,wait,final,counts,high,abandoned = values
            dest["chosen"][i,j] = choices
            dest["request"][i,j],dest["held"][i,j] = request,wait
            dest["sums"][i,j] = final
            for w,x in held.items():
                dest[w][i,j] = read(final[None],x)[0]
            stats[i].append(dict(counts=counts.tolist(),high=high.tolist(),held=int(wait.sum()),
                                 requests=int(request.sum()),committed=committed(request,wait,choices),
                                 abandoned=abandoned))
            print(i,name,stats[i][-1],flush=True)
        del visible
    with np.load(delay/"routes.npz") as f:
        for k in dest:
            np.testing.assert_array_equal(f[k][:,3],dest[k][:,0],strict=True)
    out.mkdir(parents=True,exist_ok=True)
    save(out/"routes.npz",dest)
    results = []
    with np.load(prior/"stream.npz") as f:
        for i,start in enumerate(U.STARTS):
            labels,pace = np.roll(f["labels"],-start),np.roll(f["pace"],-start)
            rows = {}
            for j,name in enumerate(METHODS):
                opened = {w:dest[w][i,j] for w in U.WORLDS}
                row = outcome(labels,pace,dest["chosen"][i,j],opened,stats[i][j])
                rows[name] = row
                print(start,name,row["first"],row["pure"],row["open"],row["passed"],flush=True)
            results.append(rows)
    advance = all(r["Provisional"]["passed"] for r in results)
    archive(out/"summary.json",dict(results=results,advance=advance),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","prior","cal","delay"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
