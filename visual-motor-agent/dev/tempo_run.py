"""Task 00320. Test each decision time against a majority at the same deadline."""
import argparse
from itertools import groupby,permutations
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from spread_run import ORDERS, WORLDS, read
from stream_live import save
from tempo_inputs import CONDITIONS, N
from window_run import assign

METHODS = ("First","Second","Third","Fourth","Fifth","Sixth","Last","Seven")
BLOCKS = (np.arange(N,N+N//2),np.arange(2*N,3*N),np.arange(N),np.arange(N+N//2,2*N))


def proposals(loss,limit):
    require(loss.shape[-2:]==(7,2) and np.isfinite(loss).all() and (loss>=0).all(),"Bad forecasts")
    values = loss.sum(-1)>limit
    return np.concatenate([values,(values.sum(-1)>=4)[...,None]],axis=-1).swapaxes(-1,-2)


def check_prior(prior,limit):
    with np.load(prior/"votes.npz") as f:
        rows = proposals(f["loss"],limit)
        np.testing.assert_array_equal(rows[:7].T,f["votes"],strict=True)
        np.testing.assert_array_equal(rows[[0,7]],f["flags"],strict=True)
        require((rows[1:7]==rows[7]).all() and (rows[0]!=rows[7]).sum()==7,
                "Wrong earlier offset comparison")


def stats(labels,writers,reads):
    mapping = max(permutations(range(3)),key=lambda p:int((np.array(p)[labels]==writers).sum()))
    match = np.array(mapping)[labels]==writers
    correct = [int(match[labels==i].sum()) for i in range(3)]
    worst = max((sum(1 for _ in g) for ok,g in groupby(match) if not ok),default=0)
    opened = [int((reads[w]==mapping[i]).sum()) for i,w in enumerate(WORLDS)]
    passed = (min(correct)*100>=99*N and worst<=2 and
              all(100*n>=95*len(reads[w]) for n,w in zip(opened,WORLDS,strict=True)))
    return dict(mapping=list(mapping),correct=correct,longest=worst,open=opened,passed=passed)


def summary(results):
    passes,errors = {},{}
    for j,m in enumerate(METHODS):
        parts = [[r[j] for condition in group for r in condition] for group in (results[:8],results[8:])]
        passes[m] = [sum(row["passed"] for row in rows) for rows in parts]
        errors[m] = [sum(3*N-sum(row["correct"]) for row in rows) for rows in parts]
    control = min(errors["Second"][1],errors["Last"][1])
    advance = (passes["Seven"][0]==48 and passes["Seven"][1]>=120 and
               control>0 and 2*errors["Seven"][1]<=control)
    return dict(results=results,passes=passes,errors=errors,advance=advance)


def run(out,parent,cal,prior):
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    check_prior(prior,limit)
    with np.load(out/"inputs.npz") as f:
        x,flags = f["features"],proposals(f["loss"],limit)
    with np.load(parent/"keys.npz") as f:
        cases = {w:f[w] for w in WORLDS}
    shape = (len(CONDITIONS),len(ORDERS),len(METHODS))
    arrays = dict(flags=flags,chosen=np.empty((*shape,3*N),np.uint8))
    arrays.update({w:np.empty((*shape,len(v)),np.uint8) for w,v in cases.items()})
    results = []
    for i,name in enumerate(CONDITIONS):
        cond = []
        for j,order in enumerate(ORDERS):
            idx = np.concatenate([BLOCKS[k] for k in order])
            labels = idx//N
            stream = x[i,idx]
            memo,rows = {},[]
            for k,marks in enumerate(flags[i]):
                key = marks.tobytes()
                if key not in memo:
                    writers,sums = assign(stream,marks[idx],{3*N})
                    reads = {w:read(sums,v)[0] for w,v in cases.items()}
                    memo[key] = writers,reads,stats(labels,writers,reads)
                writers,reads,row = memo[key]
                arrays["chosen"][i,j,k] = writers
                for w,r in reads.items():
                    arrays[w][i,j,k] = r
                rows.append(row)
            cond.append(rows)
        results.append(cond)
        print(name,"passes",[sum(row[k]["passed"] for row in cond) for k in range(8)],flush=True)
    save(out/"routes.npz",arrays)
    result = summary(results)
    archive(out/"summary.json",result,False)
    print(result["errors"],result["advance"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","parent","cal","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
