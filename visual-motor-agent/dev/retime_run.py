"""Task 00326. Hold the visual key fixed while changing recognition or admission."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from probation_run import provisional
from spread_run import ORDERS, WORLDS, read
from stream_live import save
from tempo_inputs import CONDITIONS, N
from tempo_run import BLOCKS, stats

METHODS = ("Last One","Last Two","Retime One","Retime Two")


def recognize(flags):
    require(flags.shape==(29,2,3*N) and flags.dtype==bool,"Wrong flag shape or type")
    last,changed = flags[:,:,:N].sum(2).T
    return bool(changed[:8].sum()<=last[:8].sum()+1 and
                10*changed[8:].sum()<=last[8:].sum() and
                flags[:,1,N:2*N].all() and not flags[:,1,2*N:].any())


def summarize(results,flags):
    passes,errors = {},{}
    for j,m in enumerate(METHODS):
        parts = [[r[j] for cond in group for r in cond] for group in (results[:8],results[8:])]
        passes[m] = [sum(row["passed"] for row in part) for part in parts]
        errors[m] = [sum(3*N-sum(row["correct"]) for row in part) for part in parts]
    best = METHODS[-1]
    return dict(results=results,passes=passes,errors=errors,recognition=recognize(flags),
                advance=(passes[best][0]==48 and passes[best][1]>=120 and
                         2*errors[best][1]<=errors[METHODS[0]][1]))


def assign(stream,marks,indices,delay,cases):
    writers,request,temp,sums,_,_,abandoned = provisional(stream,marks[indices],delay)
    views = {w:read(sums[None],v)[0] for w,v in cases.items()}
    row = stats(indices//N,writers,views)
    row.update(abandoned=abandoned,first_a=writers[indices<N][:3].tolist())
    return dict(chosen=writers,requests=request,temporary=temp,**views),row


def run(out,parent,cal,prior):
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(prior/"inputs.npz") as f,np.load(out/"inputs.npz") as g:
        x,flags = f["features"],np.stack((f["loss"][:,:,-1],g["loss"]),axis=1).sum(-1)>limit
    with np.load(parent/"keys.npz") as f:
        cases = {w:f[w] for w in WORLDS}
    shape = (len(CONDITIONS),len(ORDERS),len(METHODS))
    arrays = dict(flags=flags,chosen=np.empty((*shape,3*N),np.uint8))
    arrays.update({w:np.empty((*shape,3*N),bool) for w in ("requests","temporary")})
    arrays.update({w:np.empty((*shape,len(v)),np.uint8) for w,v in cases.items()})
    with np.load(prior/"routes.npz") as f:
        np.testing.assert_array_equal(flags[:,0],f["flags"][:,6],strict=True)
        controls = {w:f[w][:,:,6] for w in ("chosen",*WORLDS)}
    results = []
    for i,name in enumerate(CONDITIONS):
        cond = []
        for j,order in enumerate(ORDERS):
            idx = np.concatenate([BLOCKS[k] for k in order])
            stream = x[i,idx]
            memo,rows = {},[]
            for k in range(len(METHODS)):
                marks,delay = flags[i,k//2],k%2+1
                key = marks.tobytes(),delay
                if key not in memo:
                    memo[key] = assign(stream,marks,idx,delay,cases)
                data,row = memo[key]
                for w,r in data.items():
                    arrays[w][i,j,k] = r
                    if k==0 and w in controls:
                        np.testing.assert_array_equal(controls[w][i,j],r,strict=True)
                rows.append(row)
            cond.append(rows)
        results.append(cond)
        print(name,"passes",[sum(row[k]["passed"] for row in cond) for k in range(4)],flush=True)
    save(out/"routes.npz",arrays)
    result = summarize(results,flags)
    archive(out/"summary.json",result,False)
    print({k:v for k,v in result.items() if k!="results"},flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent","cal","prior"):
        p.add_argument("--"+key,type=Path,required=True)
    run(**vars(p.parse_args()))
