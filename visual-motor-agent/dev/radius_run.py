"""Task 00313. Scale center distances by the group's mean angular distance."""
import argparse
from pathlib import Path

import numpy as np

from priming_audit import require
from stream_live import save


def widths(full):
    with np.load(full/"Guard"/"selection.npz") as f:
        totals,counts = f["sums"][-1],f["counts"][-1]
    require((counts>0).all(),"Empty group")
    r = 1-np.linalg.norm(totals,axis=1)/counts
    require(r.shape==(3,) and ((0<r)&(r<1)).all(),"Degenerate group")
    return r


def route(costs):
    """Keep a previous assignment on a close decision. Never reset at a hidden cut."""
    best = costs.argmin(1)
    choices = np.empty(len(best),np.uint8)
    chosen = best[0]
    for i,j in enumerate(best):
        if costs[i,chosen]-costs[i,j]>.05:
            chosen = j
        choices[i] = chosen
    return choices


def policies(scores,r):
    require(scores.ndim==2 and scores.shape[1]==3 and np.isfinite(scores).all(),"Invalid cosine scores")
    require(np.isfinite(r).all() and (r>0).all(),"Invalid radius")
    d = 1-scores
    ratio = d/r
    adjusted = r.mean()*(ratio+np.log(r))
    return np.stack([route(d),route(adjusted),route(r.mean()*ratio),scores.argmax(1).astype(np.uint8)])


def run(out,full,prior):
    r = widths(full)
    result = dict(radius=r)
    for key,root,start in (("Develop",prior,0),("Rapid",out,0),("Three",out,32)):
        rows = []
        for i in range(start,start+32):
            with np.load(root/"inputs"/f"{i}.npz") as f:
                choices = policies(f["scores"],r)
                if key=="Develop":
                    np.testing.assert_array_equal(choices[0],f["choices"][0],strict=True)
            rows.append(choices)
        result[key] = np.stack(rows)
    save(out/"routes.npz",result)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","full","prior"):
        p.add_argument("--"+k,type=Path,required=True)
    run(**vars(p.parse_args()))
