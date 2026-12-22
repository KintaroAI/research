"""Task 00315. Read the recent pre-update costs from the original life."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from trace_train import original

METHODS = ("Maximum","Quantile","Absolute")


def bounds(loss):
    require(loss.shape==(90048,2) and loss.dtype==np.float32 and np.isfinite(loss).all()
            and (loss>=0).all(),"Invalid training errors")
    cost = loss.sum(1)
    rank = (len(cost)*999+999)//1000
    return dict(Maximum=float(cost.max()),Quantile=float(np.partition(cost,rank-1)[rank-1]),Absolute=.125)


def measure(discs):
    state,source = original(discs,960000)
    end = int(state["updates"])
    start = end-192*469
    require(end==1920*469 and start==1728*469,"Wrong checkpoint")
    with np.load(discs/"Run"/"training.npz") as f:
        ids = f["starts"][start:end]
        loss = f["losses"][start:end]
    expected = (np.arange(1728,1920)[:,None]*500+np.arange(469)).ravel()
    np.testing.assert_array_equal(ids,expected,strict=True)
    return dict(source=source,start=start,stop=end,thresholds=bounds(loss),
                sha256=hashlib.sha256(loss).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","discs"):
        p.add_argument("--"+k,type=Path,required=True)
    args = p.parse_args()
    record = measure(args.discs)
    args.out.mkdir(exist_ok=True,parents=True)
    archive(args.out/"bounds.json",record,False)
    print(record,flush=True)
