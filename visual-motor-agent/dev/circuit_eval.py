"""Task 00353. Compare live and committed predictions with identical visual lookup."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cede_eval as C
from folio_eval import archive
from priming_audit import require
from trace_train import original
from veto_eval import fingerprint


def inventory(folder,ticks,frozen):
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        keys = [{w:f[w+"_route"][i] for w in C.ROWS} for i in range(len(ticks))]
    ids,unique,records = None,{},{}
    for t,q in zip(ticks,keys,strict=True):
        for model,report in (("",""),("slow_","permanent_")):
            with np.load(folder/f"{model}{t}.npz") as f:
                if ids is None:
                    ids = f["indices"]
                np.testing.assert_array_equal(ids,f["indices"],strict=True)
                values = f["values"]
            require(values.shape==(3,15808) and np.isfinite(values).all(),"Wrong private state")
            predictors = np.vstack((values,frozen[ids]))
            names = tuple(fingerprint(x) for x in predictors)
            unique.update(zip(names,predictors,strict=True))
            records[report,t] = names,q
    return ids,unique,records


def evaluate(out,vision,discs,letter,ticks,workers):
    folder = out/"Cede"
    state,_ = original(discs,960000)
    frozen = state["weights"].numpy()
    ids,unique,records = inventory(folder,ticks,frozen)
    C.forecasts(out,vision,frozen,ids,unique)
    truth = C.letters.targets()
    C.cross_discs.cases()
    copy = C.court.measure(C.court.visible()[:,-1])
    def read(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return C.unpack(f)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique,pool.map(read,unique),strict=True))
    for (report,t),(names,q) in records.items():
        rows = C.table([cache[n] for n in names],q,truth,copy)
        archive(folder/f"{report}score_{t}.json",rows,False)
        print(report or "visible",t,rows["Key"]["paddle"],rows["Key"]["pct"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    evaluate(**vars(p.parse_args()))
