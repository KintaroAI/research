"""Task 00293. Account for temporary predictions and all time spent on the wrong path."""
import argparse
from pathlib import Path

import numpy as np

from draws_stats import paired
from folio_eval import archive
from persistence_data import DRAWS, ROWS
from priming_audit import require
from provisional_run import CONDITIONS, NAMES


def read(out,name):
    with np.load(out/name/"stream.npz") as x, np.load(out/name/"paths.npz") as y:
        return dict(x),dict(y)


def measure(row,paths,hits):
    route,after = paths["route"],paths["after"]
    truth = row["truth"].astype(int)
    wrong = route != truth
    false = ~wrong & (after!=truth)
    idx = row["index"]+ROWS*truth
    errors = (~hits[route,idx]).sum(-1)
    require(np.array_equal(errors,16*wrong),"Candidate error mismatch")
    duration = row["duration"]
    steps = np.r_[0,duration.cumsum()]
    changes = np.flatnonzero(np.diff(truth,prepend=1))
    # No assumption that a change starts from the other route or that it
    # resolves in four observations. Count through the first correct forecast.
    waiting = np.zeros_like(wrong)
    frames = np.zeros((len(route),len(changes)),int)
    for k,(a,b) in enumerate(zip(changes,np.r_[changes[1:],len(truth)],strict=True)):
        require((~wrong[:,a:b]).any(1).all(),"Visit without any correct choice")
        wait = (~wrong[:,a:b]).argmax(1)
        waiting[:,a:b] = np.arange(b-a)<wait[:,None]
        frames[:,k] = steps[a+wait]-steps[a]
    values = {}
    for j,name in enumerate(NAMES):
        rest = wrong[j] & ~waiting[j]
        result = dict(errors=int(errors[j].sum()),frames=int(duration[wrong[j]].sum()),
                      false=int(false[j].sum()),change=int(waiting[j].sum()),
                      first_frames=int(frames[j].sum()),within100=int((frames[j]<=100).sum()),
                      burst=int((rest & row["noise"]).sum()),clean=int((rest & ~row["noise"]).sum()),
                      stable=int(errors[j,~row["rapid"]].sum()),rapid=int(errors[j,row["rapid"]].sum()))
        if name in ("Provisional","Shuffled"):
            temporary = route[j] != route[0]
            rollback = temporary & (after[j] == route[0]) & (after[0] == route[0])
            result.update(temporary=int(temporary.sum()),helped=int((temporary & ~wrong[j]).sum()),
                          hurt=int((temporary & wrong[j]).sum()),rollback=int(rollback.sum()))
        values[name] = result
    return values,np.array_equal(frames[1],frames[4])


def scores(out):
    with np.load(out/"source.npz") as f:
        hits = f["hits"]
    result = {}
    for condition in CONDITIONS:
        x,y = read(out,condition)
        rows,matched = [],[]
        for i in range(DRAWS):
            item,ok = measure({k:v[i] for k,v in x.items()},{k:v[i] for k,v in y.items()},hits)
            rows.append(item)
            matched.append(ok)
        archive(out/condition/"draws.json",rows,False)

        def values(arm,k):
            return np.array([r[arm][k] for r in rows])

        means = {arm:{k:float(values(arm,k).mean()) for k in rows[0][arm]} for arm in NAMES}
        vs = {arm:{k:paired(values(arm,k)-values("Provisional",k)) for k in ("errors","frames")}
              for arm in NAMES if arm!="Provisional"}
        cross = np.diff(x["truth"].astype(int),axis=1,prepend=1)!=0
        straddle = x["noise"] & np.roll(x["noise"],1,axis=1) & cross
        result[condition] = dict(means=means,vs=vs,all_delays_equal=all(matched),
                                 straddled=int(straddle.sum()),
                                 robust=all(v["mean"]>0 for v in vs["Two"].values()))
        print(condition,"vs Two",vs["Two"]["errors"],"identical delays",all(matched))
    primary = result["fresh"]
    result["advance"] = (primary["all_delays_equal"] and primary["vs"]["Two"]["errors"]["wins"] >= .75*DRAWS
                         and all(primary["vs"][a][k]["mean"]>0 for a in ("Two","Adaptive","Shuffled")
                                 for k in ("errors","frames")))
    archive(out/"summary.json",result,False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    scores(parser.parse_args().out)
