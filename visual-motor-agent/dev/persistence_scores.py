"""Task 00292. Score calibrated policy choices before any feedback is observed."""
import argparse
from pathlib import Path

import numpy as np

from draws_stats import paired
from folio_eval import archive
from persistence_data import PERIOD,ROWS
from persistence_run import POLICIES
from priming_audit import require


def measure(row,paths,source,policies=POLICIES):
    truth,rapid,duration = (row[k] for k in ("truth","rapid","duration"))
    route,after,short = (paths[k] for k in ("route","after","short"))
    wrong = route != truth
    false = ~wrong & (after != truth)
    idx = row["index"]+ROWS*truth.astype(int)
    hits = source["hits"][route,idx]
    errors = (~hits).sum(-1)
    require(np.array_equal(errors,16*wrong),"Unexpected costs at the recorded paths")
    change = np.flatnonzero(np.diff(truth.astype(int),prepend=1))
    onset = np.zeros(len(truth),bool)
    onset[change] = True
    first = change[:,None]+np.arange(5)
    require(not wrong[:,first[:,4]].any(),"Unresolved change")
    latency = (~wrong[:,first]).argmax(-1)
    delay = (duration[first]*(np.arange(5) < latency[...,None])).sum(-1)
    streak = np.zeros(len(truth),bool)
    streak[first[:,:4]] = True
    results = {}
    for period,mask in (("all",np.ones_like(rapid)),("stable",~rapid),("rapid",rapid)):
        use = mask[change]
        require(use.any(),"No change to score")
        early = mask & (np.arange(len(truth))%PERIOD < 128)
        later = mask & ~early
        block = {}
        for j,policy in enumerate(policies):
            bad = wrong[j] & mask
            block[policy] = dict(errors=int(errors[j,mask].sum()),wrong=int(bad.sum()),
                                 frames=int(duration[bad].sum()),false=int(false[j,mask].sum()),
                                 delay=float(delay[j,use].mean()),within100=int((delay[j,use] <= 100).sum()),
                                 change=int((bad & streak).sum()),recovery=int((bad & ~streak).sum()),
                                 allow=float(short[j,mask].mean()),at_change=float(short[j,mask & onset].mean()),
                                 early_errors=int(errors[j,early].sum()),late_errors=int(errors[j,later].sum()))
        results[period] = block
    return results


def summarize(rows,policies=POLICIES,adaptive="Adaptive",fixed=POLICIES[:6]):
    def values(arm,field,period="all"):
        return np.array([r[period][arm][field] for r in rows])
    means = {period:{a:{k:float(values(a,k,period).mean()) for k in group[a]} for a in policies}
             for period,group in rows[0].items()}
    best = min(fixed,key=lambda a:means["all"][a]["errors"])
    checks = {a:{k:paired(values(a,k)-values(adaptive,k)) for k in ("errors","frames")}
              for a in policies if a != adaptive}
    diff = values(best,"errors")-values(adaptive,"errors")
    ref = values(best,"errors")-values("Informed","errors")
    rate = float(diff.mean()/ref.mean()) if ref.mean() > 0 else None
    advance = (all(checks[a][m]["mean"] > 0 for a in (*fixed,"Shuffled") for m in ("errors","frames"))
               and (diff>0).mean() >= .75)
    return dict(n=len(rows),means=means,best_fixed=best,vs=checks,share=rate,advance=bool(advance))


def report(out,policies=POLICIES,adaptive="Adaptive",fixed=POLICIES[:6]):
    with np.load(out/"stream.npz") as f, np.load(out/"paths.npz") as g, np.load(out/"source.npz") as h:
        stimulus,history,source = dict(f),dict(g),dict(h)
    rows = []
    for i in range(len(history["route"])):
        row = {k:v[i] for k,v in stimulus.items()}
        result = measure(row,{k:v[i] for k,v in history.items()},source,policies)
        rows.append(result)
    archive(out/"draws.json",rows,False)
    report = {k:summarize(sub,policies,adaptive,fixed) for k,sub in (
        ("all",rows),("stable_first",rows[::2]),("rapid_first",rows[1::2]))}
    archive(out/"summary.json",report,False)
    for name,d in report.items():
        print(name,d["best_fixed"],d["vs"][d["best_fixed"]]["errors"],"advance",d["advance"])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    report(p.parse_args().out)
