"""F633. Evaluate permissions after sealing them. Count all first searches and paid retries."""
from pathlib import Path
import sys
import numpy as np

from .audit import load, require, save
from .campaign import verify
from .graph_gate import GROUPS, reference
from .graph_score import paired
from .growth import SIZES
from .model import digest
from .second import POLICIES, SCHEDULES, orders
from .second_gate import signed, traces


def extremes(k):
    return dict(mean=float(k.mean()),lo=float(k.min()),hi=float(k.max()))


def hits(panel,keys,rows):
    support = [set(panel[i]["support"]) for i in keys]
    results = [set(rows[i]["ranking"]) for i in keys]
    return (np.array([s<=r for s,r in zip(support,results)],dtype=np.int64),
            np.array([bool(s&r) for s,r in zip(support,results)],dtype=np.int64))


def group(panel,keys,rows,a,seq,options,flat):
    exact = hits(panel,keys,flat)[0]
    solo,partial = hits(panel,keys,[r[a] for r in rows])
    dual,union = hits(panel,keys,[r["Dual"] for r in rows])
    extra = dual-solo
    cond = exact*extra
    available = np.zeros(len(rows),dtype=int)
    available[keys] = cond
    # Per-group upper bound allows perfect knowledge of both requests and the
    # eligibility labels. A different oracle would serve each group.
    best = available[seq].reshape(SCHEDULES,-1,2).max(2).sum(1)
    base = int(solo@exact)
    result = dict(queries=len(keys),flat=int(exact.sum()),opportunities=int(cond.sum()),
                  oracle=extremes(base+best))
    is_old = panel[keys[0]]["group"]=="old"
    if is_old:
        interval = paired(panel,keys)
    for method,mask in options.items():
        use = mask[:,keys]
        prob = use.mean(0)
        complete = solo+extra*prob
        successes = use@cond+base
        additional = int(cond.sum())
        spent = float(prob.sum())
        gained = float(prob@(extra>0))
        lost = float(prob@(extra<0))
        entry = dict(kept=float(successes.mean()),spread=extremes(successes),
                     all=float(complete.sum()),any=float((partial+prob*(union-partial)).sum()),
                     visits=spent,improved=gained,worse=lost,same=spent-gained-lost,
                     recovered=float((successes.mean()-base)/additional) if additional else None)
        if is_old:
            entry["vs_expected"] = interval(extra*(prob-.5),exact)
            entry["vs_coin"] = interval(extra*(prob-options["Coin"][:,keys].mean(0)),exact)
            entry["vs_first"] = interval(extra*(prob-options["First"][:,keys].mean(0)),exact)
            entry["vs_expected_all"] = interval(extra*(prob-.5))
        result[method] = entry
    return result


def score(prior,trace,out,spec):
    require(verify(out,spec)["trace"]==signed(trace),"drift")
    panel = load(prior/"panel.json")
    ref = reference(prior)
    p = out/"permissions.npz"
    require(load(out/"selection.json")["sha256"]==digest(p),"changed permissions")
    reports = {}
    with np.load(p,allow_pickle=False) as stored:
        for name,n,rows in traces(trace):
            by_size = reports.setdefault(name,{})
            size = by_size[str(n)] = {}
            m = len(rows)
            seq,_ = orders(m)
            flat = [ref[n,i]["Flat"] for i in range(m)]
            for a in ("Time","Near"):
                short = rows[0][a]["reads"]
                require(all(r[a]["reads"]==short and r["Dual"]["reads"]==2*short for r in rows),
                        "unmatched costs")
                data = size[a] = dict(work=short*3*m//2,solo=short*m,dual=short*2*m,extra=m//2)
                options = {}
                for mode in POLICIES:
                    use = stored[f"{name}_{n}_{a}_{mode}"]
                    require(use.shape==seq.shape and use.dtype==np.bool_ and
                            (np.take_along_axis(use,seq,axis=1).reshape(-1,2).sum(1)==1).all(),
                            "unbalanced")
                    options[mode] = use.astype(float)
                options.update(Expected=np.full((1,m),.5),Never=np.zeros((1,m)),Always=np.ones((1,m)))
                for g in GROUPS:
                    ids = [i for i in range(m) if panel[i]["group"]==g]
                    if ids:
                        data[g] = group(panel,ids,rows,a,seq,options,flat)
                for method in options:
                    expected = (m if method=="Always" else 0 if method=="Never" else m/2)
                    require(sum(data[g][method]["visits"] for g in GROUPS if g in data)==expected,
                            "group totals")
                old = data["old"]
                print(name,n,a,*[f'{u} {old[u]["kept"]:.2f}'
                                    for u in ("Never","Expected","Low","Small","Always")])
    test = {k:v[str(SIZES[-1])]["Time"]["old"] for k,v in reports.items()}
    low = test["original"]["Low"]
    passed = low["vs_expected"]["ci95"][0]>0 and low["recovered"]>=.60
    robust = passed and all(t["Low"]["vs_expected"]["point"]>0 for t in test.values())
    decision = dict(primary=passed,robust=robust)
    save(out/"summary.json",dict(orders=reports,decision=decision,schedules=SCHEDULES,
                                seeds=dict(order=633,coin=634,articles=624),draws=20000))
    print(decision)


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
