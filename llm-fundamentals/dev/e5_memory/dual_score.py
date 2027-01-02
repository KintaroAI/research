"""F632 independent placements with common canonical targets and common articles."""
from pathlib import Path
import sys
import numpy as np

from .audit import load, log, require, save
from .dual import METHODS, SINGLE, ARMS, SIZES
from .dual_placement import orders
from .graph_gate import GROUPS, available, examples, reference
from .graph_score import paired, distribution, evaluate
from .model import digest


def cases(panel):
    return {g:[i for i,p in enumerate(panel) if p["group"]==g] for g in GROUPS} | {
        "first":list(examples(panel).values())}


def pair(a,b):
    return dict(both=int((a&b).sum()),lost=int((a&~b).sum()),gained=int((~a&b).sum()),
                neither=int((~a&~b).sum()))


def recovery(panel,keys,rows,ref,n,roots):
    ranks = dict(Flat=[ref[n,i]["Flat"]["ranking"] for i in keys])
    for a in METHODS:
        ranks[a] = [rows[i][a]["ranking"] for i in keys]
    metrics,ok = evaluate(panel,keys,ranks)
    exact = ok["Flat"]
    if all(len(panel[i]["support"])==1 for i in keys):
        # Only for single targets. Pending leaf roots bypass all branch decisions.
        targets = [panel[i]["support"][0] for i in keys]
        for a in METHODS:
            visible = np.array([t in rows[i][a]["leaves"] for t,i in zip(targets,keys)])
            direct = np.array([t in roots[a] for t in targets])
            require(np.array_equal(visible&exact,ok[a]&exact) and np.all(~direct|visible),
                    "missing accessible exact target")
            metrics[a]["direct"] = int((direct&exact).sum())
            metrics[a]["via_parent"] = int((visible&exact&~direct).sum())
        require(np.array_equal((ok["Time"]|ok["Near"])&exact,ok["Dual"]&exact),
                "dual exact coverage")
        interval = paired(panel,keys)
        for a in METHODS:
            metrics[a]["retention"] = interval(ok[a],exact)
            metrics[a]["dual_delta"] = interval(ok["Dual"].astype(int)-ok[a],exact)
            metrics[a]["to_dual"] = pair(ok[a][exact],ok["Dual"][exact])
    return metrics,ok


def costs(rows,version):
    c = {}
    for name in METHODS:
        entries = [r[name] for r in rows]
        paths = ARMS if name=="Dual" else [name.removeprefix("Wide")]
        roots = sum(len(u) for a in paths for u in version["roots"][a])
        reads = entries[0]["reads"]
        gross = entries[0]["counts"][0]
        unique = np.array([len(z["leaves"]) for z in entries])
        require(all(z["counts"]==entries[0]["counts"] and z["reads"]==reads==sum(z["counts"])
                    and z["ns"]>0 for z in entries),"inconsistent costs")
        c[name] = dict(reads=reads,child_pointers=reads-roots,leaves=gross,
                       unique_mean=float(unique.mean()),duplicate_mean=float(gross-unique.mean()),
                       ns=distribution([z["ns"] for z in entries]),
                       build=sum(version["bills"][a]["comparisons"] for a in paths),
                       bytes=sum(version["bills"][a]["bytes"] for a in paths))
    c["Dual"]["fusion_ns"] = distribution([r["Dual"]["fusion_ns"] for r in rows])
    c["Dual"]["shared_leaves_bytes"] = c["Dual"]["bytes"]-version["n"]*(4*768+32)
    return c


def stability(panel,keys,placement,flags):
    base = flags["original"]["Flat"]
    ids = np.array(keys)[base]
    positions = np.argsort(placement["shuffle"])
    early = np.array([positions[panel[i]["support"][0]]<len(positions)//2 for i in ids])
    result = {}
    interval = paired(panel,ids)
    for a in METHODS:
        rows = {k:flags[k][a][base] for k in flags}
        s = {k:pair(rows["original"],rows[k]) for k in ("last","shuffle","half")}
        earlier = np.where(early,rows["shuffle"],rows["half"])
        later = np.where(early,rows["half"],rows["shuffle"])
        stacked = np.stack(list(rows.values()))
        s.update(every=int(stacked.all(0).sum()),ever=int(stacked.any(0).sum()),
                 early_to_late=pair(earlier,later),
                 late_delta=interval(later.astype(int)-earlier),
                 shuffle_delta=interval(rows["shuffle"].astype(int)-rows["original"]))
        result[a] = s
    return result


def score(prior,out):
    panel = load(prior/"panel.json")
    ref = reference(prior)
    verified = load(out/"replay.json")
    placements = orders()
    groups = cases(panel)
    endpoints = {g:{} for g in ("old","first","newer")}
    tables = {}
    for name,order in placements.items():
        folder = out/name
        require(all(digest(folder/f)==h for f,h in verified[name]["files"].items()),"drift")
        versions = load(folder/"versions.json")
        stream = log(folder/"results.jsonl")
        tables[name] = {}
        for key,v in versions.items():
            n = int(key)
            rows = [next(stream) for _ in range(available(n))]
            require(all((r["n"],r["i"])==(n,i) for i,r in enumerate(rows)),"replay keys")
            roots = {a:set(order[v["roots"][a.removeprefix("Wide")][0]]) for a in SINGLE}
            roots["Dual"] = roots["Time"]|roots["Near"]
            table = dict(cost=costs(rows,v))
            for g,keys in groups.items():
                if n!=SIZES[-1] and g in ("first","newer"):
                    continue
                table[g],ok = recovery(panel,keys,rows,ref,n,roots)
                if n==SIZES[-1] and g in endpoints:
                    endpoints[g][name] = ok
            tables[name][key] = table
            print(name,n,"kept",*[f'{a}={table["old"][a]["kept"]}' for a in METHODS],flush=True)
        require(next(stream,None) is None,"unmatched rows")
    old = {k:v[str(SIZES[-1])]["old"] for k,v in tables.items()}
    primary = old["original"]
    require([primary[a]["kept"] for a in ("Flat","Time","Near","Dual")]==[580,267,199,381],
            "original coverage")
    wide = ("WideTime","WideNear")
    passed = all(primary[a]["dual_delta"]["ci95"][0]>0 for a in wide)
    robust = passed and all(t["Dual"]["kept"]>=t[a]["kept"] for t in old.values() for a in wide)
    decision = dict(primary=passed,robust=robust,access=primary["Dual"]["kept"]>=522)
    stable = {g:stability(panel,groups[g],placements,f) for g,f in endpoints.items()}
    save(out/"summary.json",dict(decision=decision,orders=tables,stability=stable,
                                draws=20000,seed=624))
    print(decision)


if __name__=="__main__":
    score(*map(Path,sys.argv[1:]))
