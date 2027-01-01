"""F620. Frozen, matched paths and complete-level score diagnostics for F619."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from recsa_partition import levels

from .audit import load, log, require, save
from .flat import cache, dot
from .model import digest
from .route_learn import dataset, partition
from .routing import ARMS, load_merger
from .verify_flat import cases
from .verify_route import means, SYSTEMS

RUN = Path(os.environ.get("ROUTE_MODELS", "."))
PIN = {
    "training.json":"94b11df29193aba7cdd8098e5f83ffa327b9df4cf4e77592ad4d9f5b78aa0e50",
    "transfer.npz":"7e5d39c68f6c1848386d258f28667eee6680c77e452fd8edb81d60b8c28078de",
    "boundaries.json":"bd9f6c06405ca21f604bf13d86945d8e3b4c90af2726dd904652c825ba94380e",
    "replay.json":"3c9ab772140e0d4c8c9ca9dbc3d885d776cc796d86b5fa3be44cbedcdbee67a1",
    "public/visited.jsonl":"b4807938bc48e9c53f8479d8bef9c15da8860156f5c93c5203ba540006929777",
}
REFERENCE = dict(raw="raw", A="A", B="A", C="A", D0="D0", D="D0")
LONG, TEST = "LongMemEval", "SQuAD"
LABELS = [("raw", 0)] + [(arm, depth) for arm in ARMS for depth in (1,2,3)]


def spectrum(moment, n):
    """Covariance spectrum from a centered Gram or scatter matrix, divided by n."""
    eig = np.linalg.eigvalsh(moment)/n
    require(np.isfinite(eig).all() and eig.min() > -1e-10, "invalid scatter")
    eig = eig[eig > 0]
    energy = float(eig.sum())
    if energy <= 1e-10:
        return dict(energy=energy, rank=None, entropy=None, leading=None)
    p = eig/energy
    return dict(energy=energy, rank=float(1/(p@p)), entropy=float(np.exp(-p@np.log(p))),
                leading=float(p[-1]))


def centered(x):
    return x - x.mean(0)


def aligned(x, y):
    den = np.linalg.norm(x, axis=1)*np.linalg.norm(y, axis=1)
    require((den > 1e-12).all(), "undefined alignment")
    return float((np.einsum("ij,ij->i", x,y)/den).mean())


def scores(q, v, slots):
    s = np.einsum("ik,jk->ij", q, v, dtype=np.float64)
    return s.reshape(len(q), -1, slots).max(2) if slots == 2 else s


def shift(s, base):
    """Orthogonal decomposition of each query's change over complete nodes."""
    delta = s-base
    delta_ss = float(np.square(delta).sum())
    offsets = delta.mean(1)
    shift_ss = float(np.square(offsets).sum()*s.shape[1])
    return dict(score=float(s.mean()), sd=float(s.std(1).mean()), offset=float(offsets.mean()),
                shift_ss=shift_ss, delta_ss=delta_ss, common=shift_ss/delta_ss if delta_ss else None,
                corr=aligned(centered(s.T).T, centered(base.T).T),
                winner=float((s.argmax(1)==base.argmax(1)).mean()))


def fixtures():
    unit = np.r_[np.eye(8),-np.eye(8)]
    def check(x):
        z = centered(x)
        return spectrum(z@z.T, len(z))
    flat = check(np.tile(unit[0],(16,1)))
    line = check(unit[[0,8]*8])
    iso = check(unit)
    rng = np.random.default_rng(620)
    rot = unit @ np.linalg.qr(rng.normal(size=(8,8)))[0]
    other = check(rot)
    score = unit[:4]@unit.T
    off = shift(score-0.6,score)
    z = centered(rng.normal(size=(24,16)))
    r = spectrum(z@z.T,len(z))
    sv = np.linalg.svd(z,compute_uv=False)
    return {"constant":flat["rank"] is None and flat["energy"] == 0,
            "rank one":abs(line["rank"]-1) < 1e-10,
            "isotropic":abs(iso["rank"]-8)<1e-10 and abs(iso["entropy"]-8)<1e-10,
            "rotation":abs(iso["rank"]-other["rank"])<1e-10 and aligned(unit,rot)<0.9,
            "offset":off["winner"]==1 and abs(off["common"]-1)<1.e-10 and
                     abs(off["offset"]+.6)<1e-10 and abs(off["corr"]-1)<1e-10,
            "SVD":abs(r["rank"]-np.square(sv@sv)/(sv**4).sum())<1.e-9}


def paths(key, n):
    # Discard a whole incomplete 16 to avoid partial attention in either D slot.
    count = n//16*2
    rng = np.random.default_rng(620+int(sha256(key.encode()).hexdigest()[:8],16))
    offsets = rng.integers(0,8,count)
    return [8*np.arange(count)+(offsets+j)%8 for j in (0,4)]


def inputs(short, work):
    for f,h in PIN.items():
        require(digest(RUN/f)==h, f)
    info = load(RUN/"training.json")
    require(info["manifest"]==digest(work/"manifest.json"), "training manifest")
    x, q, pos = dataset(work, "test")
    require((len(x),len(q))==(2654,8439), "held-out split")
    bank = cache(str(short))
    meta = load(short/"meta.json")
    require(meta["files"]==load(RUN/"replay.json")["short"] and
            (meta["width"],meta["overlap"])==(120,8), "F615 window format")
    sizes = {r["case"]:r["n_windows"] for r in log(RUN/"public/visited.jsonl")
             if r["system"]==SYSTEMS["A"] and r["dataset"]=="longmemeval"}
    tails = load(RUN/"boundaries.json")["singleton"]["rows"]
    require(len(sizes)==500 and set(tails)=={k for k,n in sizes.items() if n%8==1}
            and len(tails)==64 and sum(n//16*2 for n in sizes.values())==62492, "open counts")
    return bank, sizes, tails, (x,q,pos), dict(A=means, **{a:load_merger(a) for a in ARMS[1:]})


def histories(sources, bank, sizes, wanted=None):
    seen = set()
    for ds, _, case in cases("public", sources):
        k = case.id
        if ds != "longmemeval" or (wanted is not None and k not in wanted):
            continue
        cue, = case.queries
        raw = np.concatenate([bank.get(t) for t in case.records[:cue.at]])
        require(k not in seen and len(raw)==sizes[k], ("history",k))
        seen.add(k)
        order = levels(raw, "Group", 610, order_only=True)[1]
        yield k, raw[order], bank.get(cue.text,True), order
    require(seen==(sizes.keys() if wanted is None else wanted), "history IDs")


def archives(test):
    x,q,pos = test
    raw = np.random.default_rng(621).permutation(len(x))
    for i,a in enumerate(partition(x,pos,np.random.default_rng(621))):
        rev = np.full(len(x),-1)
        rev[np.take(raw, np.arange(i*1024,(i+1)*1024), mode="wrap")] = np.arange(1024)
        order = rev[a.ids]
        require(np.array_equal(np.sort(order),np.arange(1024)), "archive order")
        yield str(i), x[a.ids], q[a.rows], order, a.rows, a.pos


def encode(x, models):
    state = {("raw",0):x}
    for a,m in models.items():
        for j,v in enumerate(m(x),1):
            state[a,j] = v
            if a=="D0":
                require(np.allclose(v,state["A",j],rtol=0,atol=1.e-5), "D0")
    for (a,j),v in state.items():
        require(v.shape==((len(x)+2**j-1)//2**j,768) and
                np.all(abs(np.linalg.norm(v,axis=1)-1)<1e-5), (a,j,"non-unit"))
    require(list(state)==LABELS, "stack")
    return state


def masks(state, q, order, gold, rows, saved):
    counts = {}
    for a in ARMS:
        hits = []
        slots = 2 if a.startswith("D") else 1
        for depth in (1,2,3):
            width = (2**depth)*slots
            priority = order.reshape(-1,width).min(1).argsort()
            s = scores(q,state[a,depth],slots)
            keep = np.argsort(-s[:,priority],axis=1,kind="stable")[:,:16//width]
            found = (priority[keep]==(gold//width)[:,None]).any(1)
            require(np.array_equal(found,saved[a+"_direct16"][rows,depth-1]),(a,depth,"masks"))
            hits.append(int(found.sum()))
        counts[a] = hits
    return counts


def boundary(state, q, order, expected):
    cue, = q
    raw = dot(state["raw",0],cue)
    rank = 1+int(((raw>raw[-1])|((raw==raw[-1])&(order<order[-1]))).sum())
    require(rank==expected["rank"] and abs(raw[-1]-expected["score"])<1e-7, "raw placement")
    result = {}
    for a in ARMS:
        margin = []
        for j in (1,2,3):
            s = dot(state[a,j],cue)
            diff = float(s[-1]-s[:-1].max())
            require(s[-1]==raw[-1] and
                    abs(s[:-1].max()-expected["top"][a]["maxima"][j-1]) < 1e-5 and
                    (diff>0)==(a in ("C","D")), (a,j,"singleton placement"))
            margin.append(diff)
        result[a] = margin
    return result


def preflight(short, work, sources, out, spec):
    bank, sizes, tails, test, models = inputs(short,work)
    checks = []
    def add(metric,group,count,passed=True):
        require(passed,(metric,group))
        checks.append(dict(metric=metric,group=group,count=count,value=1))
    for name,n in [("checkpoints",3),("short cache",3),("open histories",len(sizes)),
                   ("held-out questions",len(test[1])),("unmerged",len(tails))]:
        add("pinned",name,n)
    for k,v in fixtures().items():
        add("identified",k,1,v)
    keys = sorted(tails,key=lambda k:tails[k]["rank"])
    chosen = {keys[0],keys[-1]}
    for k,x,q,order in histories(sources,bank,sizes,chosen):
        boundary(encode(x,models),q,order,tails[k])
    _,x,q,order,rows,gold = next(archives(test))
    with np.load(RUN/"transfer.npz") as saved:
        masks(encode(x,models),q[:128],order,gold[:128],rows[:128],saved)
    for a in ARMS:
        add("direct masks",a,128)
        add("unmerged score",a,len(chosen))
    out.mkdir(exist_ok=True,parents=True)
    require(not (out/"qualification.json").exists(), "choose a fresh destination")
    save(out/"qualification.json",dict(spec_sha256=digest(spec),observations=checks,
                                     extremes=sorted(chosen),reference=PIN))
    print(len(checks),"F620 controls passed")


def analyze(panel, key, state, q, pool):
    """Compare the same paths at every depth. Score every complete node."""
    n = len(state["raw",0])
    samples = paths(key,n)
    count = len(samples[0])
    precalc = {}
    for (arm,depth),v in state.items():
        width = 2**depth
        full = v[:8*count//width].astype(np.float64)
        slots = 2 if arm.startswith("D") else 1
        s = scores(q,full,slots)
        pair = float((full[::2]*full[1::2]).sum(1).mean()) if slots==2 else None
        values = []
        for draw,leaf in enumerate(samples):
            stamp = f"{panel}_{arm}_{depth}_{draw}"
            if depth==3 and draw:
                # Both samples reduce to precisely the same ancestors at depth three.
                require(np.array_equal(leaf//width,samples[0]//width),"top identities")
                pool[stamp] = pool[stamp[:-1]+"0"]
                values.append(values[0])
                continue
            x = full[leaf//width]
            z = centered(x)
            values.append(spectrum(z@z.T,count))
            pool[stamp] += z.T@z
            if draw==0:
                precalc[arm,depth] = x,z,s
        x,z,s = precalc[arm,depth]
        ref,center,base = precalc[REFERENCE[arm],depth]
        yield dict(panel=panel,key=key,n=n,paths=count,queries=len(q),arm=arm,depth=depth,
                   **values[0], second=values[1],slot=pair,cosine=aligned(x,ref),
                   aligned=aligned(z,center),shuffled=aligned(z,np.roll(center,count//2,axis=0)),
                   **shift(s,base))


def aggregate(panel, records, pool):
    rows = []
    for a,j in LABELS:
        group = [r for r in records if (r["arm"],r["depth"])==(a,j)]
        ref = [r for r in records if (r["arm"],r["depth"])==(REFERENCE[a],j)]
        total = sum(r["paths"] for r in group)
        queries = sum(r["queries"] for r in group)
        def avg(name,weight):
            return float(np.average([r[name] for r in group],weights=[r[weight] for r in group]))
        first, second = [spectrum(pool[f"{panel}_{a}_{j}_{draw}"],total) for draw in (0,1)]
        delta = sum(r["delta_ss"] for r in group)
        common = sum(r["shift_ss"] for r in group)
        ratio = np.array([g["rank"]/b["rank"] for g,b in zip(group,ref)])
        rows.append(dict(arm=a,depth=j,**first,second=second,
                         local_rank=float(np.median([r["rank"] for r in group])),
                         lower_rank=int((ratio<1).sum()),
                         relative_rank=np.quantile(ratio,[.1,.5,.9]).tolist(),
                         min_energy=min(r["energy"] for r in group),
                         median_offset=float(np.median([r["offset"] for r in group])),
                         **{k:avg(k,"paths") for k in ("cosine","aligned","shuffled")},
                         slot=avg("slot","paths") if a.startswith("D") else None,
                         **{k:avg(k,"queries") for k in ("offset","corr","winner","sd","score")},
                         common=common/delta if delta else None,shift_ss=common,delta_ss=delta))
    require((queries,len(group),total)==((500,500,62492) if panel==LONG else (8439,3,384)),
            (panel,"panel coverage"))
    return dict(queries=queries,histories=len(group),paths=total,rows=rows)


def qualified(out,spec):
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0,str(repo))
    from research_lab.preflight import Requirement, assess
    req, actual = load(spec),load(out/"qualification.json")
    require(actual["spec_sha256"]==digest(spec) and req["plan_sha256"]==digest(repo/req["plan"])
            and actual["reference"]==PIN, "changed plan, controls or weights")
    tests = [Requirement(**v) for k in ("input","measurement","control") for v in req[k]]
    obs = {(r["metric"],r["group"]):(r["value"],r["count"]) for r in actual["observations"]}
    require(len(tests)==len(obs)==len(actual["observations"]) and
            assess(req["claim"],tests,obs)["passed"],"failed gates")


def measure(short, work, sources, out, spec):
    qualified(out,spec)
    bank, sizes, tails, test, models = inputs(short,work)
    pool = defaultdict(lambda:np.zeros((768,768),dtype=np.float64))
    panels, margins, hits = {},{},{}
    with (out/"records.jsonl").open("x") as stream:
        def record(panel,key,state,q):
            for r in analyze(panel,key,state,q,pool):
                records.append(r)
                print(json.dumps(r,allow_nan=False,separators=(",",":")),file=stream)
        records = []
        with np.load(RUN/"transfer.npz") as saved:
            for k,x,q,order,rows,gold in archives(test):
                state = encode(x,models)
                hits[k] = masks(state,q,order,gold,rows,saved)
                record(TEST,k,state,q)
                print(TEST,k,len(q),"queries, matched all masks",flush=True)
        panels[TEST] = aggregate(TEST,records,pool)
        save(out/"articles.json",dict(panel=panels[TEST],hits=hits))
        records = []
        for i,(k,x,q,order) in enumerate(histories(sources,bank,sizes),1):
            state = encode(x,models)
            if k in tails:
                margins[k] = boundary(state,q,order,tails[k])
            record(LONG,k,state,q)
            if i%50==0:
                stream.flush()
                print(LONG,i,"histories,",len(margins),"singleton checks",flush=True)
        require(margins.keys()==tails.keys(),"singleton coverage")
        panels[LONG] = aggregate(LONG,records,pool)
    np.savez(out/"scatter.npz",**pool)
    save(out/"summary.json",dict(panels=panels,hits=hits,margins=margins,
                               artifacts={f:digest(out/f) for f in ("scatter.npz","records.jsonl")}))
    print("Matched all held-out questions and all singleton scores.")


def main():
    if len(sys.argv)!=7 or sys.argv[1] not in ("check","measure"):
        sys.exit("usage: geometry check|measure SHORT WORK SOURCES OUT SPEC")
    action = preflight if sys.argv[1]=="check" else measure
    action(*map(Path,sys.argv[2:]))


if __name__=="__main__":
    main()
