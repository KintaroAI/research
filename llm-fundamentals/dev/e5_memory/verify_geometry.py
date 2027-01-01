"""F620, frozen audit. Do not import the geometry implementation.

Replay three LongMemEval lengths and all three article archives from the
original inputs. Share F444 ordering and F619 frozen forward passes. Check
local spectra by direct SVD, then check both pooled panels from the saved
scatter matrices. Only the article scatter is reconstructed in full.
"""
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
import sys

import numpy as np

from memory_eval import longmemeval, public
from recsa_partition import levels
from .audit import load, log, require, save
from .flat import cache
from .model import digest
from .routing import load_merger
from .verify_octets import merge


PANEL = {"LongMemEval": (500, 500, 62492), "SQuAD": (3, 8439, 384)}
CONTROL = {"raw":"raw", "A":"A", "B":"A", "C":"A", "D0":"D0", "D":"D0"}
CELLS = [(a,d) for a in CONTROL for d in ((0,) if a == "raw" else (1,2,3))]
SCORE = ("offset", "corr", "winner", "sd", "score")
PAIR = ("cosine", "aligned", "shuffled", "slot")


def check(row, expected, where, errors):
    for name, value in expected.items():
        got = row[name]
        if value is None:
            require(got is None, (where,name,got))
        else:
            require(np.isclose(got, value, atol=1e-8, rtol=1e-8),
                    (where,name,got,value))
            errors[name] = max(errors[name], float(abs(got-value)))


def spectral(power, paths):
    total = power.sum()
    if total/paths <= 1e-10:
        return dict(energy=total/paths, rank=None, entropy=None, leading=None)
    positive = power[power>0]/total
    return dict(energy=total/paths, rank=1/np.dot(positive,positive),
                entropy=np.exp(-np.dot(positive,np.log(positive))), leading=positive.max())


def center(x):
    return x-x.mean(axis=0)


def cosines(x, y):
    return (x*y).sum(axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))


def query_metrics(scores, ref):
    """Remove per-query means before measuring the residual squared error."""
    x, y = center(scores.T).T, center(ref.T).T
    total = np.square(scores-ref).sum()
    residual = np.square(x-y).sum()
    common = total-residual
    return dict(common=common/total if total else None, delta_ss=total, shift_ss=common,
                offset=scores.mean()-ref.mean(), corr=cosines(x,y).mean(),
                sd=np.linalg.norm(x,axis=1).mean()/np.sqrt(scores.shape[1]),
                score=scores.mean(), winner=(scores.argmax(1)==ref.argmax(1)).mean())


def check_masks(scores, order, width, gold, expected):
    """Count all groups preceding the target, resolving ties in archive order."""
    priority = order.reshape(-1,width).min(1)
    target = gold//width
    threshold = scores[np.arange(len(gold)),target,None]
    tie = (scores == threshold) & (priority[None,:] < priority[target,None])
    recovered = ((scores>threshold)|tie).sum(1) < 16//width
    require(np.array_equal(recovered,expected), ("F619 direct16",width))


def replay(panel, key, x, q, rows, article_scatter, errors, labels=None):
    order = levels(x,"Group",610,order_only=True)[1]
    ordered = x[order]
    q = q.astype(np.float64)
    # Build the full tree before excluding the incomplete final group.
    a = merge(ordered)
    b = merge(a).astype(np.float32)
    matrices = {"raw":[ordered], "A":[a,b,merge(b).astype(np.float32)]}
    for arm in ("B","C","D0","D"):
        matrices[arm] = load_merger(arm)(ordered)
    count = len(x)//16*2
    seed = 620+int.from_bytes(sha256(key.encode()).digest()[:4],"big")
    offsets = np.random.default_rng(seed).integers(8,size=count)
    by_depth = {}
    for arm, depth in CELLS:
        tag = panel, key, arm, depth
        row = rows[tag]
        length = 8*count >> depth
        vectors = matrices[arm][max(0,depth-1)][:length].astype(np.float64)
        slots = 2 if arm.startswith("D") else 1
        scores = (q@vectors.T).reshape(len(q),-1,slots).max(2)
        for draw in (0,1):
            leaf = np.arange(0,8*count,8) + (offsets+draw*4)%8
            sample = vectors[leaf >> depth]
            centered = center(sample)
            power = np.linalg.svd(centered, compute_uv=False)**2
            check(row["second"] if draw else row, spectral(power,count), (tag,draw), errors)
            if labels is not None:
                name = f"{panel}_{arm}_{depth}_{draw}"
                if name not in article_scatter:
                    article_scatter[name] = np.zeros((768,768))
                article_scatter[name] += centered.T@centered
            if draw == 0:
                by_depth[arm,depth] = sample,scores
                ref, target = by_depth[CONTROL[arm],depth]
                other = center(ref)
                scrambled = np.concatenate(np.split(other,2)[::-1])
                slot = ((vectors[::2]*vectors[1::2]).sum(1).mean() if slots==2 else None)
                check(row, dict(cosine=cosines(sample,ref).mean(),
                      aligned=cosines(centered,other).mean(),
                      shuffled=cosines(centered,scrambled).mean(),slot=slot),tag,errors)
                check(row, query_metrics(scores,target),tag,errors)
        if labels is not None and depth:
            gold, masks = labels
            check_masks(scores, order, slots << depth, np.argsort(order)[gold],
                        masks[arm][:,depth-1])


def articles(work, previous, rows, scatter, errors, hits):
    with np.load(work/"test.npz") as z:
        x,q,pos = z["x"],z["q"],z["pos"]
    require((len(x),len(q)) == (2654,8439), "SQuAD coverage")
    perm = np.random.default_rng(621).permutation(len(x))
    location = np.argsort(perm)[pos]
    with np.load(previous/"transfer.npz") as old:
        masks = {a:old[a+"_direct16"] for a in CONTROL if a!="raw"}
    counts = {}
    for i,ids in enumerate(np.resize(perm,(3,1024))):
        assigned = location//1024 == i
        gold = location[assigned]%1024
        require(np.array_equal(ids[gold],pos[assigned]), ("question mapping",i))
        labels = gold, {a:v[assigned] for a,v in masks.items()}
        require(hits[str(i)]=={a:v.sum(0).tolist() for a,v in labels[1].items()},
                (i,"direct16 counts"))
        counts[str(i)] = (1024,int(assigned.sum()))
        replay("SQuAD",str(i),x[ids],q[assigned],rows,scatter,errors,labels)
    return counts


def histories(short, sources, previous, rows, errors):
    location = "longmemeval/longmemeval_s_cleaned.json"
    require(digest(sources/location)==public.FILES[location],"LongMemEval revision")
    lengths = {r["case"]: (r["n_windows"],1)
               for r in log(previous/"public/visited.jsonl")
               if r["dataset"]=="longmemeval" and r["system"].endswith("/octets.py")}
    # One full group and both singleton layouts. Select by ID, independently of scores.
    selected = [min(k for k,(n,_) in lengths.items() if n%16==m) for m in (0,1,9)]
    bank = cache(str(short))
    seen = set()
    for case in longmemeval.load(sources/location):
        if case.id not in selected:
            continue
        q, = case.queries
        x = np.concatenate([bank.get(r) for r in case.records[:q.at]])
        require((len(x),1)==lengths[case.id],(case.id,"history length"))
        replay("LongMemEval",case.id,x,bank.get(q.text,True),rows,{},errors)
        seen.add(case.id)
    require(seen==set(selected),"missing replay case")
    return lengths, selected


def aggregate(items, controls):
    """Reconstruct all scalars other than the pooled spectrum from individual cases."""
    expected = dict(local_rank=np.median([r["rank"] for r in items]),
                    median_offset=np.median([r["offset"] for r in items]),
                    lower_rank=sum(r["rank"]<c["rank"] for r,c in zip(items,controls)),
                    min_energy=min(r["energy"] for r in items))
    for field in (*SCORE,*PAIR):
        weights = [r["queries" if field in SCORE else "paths"] for r in items]
        values = [r[field] for r in items]
        expected[field] = None if all(v is None for v in values) else np.average(values,weights=weights)
    delta = sum(r["delta_ss"] for r in items)
    expected.update(delta_ss=delta, shift_ss=sum(r["shift_ss"] for r in items))
    expected["common"] = expected["shift_ss"]/delta if delta else None
    return expected


def check_records(rows, inputs, errors):
    expected = set()
    for panel,sizes in inputs.items():
        for key,(n,q) in sizes.items():
            for arm,depth in CELLS:
                tag = panel,key,arm,depth
                expected.add(tag)
                r = rows[tag]
                paths = 2*(n//16)
                require((r["n"],r["queries"],r["paths"])==(n,q,paths), (tag,"counts"))
                for stats in (r,r["second"]):
                    require(0 <= stats["energy"] <= 1.0001, (tag,"energy"))
                    if stats["energy"] <= 1e-10:
                        require(all(stats[k] is None for k in ("leading","rank","entropy")),
                                (tag,"collapsed rank"))
                    else:
                        require(1 <= 1/stats["leading"] <= stats["rank"]+1e-6 and
                                stats["rank"] <= stats["entropy"]+1e-6 <= paths-1+2e-6,
                                (tag,"rank bounds"))
                require(0 <= r["shift_ss"] <= r["delta_ss"]+1e-10, (tag,"shift"))
                # A one-query history exposes the full score decomposition in
                # its mean, variance and correlation. Check all 500 of them.
                control = rows[panel,key,CONTROL[arm],depth]
                total = r["delta_ss"]
                check(r, dict(common=r["shift_ss"]/total if total else None,
                              offset=r["score"]-control["score"]),tag,errors)
                if q==1:
                    nodes = (paths*8 >> depth)//(2 if arm.startswith("D") else 1)
                    residual = (r["sd"]**2+control["sd"]**2
                                -2*r["sd"]*control["sd"]*r["corr"])
                    check(r, dict(shift_ss=nodes*r["offset"]**2,
                                  delta_ss=nodes*(r["offset"]**2+residual)),tag,errors)
                require((r["slot"] is not None)==arm.startswith("D"), (tag,"slots"))
                if depth==3:
                    check(r, r["second"], tag, errors)
    require(rows.keys()==expected,"record coverage")


def verify_pooled(out, rows, inputs, article_scatter, errors):
    panels = load(out/"summary.json")["panels"]
    require(panels.keys()==PANEL.keys(),"panels")
    names = set()
    with np.load(out/"scatter.npz") as moments:
        for panel,results in panels.items():
            counts = tuple(results[k] for k in ("histories","queries","paths"))
            require(counts == PANEL[panel],(panel,"panel counts"))
            reported = {(r["arm"],r["depth"]):r for r in results["rows"]}
            require(len(results["rows"])==len(CELLS) and reported.keys()==set(CELLS),
                    (panel,"summary rows"))
            for arm,depth in CELLS:
                items = [rows[panel,key,arm,depth] for key in inputs[panel]]
                require(sum(r["paths"] for r in items)==counts[2] and
                        sum(r["queries"] for r in items)==counts[1],(panel,arm,depth))
                result = reported[arm,depth]
                controls = [rows[panel,key,CONTROL[arm],depth] for key in inputs[panel]]
                check(result,aggregate(items,controls),(panel,arm,depth),errors)
                ratios = [r["rank"]/c["rank"] for r,c in zip(items,controls)]
                require(np.allclose(np.percentile(ratios,[10,50,90]),result["relative_rank"],
                                    atol=1e-9,rtol=0), (panel,arm,depth,"paired ranks"))
                for draw in (0,1):
                    name = f"{panel}_{arm}_{depth}_{draw}"
                    names.add(name)
                    mat = moments[name]
                    require(mat.shape==(768,768) and mat.dtype==np.float64 and
                            np.allclose(mat,mat.T,rtol=0,atol=1e-9), (name,"symmetry"))
                    if depth==3 and draw:
                        require(np.array_equal(mat,moments[name[:-1]+"0"]),(name,"third merge"))
                    if panel=="SQuAD":
                        difference = np.max(np.abs(mat-article_scatter[name]))
                        require(difference<1e-8,(name,"reconstructed scatter",difference))
                        errors["article_scatter"] = max(errors["article_scatter"],float(difference))
                    # The trace must equal the sum of the centered energies, at both draws.
                    total = sum(r["paths"]*(r["second"] if draw else r)["energy"] for r in items)
                    require(np.isclose(np.trace(mat),total,rtol=1e-9,atol=1e-10),(name,"trace"))
                    vals = np.linalg.eigvalsh(mat)
                    require(vals.min() >= -1e-9, (name,"negative spectrum"))
                    stats = spectral(vals.clip(min=0),counts[2])
                    if total>counts[2]*1e-10:
                        stats["rank"] = np.trace(mat)**2/(mat*mat).sum()
                    check(result["second"] if draw else result,stats,name,errors)
        require(names==set(moments.files), "scatter coverage")
    return len(names)


def run(short,work,sources,out,spec):
    previous = Path(os.environ["ROUTE_MODELS"])
    qualification = load(out/"qualification.json")
    require(digest(spec)==qualification["spec_sha256"], "qualification specification")
    for path,expected in qualification["reference"].items():
        require(digest(previous/path)==expected, ("F619 artifact",path))
    require(digest(work/"manifest.json")==load(previous/"training.json")["manifest"]
            and digest(work/"test.npz")==load(work/"manifest.json")["files"]["test.npz"],
            "SQuAD test revision")
    require(load(short/"meta.json")["files"]==load(previous/"replay.json")["short"],
            "F615 hashes")
    summary = load(out/"summary.json")
    require(summary["artifacts"]=={name:digest(out/name) for name in
                                   ("scatter.npz","records.jsonl")}, "summary inputs")
    require(load(out/"articles.json")==dict(panel=summary["panels"]["SQuAD"],
                                            hits=summary["hits"]), "article summary")
    tails = load(previous/"boundaries.json")["singleton"]["rows"]
    require(len(tails)==64 and tails.keys()==summary["margins"].keys(),"singletons")
    for key,single in tails.items():
        for arm,values in single["top"].items():
            margin = single["score"]-np.array(values["maxima"])
            require(np.allclose(summary["margins"][key][arm],margin,rtol=0,atol=1e-5),
                    (key,arm,"singleton margins"))
    rows = {}
    for row in log(out/"records.jsonl"):
        tag = tuple(row[k] for k in ("panel","key","arm","depth"))
        require(tag not in rows, (tag,"duplicate"))
        rows[tag] = row
    errors = defaultdict(float)
    scatter = {}
    sizes, keys = histories(short,sources,previous,rows,errors)
    inputs = {"LongMemEval":sizes, "SQuAD":articles(work,previous,rows,scatter,errors,
                                                  summary["hits"])}
    check_records(rows,inputs,errors)
    matrices = verify_pooled(out,rows,inputs,scatter,errors)
    checked = dict(records=len(rows),pooled_matrices=matrices,svd_histories=keys,
                   singleton_margins=len(tails)*5*3,
                   articles_reconstructed=inputs["SQuAD"],direct16_masks=8439*5*3,
                   sample_svd_count=(len(keys)+3)*len(CELLS)*2,
                   max_abs_errors=dict(errors),
                   sha256={name:digest(out/name) for name in
                           ("summary.json","records.jsonl","scatter.npz","qualification.json")})
    save(out/"verification.json",checked)
    print("F620 verified",len(rows),"records,",matrices,"pooled matrices,",
          checked["sample_svd_count"],"sample spectra and",checked["direct16_masks"],
          "held-out mask entries")


if __name__=="__main__":
    if len(sys.argv)!=6:
        sys.exit("usage: python -m e5_memory.verify_geometry SHORT WORK SOURCES OUT SPEC")
    run(*map(Path,sys.argv[1:]))
