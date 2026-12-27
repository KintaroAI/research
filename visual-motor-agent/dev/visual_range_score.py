"""vm485. Read unchanged raw tasks after all transformed decisions and controls are sealed."""
import json

import numpy as np

import boardvision_scores as boards
import slow_vision_score as old
import vision_drift_score as metrics
import visual_choice_score as gate
import visual_range_audit as audit
from vision_drift import arguments, digest, KINDS, require, write

CONTROLS = dict(Original="Original",Standard="Standard",Raw="Chosen",Labeled="Labeled")


def routes(out,data):
    with np.load(out/"routing.npz") as f:
        paths = gate.routes(f["order"],f["choice"])
        inv = np.argsort(f["order"])
        costs = np.column_stack((f["original"],f["standard"]))[inv]
    with np.load(data/"exp_00484/routing.npz") as f:
        paths["Raw"] = f["choice"][np.argsort(f["order"])]
    return paths,costs


def ranges(clips):
    """Post-lock cue audit. No range or label enters routes()."""
    x = clips.reshape(len(clips),-1)
    mean = x.mean(1)
    sd = x.std(1)
    peak = (x==x.max(1,keepdims=True)).mean(1)
    distinct = np.array([np.count_nonzero(np.bincount(row)) for row in x])
    change = np.abs(np.diff(clips.astype(np.int16),axis=1)).mean((1,2,3))
    return dict(mean=mean,sd=sd,peak_fraction=peak,levels=distinct,step=change)


def cues(out):
    with np.load(out/"observed.npz") as f:
        x = f["clips"]
    features = ranges(x)
    bounds = {}
    for key,values in features.items():
        row = bounds[key] = {w:[float(values[s].min()),float(values[s].max())] for w,s in gate.BLOCKS.items()}
        lo,hi = row["Cursor"]
        row["separate"] = all(hi<row[w][0] or lo>row[w][1] for w in ("A","Discs"))
    counts = {w:dict(constant=int((features["levels"][s]==1).sum()),
                     unique=len({row.tobytes() for row in x[s]})) for w,s in gate.BLOCKS.items()}
    return dict(ranges=bounds,counts=counts)


def match(reference,rows,active,evidence,previous):
    for arm,source in CONTROLS.items():
        np.testing.assert_array_equal(active[arm],previous[source],strict=True)
        row,prior = rows[arm],reference[source]
        require(row["A"]==prior["A"] and row["Discs"]==prior["Discs"] and
                row["cursor"]==prior["mixed_cursor"] and row["standard"]==prior["standard"]
                and row["assessment"]==prior["mixed_assessment"] and row["sharp"]==prior["sharp"],
                "vm484 raw controls changed")
        for key,values in evidence.items():
            if f"_{arm}_" in key:
                np.testing.assert_array_equal(values,previous[key.replace(f"_{arm}_",f"_{source}_")],strict=True)


def tasks(data,active):
    """Use cached per-object vm484 reads, with an independent raw pixel recount in verify."""
    prior = data/"exp_00484"
    raw = data/"exp_00483"
    refs = json.loads((raw/"summary.json").read_text())["arms"]
    reference = json.loads((prior/"summary.json").read_text())["arms"]
    evidence = {}
    rows = {name:dict(standard={w:int(x[s].sum()) for w,s in gate.BLOCKS.items()},pixel_sha256={})
            for name,x in active.items()}
    with np.load(prior/"outcomes.npz") as previous:
        for world in ("A","Discs"):
            for arm in rows:
                rows[arm][world] = {}
            with np.load(raw/"pixels"/f"{world}_Original.npz") as a, \
                 np.load(raw/"pixels"/f"{world}_Both3000.npz") as b:
                for kind in KINDS:
                    source,other = a[kind],b[kind]
                    keys = ("hit","clear") if world=="A" else ("hit","missing","centre","area","poison","poison_missing")
                    pairs = {field:tuple(previous[f"{world}_{tag}_{kind}_{field}"] for tag in ("Original","Standard"))
                             for field in keys}
                    width = 16 if world=="A" else 2
                    for arm,path in active.items():
                        chosen = path[gate.BLOCKS[world]]
                        selected = gate.select(chosen,source,other)
                        rows[arm]["pixel_sha256"][world+"_"+kind] = digest(selected)
                        values = {}
                        for field,(left,right) in pairs.items():
                            signals = gate.select(chosen,left.reshape(-1,width),right.reshape(-1,width))
                            values[field] = signals.reshape(left.shape)
                            evidence[f"{world}_{arm}_{kind}_{field}"] = values[field]
                        rows[arm][world][kind] = metrics.metrics(values,pairs["hit"][0])
        with np.load(data/"exp_00437/samples.npz") as samples:
            fields = [samples[k] for k in ("target","starts","actions","group")]
        with np.load(prior/"observed.npz") as observed:
            images = [observed[k][1920:] for k in ("original","standard")]
        for arm,x in active.items():
            chosen = gate.select(x[1920:],*images)
            row = rows[arm]
            row["cursor"] = boards.score(chosen,*fields)
            row["pixel_sha256"]["Cursor"] = digest(chosen)
            row["assessment"] = old.verdict(refs["Original"],refs["Both3000"],row)
            row["sharp"] = gate.sharp(row["cursor"])
        match(reference,rows,active,evidence,previous)
    return rows,evidence


def score(out,data):
    checks = audit.audit(out,data)
    write(out/"precision.json",checks)
    active,costs = routes(out,data)
    rows,evidence = tasks(data,active)
    margins = {}
    for world,s in gate.BLOCKS.items():
        margin = margins[world] = gate.margins(costs[s])
        margin["flips"] = int((active["Chosen"][s]!=active["Raw"][s]).sum())
    passed = checks["passed"] and rows["Chosen"]["assessment"]["passed"]
    report = dict(arms=rows,margins=margins,passes=passed,precision=checks,diagnostic_only=not checks["passed"],
                  selective=passed and not rows["Shuffled"]["assessment"]["passed"],cues=cues(out))
    with (out/"outcomes.npz").open("xb") as stream:
        np.savez_compressed(stream,**evidence,**active)
    write(out/"summary.json",report)
    print("Reproduced vm484 fixed, raw selector and labeled outcomes.")
    if report["diagnostic_only"]:
        print("PRECISION FAILURE. The following table is diagnostic only.")
    for name,row in rows.items():
        print(name,row["standard"],row["A"]["forecast"]["hits"],row["Discs"]["forecast"]["hits"],
              row["cursor"]["exact_clips"],row["assessment"]["passed"],flush=True)


if __name__=="__main__":
    score(*arguments())
