"""vm484. Apply locked choices to the matched pair outputs from vm483."""
import json

import numpy as np

import boardvision_scores as boards
import slow_vision_score as old
import vision_drift as drift
import vision_drift_score as forecasts
import visual_choice as study
from vision_drift import require

BLOCKS = dict(A=slice(0,896),Discs=slice(896,1920),Cursor=slice(1920,3144))
ARMS = ("Original","Standard","Chosen","Shuffled","Labeled")


def routes(order,selected):
    n = study.N
    np.testing.assert_array_equal(np.sort(order),np.arange(n))
    require(selected.dtype==np.bool_ and selected.shape==(n,), "Not one choice per clip")
    inv = np.argsort(order)
    return dict(Original=np.zeros(n,bool),Standard=np.ones(n,bool),Chosen=selected[inv],
                Shuffled=np.roll(selected,1)[inv],Labeled=np.arange(n)>=1920)


def select(mask,a,b):
    require(mask.dtype==np.bool_ and mask.shape==(len(a),) and a.shape==b.shape
            and a.dtype==b.dtype, "Choice shape")
    rows = a.copy()
    rows[mask] = b[mask]
    return rows


def loaded(out,data):
    study.sources(data)
    cfg = json.loads((out/"config.json").read_text())
    require(cfg["inputs"]==study.INPUTS and cfg["seed"]==study.SEED and cfg["probes"]==list(study.PROBES),
            "Wrong config")
    for name in ("routing","observed"):
        require(cfg[name+"_sha256"]==drift.digest((out/f"{name}.npz").read_bytes()),"Changed "+name)
    with np.load(out/"routing.npz") as f:
        order = f["order"]
        np.testing.assert_array_equal(order,np.random.default_rng(study.SEED).permutation(study.N))
        active = routes(order,f["choice"])
        errors = np.stack((f["original"],f["standard"]),axis=1)[np.argsort(order)]
        np.testing.assert_array_equal(active["Chosen"],errors[:,1]<errors[:,0])
        require(f["ties"].item()==np.count_nonzero(errors[:,0]==errors[:,1]),"Tie count")
    return active,errors


def margins(costs):
    difference = (costs[:,0]-costs[:,1])/16384
    return dict(n=len(costs),ties=int((difference==0).sum()),
                original=float(costs[:,0].mean()/16384),standard=float(costs[:,1].mean()/16384),
                min=float(difference.min()),median=float(np.median(difference)),
                max=float(difference.max()),nearest=float(np.abs(difference).min()))


def sharp(row):
    return row["exact_clips"]*100>=row["clips"]*99 and row["edge_mae"]<=10 and row["command_correct"]*100>=row["lit"]*99


def score(out,data):
    active,errors = loaded(out,data)
    archived = data/"exp_00483"
    reference = json.loads((archived/"summary.json").read_text())["arms"]
    rows = {name:dict(standard={w:int(x[s].sum()) for w,s in BLOCKS.items()}) for name,x in active.items()}
    evidence = {}
    for world,read in zip(("A","Discs"),(forecasts.letters,forecasts.motion),strict=True):
        with np.load(archived/"pixels"/f"{world}_Original.npz") as a, \
             np.load(archived/"pixels"/f"{world}_Both3000.npz") as b:
            for arm in rows:
                rows[arm][world] = {}
            for kind in drift.KINDS:
                left,right = a[kind],b[kind]
                # These are row-independent readouts. Score both arrays, then select
                # by history for all rate, held-frame and reconstruction measures.
                one,two = read(left),read(right)
                for arm,x in active.items():
                    signals = {}
                    for key,value in one.items():
                        grouped = (-1,16) if world=="A" else (-1,2)
                        values = select(x[BLOCKS[world]],value.reshape(grouped),two[key].reshape(grouped))
                        signals[key] = values.reshape(value.shape)
                        evidence[f"{world}_{arm}_{kind}_{key}"] = signals[key]
                    rows[arm][world][kind] = forecasts.metrics(signals,one["hit"])
        print(world,"verified endpoints",flush=True)
    with np.load(data/"exp_00437/samples.npz") as samples:
        fields = [samples[key] for key in ("target","starts","actions","group")]
    with np.load(archived/"pixels/Cursor_Original.npz") as a, np.load(archived/"pixels/Cursor_Both3000.npz") as b:
        left,right = a["frames"],b["frames"]
    with np.load(out/"observed.npz") as observed:
        mleft,mright = observed["original"][1920:],observed["standard"][1920:]
    for arm,x in active.items():
        rows[arm]["cursor"] = boards.score(select(x[1920:],left,right),*fields)
        # Check if the shuffled decision batches themselves repaint boards differently.
        rows[arm]["mixed_cursor"] = boards.score(select(x[1920:],mleft,mright),*fields)
    for arm,prior in zip(("Original","Standard"),study.PAIRS,strict=True):
        for task in ("A","Discs","cursor"):
            require(rows[arm][task]==reference[prior][task],"Changed control "+arm+" "+task)
    for arm,row in rows.items():
        row["assessment"] = old.verdict(rows["Original"],rows["Standard"],row)
        row["sharp"] = sharp(row["cursor"])
        row["mixed_assessment"] = old.verdict(rows["Original"],rows["Standard"],dict(row,cursor=row["mixed_cursor"]))
        require(row["mixed_assessment"]["passed"]==row["assessment"]["passed"]
                and sharp(row["mixed_cursor"])==row["sharp"],"Batch shape changed gate outcome")
        print(arm,row["standard"],"A",row["A"]["forecast"]["hits"],"food",row["Discs"]["forecast"]["hits"],
              "clips",row["cursor"]["exact_clips"],row["assessment"],"sharp",row["sharp"],flush=True)
    require(rows["Standard"]["sharp"] and rows["Standard"]["assessment"]["acquired"]
            and rows["Labeled"]["assessment"]["passed"], "Capability checks failed")
    with (out/"outcomes.npz").open("xb") as f:
        np.savez_compressed(f,**evidence,**active)
    drift.write(out/"summary.json",dict(arms=rows,margins={w:margins(errors[s]) for w,s in BLOCKS.items()},
                passes=rows["Chosen"]["assessment"]["passed"],
                selective=rows["Chosen"]["assessment"]["passed"] and not rows["Shuffled"]["assessment"]["passed"]))


if __name__=="__main__":
    score(*drift.arguments())
