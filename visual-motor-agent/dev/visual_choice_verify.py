"""vm484. Independent CPU reconstruction check, mixed-row selection and endpoint recount."""
import json

import numpy as np
import torch

import boardvision_verify as board
import latent_wm
import shared_vision
import slow_vision_verify as check
import vision_drift_verify as old
from vision_drift import arguments, digest, require
from visual_choice import sources, INPUTS

N = 3144
CUTS = {"A":(0,896),"Discs":(896,1920),"Cursor":(1920,3144)}


def decisions(out,clips):
    order = np.random.default_rng(48401).permutation(N)
    with np.load(out/"observed.npz") as f:
        np.testing.assert_array_equal(clips,f["clips"],strict=True)
        originals,standard = f["original"],f["standard"]
    def cost(prediction):
        # Subtract in int32 to check both signs and all four frames.
        return np.abs(clips.astype(np.int32)-prediction).reshape(N,-1).sum(axis=1)
    a,b = cost(originals),cost(standard)
    active = a>b
    with np.load(out/"routing.npz") as f:
        np.testing.assert_array_equal(order,f["order"],strict=True)
        np.testing.assert_array_equal(a[order],f["original"],strict=True)
        np.testing.assert_array_equal(b[order],f["standard"],strict=True)
        np.testing.assert_array_equal(active[order],f["choice"],strict=True)
        require(f["ties"].item()==(a==b).sum(),"Ties")
    shuffled = np.zeros(N,bool)
    for i,idx in enumerate(order):
        shuffled[idx] = active[order[i-1]]
    selected = dict(Original=np.zeros(N,bool),Standard=np.ones(N,bool),Chosen=active,
                    Shuffled=shuffled,Labeled=np.arange(N)>=1920)
    with np.load(out/"parity.npz") as f:
        for variant,want in (("wide",active[order]),("native",active)):
            values = f[variant+"_original"] > f[variant+"_standard"]
            np.testing.assert_array_equal(values,want)
            np.testing.assert_array_equal(f[variant+"_choice"],want)
    margins = {}
    for world,(lo,hi) in CUTS.items():
        x,y = a[lo:hi],b[lo:hi]
        s = sorted((x-y).tolist())
        n = len(s)
        margins[world] = dict(n=n,ties=s.count(0),original=sum(x.tolist())/(n*16384),
            standard=sum(y.tolist())/(n*16384),min=s[0]/16384,max=s[-1]/16384,
            median=(s[n//2]+s[n//2-1])/32768,nearest=min(map(abs,s))/16384)
    return selected,margins,[originals,standard]


@torch.inference_mode()
def dual(data,out,clips,decoded,probes,selected):
    pair = shared_vision.load("cpu",folder=data/"exp_00222")
    predictor = latent_wm.Model(pair.cfg).predictor.eval()
    vector = torch.load(data/"exp_00241/Run/960000.pt",weights_only=True,map_location="cpu")["weights"]
    parent = data/"exp_00483"
    require(digest(vector.numpy())==json.loads((parent/"config.json").read_text())["predictor_sha256"],
            "Predictor checkpoint")
    torch.nn.utils.vector_to_parameters(vector,predictor.parameters())
    with np.load(parent/"pixels/examples.npz") as f:
        for w,(h,t,_) in probes.items():
            ids = np.arange(4)*(32 if w=="A" else 256)
            np.testing.assert_array_equal(f[w+"_history"],h[ids])
            np.testing.assert_array_equal(f[w+"_future"],t[ids])
    # All displayed inputs plus the same endpoint probes used in vm483.
    a = np.arange(4)*32
    d = 896+np.arange(4)*256
    shown = np.r_[a,d,1920+np.array([792,1152,180,612])]
    audit = np.r_[a,a+799,d,d+255,1920+np.array([0,179,180,539,540,611,612,791,792,1151,1152,1223])]
    cpu_costs = []
    for i,name in enumerate(("Original","Both3000")):
        if i:
            board.weights(data/"exp_00437/Clean","Clean",3000,pair)
        errors,costs = [],[]
        for start in range(0,len(clips),48):
            x = clips[start:start+48]
            z = pair.eye(torch.from_numpy(x).float()/255)
            y = (pair.hand(z)*255).round().clamp(0,255).short().numpy()
            errors.append(np.abs(y-decoded[i][start:start+48]))
            costs.append(np.abs(y-x).sum((1,2,3)))
        delta = np.concatenate(errors)
        chosen = selected == bool(i)
        peak = int(delta[chosen].max(initial=0))
        print(name,"all observed clips, histogram by absolute error",np.bincount(delta.ravel()).tolist(),
              "peak over chosen",peak,"peak over 28 fixed cases",int(delta[audit].max()),
              "peak over displayed",int(delta[shown].max()),flush=True)
        require(peak<=1 and delta[audit].max()<=1 and delta[shown].max()<=1,
                "Chosen or displayed reconstruction disagrees")
        # Keep the failed stricter comparison across *both* candidates visible.
        for w,(lo,hi) in CUTS.items():
            excess = delta[lo:hi]>1
            print(name,w,"unselected over 1 by frame",excess.sum((0,2,3)).tolist(),
                  "on",int(excess.any((1,2,3)).sum()),"inputs",flush=True)
        cpu_costs.append(np.concatenate(costs))
        with np.load(parent/"pixels"/f"Cursor_{name}.npz") as f:
            board.replay(pair,clips[1920:],f["frames"])
        for w,(history,future,_) in probes.items():
            with np.load(parent/"pixels"/f"{w}_{name}.npz") as f:
                gap = check.inspect_pair(pair,predictor,f,history,future,w)
            print(name,w,"forecasts, reconstructions and stills, CPU peak difference",gap,flush=True)
    return cpu_costs[0]>cpu_costs[1]


def verify(out,data):
    sources(data)
    cfg = json.loads((out/"config.json").read_text())
    summary = json.loads((out/"summary.json").read_text())
    require(cfg["inputs"]==INPUTS and cfg["seed"]==48401 and cfg["probes"]==old.SEEDS,"Source manifest")
    cursor = board.samples(data/"exp_00437")
    probes = check.inputs()
    clips = np.concatenate([probes[k][0][:,-4:] for k in ("A","Discs")]+[cursor[0]])
    selected,margins,decoded = decisions(out,clips)
    require(summary["margins"]==margins,"Cost statistics")
    np.testing.assert_array_equal(dual(data,out,clips,decoded,probes,selected["Chosen"]),selected["Chosen"],strict=True)
    print("All mixed, padded, archived and CPU decisions agree.",flush=True)
    rows = summary["arms"]
    p = data/"exp_00483/pixels"
    with np.load(p/"Cursor_Original.npz") as a, np.load(p/"Cursor_Both3000.npz") as b:
        native = a["frames"],b["frames"]
    for key,mask in selected.items():
        row = rows[key]
        require(row["standard"]=={k:int(mask[lo:hi].sum()) for k,(lo,hi) in CUTS.items()},"Pair counts")
        flag = mask[1920:,None,None,None]
        for tag,frames in (("cursor",native),("mixed_cursor",[x[1920:] for x in decoded])):
            board.check_scores(np.where(flag,frames[1],frames[0]),cursor,row[tag])
        c = row["cursor"]
        require(row["sharp"]==(c["exact_clips"]>=1212 and c["edge_mae"]<=10 and c["command_correct"]>=606),
                "Sharpness")
        check.assessment(row,rows["Original"],rows["Standard"])
        check.assessment(dict(row,cursor=row["mixed_cursor"],assessment=row["mixed_assessment"]),
                         rows["Original"],rows["Standard"])
    with np.load(out/"outcomes.npz") as archive:
        for key,mask in selected.items():
            np.testing.assert_array_equal(archive[key],mask,strict=True)
        for w,(_,_,read) in probes.items():
            lo,hi = CUTS[w]
            with np.load(p/f"{w}_Original.npz") as a,np.load(p/f"{w}_Both3000.npz") as b:
                for kind in ("forecast","optical","still"):
                    left,right = a[kind],b[kind]
                    for key,mask in selected.items():
                        # Read selected pixels independently before any aggregation.
                        result = read(np.where(mask[lo:hi,None,None],right,left))
                        if key=="Original":
                            base = result["hit"]
                        require(old.metrics(result,base)==rows[key][w][kind],"Wrong endpoint totals")
                        for signal,v in result.items():
                            np.testing.assert_array_equal(archive[f"{w}_{key}_{kind}_{signal}"],v,strict=True)
                    print(w,kind,"all five arms recounted",flush=True)
    passed = rows["Chosen"]["assessment"]["passed"]
    require(summary["passes"]==passed and summary["selective"]==(passed and not rows["Shuffled"]["assessment"]["passed"]),
            "Interpretation")
    require(rows["Standard"]["sharp"] and rows["Labeled"]["assessment"]["passed"],"Baseline")
    print("All gates, controls and decisions verified.")


if __name__=="__main__":
    verify(*arguments())
