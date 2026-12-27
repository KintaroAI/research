"""Independent F00087 CPU checks of data, certification windows and decisions."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from smaller_shifts_inputs import replay, require


CONTROLS = ["H","ae"]
SHIFTS = ["io","nt","bp","mw","ck","qz"]
ORDERS = ["SG","GS"]
CHECKS = ["old-S","old-G","end-S","end-G"]


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def read(folder):
    return json.loads((folder/"summary.json").read_text())


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def equal(left,right):
    if isinstance(left,torch.Tensor):
        require(torch.equal(left,right),"Parity tensor mismatch")
    elif isinstance(left,dict):
        require(set(left)==set(right),"Different keys")
        for k in left:
            equal(left[k],right[k])
    elif isinstance(left,(list,tuple)):
        for a,b in zip(left,right,strict=True):
            equal(a,b)
    else:
        require(left==right,"Scalar parity mismatch")


def states(path,final):
    model = load(path)
    for checkpoint,h,count in zip(model,final["hashes"],final["steps"],strict=True):
        digest=sha256()
        for k,x in checkpoint["model"].items():
            require(torch.isfinite(x).all(),"Nonfinite model")
            digest.update(k.encode())
            digest.update(x.contiguous().numpy().tobytes())
        require(h==digest.hexdigest() and checkpoint["step"]==count,"Wrong model or count")
        opt=checkpoint["opt"]
        require(opt["state"] and all(int(s["step"])==count for s in opt["state"].values()),"Moment clocks")
        require(all(torch.isfinite(v).all() for s in opt["state"].values() for v in s.values()
                    if isinstance(v,torch.Tensor)),"Optimizer nonfinite")
    return model


def scores(folder, order):
    with np.load(folder/(order+"-winner.npz"), allow_pickle=False) as z:
        x={k:z[k] for k in z.files}
    require(set(x)=={"live","saved","routed","best","choice"},"Wrong arrays")
    require(all(v.shape==(512,) and np.isfinite(v).all() for v in x.values()),"Missing or invalid scores")
    winner=np.argmin([x["live"],x["saved"]],axis=0)
    np.testing.assert_array_equal(x["choice"],winner)
    np.testing.assert_array_equal(x["best"],winner)
    return x


def alarm(history,trace,record):
    branch=np.stack([trace["live"],trace["saved"]],axis=1)
    losses=branch[np.arange(512),trace["choice"]]
    values=np.r_[history,losses]
    windows=np.lib.stride_tricks.sliding_window_view(values,132)
    past=windows[:,:128]
    margin=windows[:,-4:].mean(axis=1)-past.mean(axis=1)-np.maximum(.1,3*np.std(past,axis=1))
    positive=margin>0
    # Distance since the most recent reset in the entire trajectory.
    ix=np.arange(len(positive))
    counts=ix-np.maximum.accumulate(np.where(positive,-1,ix))
    require(np.max(counts[:-512])<4,"Prefix fired")
    counts=counts[-512:]
    high=margin[-512:]
    loc=np.flatnonzero(counts>=4)
    first=1+int(loc[0]) if len(loc) else None
    require(first==record["first"] and int(np.max(counts))==record["longest"],"Wrong timing")
    np.testing.assert_array_equal(counts,record["streaks"])
    require(int((high>0).sum())==record["positive"] and
            1+int(np.argmax(high))==record["peak_at"],"Window metadata")
    recorded=np.array(record["margins"])
    np.testing.assert_array_equal(high>0,recorded>0)
    np.testing.assert_allclose([record["early_peak"],record["peak"]],
                               [high[:16].max(),high.max()],atol=1e-12,rtol=0)
    delta=np.max(np.abs(high-recorded))
    require(delta<1e-12,"Margin precision")
    return first,delta


def check_arm(item,trace,ref,prior):
    choice=trace["choice"]
    updates=[int((choice==j).sum()) for j in (0,1)]
    end=item["final"]
    require(updates==item["updates"] and np.isclose(np.mean(trace["routed"]),item["online"],
                                                    rtol=0,atol=1e-14),"Update or online cost")
    p=ref["probes"]["8192"]
    require({k:item["initial"][k] for k in CHECKS}==p,"Different original probes")
    require(int(p["old-G"]["saved"]<p["old-G"]["live"])==item["g"],"Story branch")
    start=np.asarray(ref["steps"]["8192"])
    np.testing.assert_array_equal(start+np.asarray(updates),end["steps"])
    delta={k:end["probes"][k]["routed"]-p[k]["routed"] for k in CHECKS}
    require(np.isfinite(list(delta.values())).all(),"Nonfinite damage")
    top=max(delta.values())
    require(end["result"]["damage"]==delta and end["result"]["peak"]==top
            and delta[item["worst"]]==top,"Old damage")
    require(end["result"]["gain"]==item["initial"]["H"]["routed"]-end["probes"]["H"]["routed"],
            "New test score")
    first,precision=alarm(prior,trace,item["gate"])
    kind="silent" if first is None else "late" if first>=17 else "early"
    require(item["timing"]==kind,"Timing label")
    decisions={}
    for cut in (.03,.15):
        if top<=cut:
            outcome="quiet" if first is None else "false_"+kind
        else:
            outcome="miss" if first is None else "delayed" if first>16 else "hit"
        decisions[str(cut)]=outcome
    require(decisions==item["status"],"Case verdict")
    return top,kind,precision


def report_grade(cases):
    result={}
    for cut in (.03,.15):
        harmed=[t for v,t in cases if v>cut]
        safe=[t for v,t in cases if v<=cut]
        totals={"hit":harmed.count("early"),"delayed":harmed.count("late"),"miss":harmed.count("silent"),
                "quiet":safe.count("silent"),"false_early":safe.count("early"),"false_late":safe.count("late")}
        result[str(cut)]=dict(counts={k:n for k,n in totals.items() if n},
                              harmed=len(harmed),safe=len(safe),covers_both=bool(harmed and safe),
                              reliable=set(harmed)=={"early"} and set(safe)=={"silent"})
    return result


def verify(a):
    out=a.out
    record=read(out)
    require(record["script"]==hash_file(Path(__file__).with_name("smaller_shifts.py"))
            and record["gate"]==hash_file(Path(__file__).with_name("branch_gate.py")), "Study source changed")
    for folder,label in [(a.base,"64"),(a.plain,"68"),(a.altered,"74")]:
        for name,digest in record["sources"][label].items():
            require(hash_file(folder/name)==digest,"Parent changed")
    order,inputs=replay()
    require(order==record["order"] and inputs==record["data"] and record["seed"]==2701,
            "Input order, spelling, passages or counts")
    source=read(a.base)
    require(list(record["arms"])==CONTROLS+SHIFTS,"Cases missing")
    starts={}
    for key in ORDERS:
        with np.load(a.base/(key+"-winner.npz"),allow_pickle=False) as z:
            starts[key]=np.minimum(z["live"],z["saved"])
        require(starts[key].shape==(8176,),"Prefix size")
    worst=0.
    viewer={}
    for label,keys in [("controls",CONTROLS),("stress",SHIFTS)]:
        cases=[]
        for key in keys:
            viewer[key]={}
            for direction in ORDERS:
                path=out/key
                item=record["arms"][key][direction]
                x=scores(path,direction)
                viewer[key][direction]={f:x[f].tolist() for f in ("live","saved","choice","routed")}
                loss,kind,precision=check_arm(item,x,source["arms"][direction]["winner"],starts[direction])
                cases.append((loss,kind))
                worst=max(precision,worst)
                filename=direction+"-winner.pt"
                if key!="H":
                    state=states(path/filename,item["final"])
                if key in CONTROLS:
                    original=a.plain if key=="H" else a.altered
                    ref=read(original)["arms"][direction]["winner"]
                    require(item["initial"]==ref["initial"] and item["final"]==ref["at"]["512"],
                            "Control probe mismatch")
                    with np.load(original/(direction+"-winner.npz"),allow_pickle=False) as z:
                        for name,value in x.items():
                            np.testing.assert_array_equal(value,z[name][:512])
                    if key=="ae":
                        equal(state,load(original/filename))
                    require(item["gate"]["first"]==({"ae":6,"H":None}[key]),"Control mismatch")
        require(report_grade(cases)==record[label],"Reliability verdict")
    html=Path(__file__).with_name("smaller_shifts.html.in").read_text()
    for marker,body in (("__RECORD__",record),("__TRACES__",viewer)):
        require(html.count(marker)==1,"Missing viewer source")
        html=html.replace(marker,json.dumps(body,separators=(",",":"),allow_nan=False))
    require(html==(out/"comparison.html").read_text(),"Viewer data mismatch")
    targets=sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file() and p.name!="SHA256SUMS")
    require(len(targets)==32,"Expected 14 states, 16 logs, viewer and summary")
    require((out/"SHA256SUMS").read_text()=="".join(hash_file(out/p)+"  "+p+"\n" for p in targets),
            "Archive digest mismatch")
    print(f"Verified all 16 trajectories at 512, 14 trained states, 64 old costs, two alarm verdicts, "
          f"inputs, clocks, control parity, page and archive. Peak margin difference {worst:.3g}.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("base","plain","altered","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    torch.set_num_threads(2)
    verify(parser.parse_args())
