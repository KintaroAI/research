"""Independent ts-00034 audit. Evaluate a forecast per window and combine afterward.

This avoids the experiment's offset accumulator, cue mixer, joint linear
evaluation and vectorized outcome counts. No imports from the tested program.
"""
import base64
import json
import math
from pathlib import Path
import sys

import numpy as np


def require(x,what):
    if not x:
        raise ValueError(what)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=0)


def match(a,b):
    np.testing.assert_array_equal(a,b)


def verify_pixels(scene,pixels):
    """Redraw from the saved physical trajectory, checking intensity, support and positions."""
    p = scene.reshape(-1,5)
    velocity = p[:,2:4]
    norm = np.hypot(*velocity.T)
    require(((p[:,:2]>=6)&(p[:,:2]<=18)).all(),"Center")
    require(((norm>=1.2)&(norm<=2.5)).all(),"Speed")
    require(((p[:,4]>=160)&(p[:,4]<=240)).all(),"Light")
    y,x = np.mgrid[:24,:24]+.5
    x = x[None]
    y = y[None]
    for frame in range(pixels.shape[-3]):
        u,v = (p[:,:2]+(frame-1)*velocity).T
        distance = np.hypot(x-u[:,None,None],y-v[:,None,None])
        visible = np.minimum(1,np.maximum(0,1.8-(distance-.5)))
        actual = np.round(visible*p[:,4,None,None]).astype(np.uint8)
        match(actual,pixels.reshape(len(p),-1,24,24)[:,frame])
    return np.arctan2(velocity[:,1],velocity[:,0])*180/np.pi


def norm(x):
    return np.linalg.norm(x,axis=-1,keepdims=True)


def correlation(frames):
    values = []
    for i in range(0,len(frames),96):
        p = frames[i:i+96]
        older,now = p[:,0],p[:,1]
        tiles = np.lib.stride_tricks.sliding_window_view(
            np.pad(now,((0,0),(4,4),(4,4))),(24,24),axis=(1,2))
        products = np.einsum("ijklm,ilm->ijk",tiles,older,dtype=np.int64)
        values.append(products.reshape(len(p),-1))
    raw = np.concatenate(values,axis=0)
    return raw/norm(raw)


def center(pixels):
    axes = np.arange(24,dtype=np.float64)+.5
    result = np.stack((pixels.sum(axis=1)@axes,pixels.sum(axis=2)@axes),axis=1)
    return result/pixels.sum(axis=(1,2))[:,None]


def fitting(data,summary):
    for name,size in (("train",512),("check",128)):
        p = data[name]
        require(p.shape==(size,3,24,24),name+" sizes")
        drawn = verify_pixels(data[name+"_state"],p)
        close(drawn/45,np.round(drawn/45))
        ids = np.rint(drawn/45).astype(int)%8
        match(np.sort(ids.reshape(-1,8),axis=-1),np.tile(np.arange(8),(size//8,1)))
    x = correlation(data["train"])
    delta = center(data["train"][:,2])-center(data["train"][:,1])
    W = np.zeros((81,2))
    for code,y,loss in zip(x,delta,data["training_sq_error"],strict=True):
        residual = y-code@W
        close(loss,np.sum(residual**2))
        for dim in (0,1):
            W[:,dim] += residual[dim]*code/4
    close(W.T,data["weights"])
    state = data["check_state"]
    prediction = center(data["check"][:,1])+correlation(data["check"])@W
    error = np.hypot(*(prediction-state[:,:2]-state[:,2:4]).T)
    close(data["check_xy"],prediction)
    close(data["check_error"],error)
    close(summary["isolated_mean_error"],error.mean())
    hits = int((error<=1).sum())
    require(summary["isolated_hits"]==hits and summary["pretest"]==(hits>=122),"Isolated gate")
    return W


def scoring(w,pred,truth,target):
    counts = dict(queries=0,scenes=0,first=0,hits=0,both=0,other=0,higher=0,ties=0)
    strength,errors,ambiguous = [],[],[]
    for signals,y,pair,requested in zip(w,pred,truth,target,strict=True):
        both = True
        counts["scenes"] += 1
        for i,k in enumerate(requested):
            counts["queries"] += 1
            dist = math.dist(y[i],pair[k])
            other = math.dist(y[i],pair[1-k])
            value = signals[i,k]
            strength.append(value)
            errors.append(dist)
            counts["higher"] += int(value>.5)
            counts["ties"] += int(value==.5)
            counts["hits"] += int(dist<=1)
            counts["other"] += int(other<=1)
            if i==0:
                counts["first"] += int(dist<=1)
            both = both and dist<=1
        counts["both"] += int(both)
        if len(signals)==3:
            ambiguous.append(abs(signals[2,0]-signals[2,1]))
    counts.update(distance=math.fsum(errors)/len(errors),gain=math.fsum(strength)/len(strength))
    if ambiguous:
        counts["imbalance"] = math.fsum(ambiguous)/len(ambiguous)
    return counts


def logistic(query,local):
    cos = (query@local.swapaxes(1,2))/(norm(query)*norm(local).swapaxes(1,2))
    left = 1/(1+np.exp(12*(cos[:,:,1]-cos[:,:,0])))
    return np.stack((left,1-left),axis=2)


def check_scenes(d,s,W):
    patch,example = d["patches"],d["cues"]
    n = 1536
    require(patch.shape==(n,2,3,24,24) and example.shape==(n,3,2,24,24),"Window dimensions")
    a = verify_pixels(d["scene_state"],patch).reshape(n,2)
    c = verify_pixels(d["cue_state"],example).reshape(n,3)
    match(d["scene_state"][:,0,4],d["scene_state"][:,1,4])
    angles = np.column_stack((d["angles"],d["headings"]))
    close((np.column_stack((a,c))-angles+180)%360,180)
    require((angles%45!=0).all(),"Fitted heading reused")
    gaps = np.repeat([15,30,60,120],384)
    match(d["gap"],gaps)
    base = 11.25+15*((np.arange(n)//16)%24)
    close((a[:,0]-base+180)%360,180)
    close((a[:,1]-a[:,0])%360,gaps)
    close((c[:,2]-a[:,0])%360,gaps/2)
    close(np.sort((c[:,:2]-a[:,:1])%360,axis=1),gaps[:,None]*np.array([1,5])/6)
    # Reconstruct requested sides from drawn directions alone.
    circular = np.abs((a[:,None,:]-c[:,:2,None]+180)%360-180)
    target = circular.argmin(2)
    match(target[:,0],d["first"])
    match(target[:,0]+target[:,1],np.ones(n))
    donor = d["donor"]
    match(np.sort(donor),np.arange(n))
    match(gaps[donor],gaps)
    require((donor!=np.arange(n)).all(),"Own cues in shuffle")
    q = correlation(example.reshape(-1,2,24,24)).reshape(n,3,81)
    local = correlation(patch[:,:,:2].reshape(-1,2,24,24)).reshape(n,2,81)
    v,u = q@W,local@W
    close(d["cue_motion"],np.repeat(v,2,axis=0))
    direct = np.eye(2)[target]
    matched = logistic(v,u)
    raw = logistic(example.reshape(n,3,-1).astype(float),patch[:,:,:2].reshape(n,2,-1).astype(float))
    rules = dict(Match=matched,Reverse=matched[:,:,::-1],Equal=np.full_like(matched,.5),
                 Shuffle=logistic(v[donor],u),Pixels=raw,Lag=logistic(q,local),Direct=direct,Hold=direct)
    scene = d["scene_state"]
    obs = center(patch[:,:,1].reshape(-1,24,24)).reshape(n,2,2)
    actual = scene[:,:,:2]+scene[:,:,2:4]
    offset = np.array([[0,0],[24,0]])
    def exchange(x):
        out = np.repeat(x,2,axis=0)
        out[1::2] = x[:,::-1]
        return out
    close(d["local_motion"],exchange(u))
    truth = exchange(actual)+offset
    close(d["actual"],truth)
    targets = np.repeat(target,2,axis=0)
    targets[1::2] = 1-target
    match(d["target"],targets)
    require((np.hypot(*(truth[:,0]-truth[:,1]).T)>2).all(),"Overlapping hit areas")
    for mode,values in rules.items():
        signals = np.repeat(values,2,axis=0)
        signals[1::2] = values[:,:,::-1]
        close(d[mode+"_gain"],signals)
        close(signals.sum(2),1)
        # Independently form both full forecasts. Combine them only at the end.
        per_side = exchange(obs if mode=="Hold" else obs+u)+offset
        prediction = signals@per_side
        close(prediction,d[mode+"_xy"])
        for gap in (15,30,60,120):
            ids = np.repeat(gaps==gap,2)
            values = scoring(signals[ids],prediction[ids],truth[ids],targets[ids])
            expected = s["rows"][str(gap)][mode]
            require(set(values)==set(expected),"Metric names")
            for key,value in values.items():
                close(value,expected[key])
    for gap in (15,30,60,120):
        raw_angles = np.degrees(np.arctan2(v[:,:,1],v[:,:,0]))
        diff = np.abs((raw_angles[gaps==gap,:2]-c[gaps==gap,:2]+180)%360-180)
        e = s["rows"][str(gap)]["cue_error"]
        close([e["mean"],e["median"],e["p95"]],[diff.mean(),np.median(diff),np.percentile(diff,95)])
    print("Redrew all clips, recomputed weights from angle-free images and independently combined forecasts.")


def decide(s):
    r = s["rows"]
    checks = {}
    for gap in ("60","120"):
        row = r[gap]
        m = row["Match"]
        checks[gap] = dict(direct=row["Direct"]["hits"]>=1490,choice=m["higher"]>=1460,
            paired=m["both"]>=653,shuffle=m["both"]-row["Shuffle"]["both"]>=231,
            equal=m["both"]-row["Equal"]["both"]>=461,reversal=row["Reverse"]["other"]>=1306,
            remaining=row["Reverse"]["hits"]<=153)
    checks["strength"] = dict(graded=100*(r["120"]["Match"]["gain"]-r["15"]["Match"]["gain"])>=10)
    require(checks==s["checks"],"Decision mismatch")
    require(s["passed"]==all(all(flags.values()) for flags in checks.values()),"Overall gate")


def gallery(d,s,path):
    html = path.read_text()
    decoder = json.JSONDecoder()
    summary,_ = decoder.raw_decode(html.split("const score=",1)[1])
    require(s==summary,"Embedded summary")
    data,_ = decoder.raw_decode(html.split(",data=",1)[1])
    for field in ("check","patches","cues") if s["pretest"] else ("check",):
        entry = data[field]
        edges = np.frombuffer(base64.b64decode(entry["edges"]),"<u4")
        records = np.frombuffer(base64.b64decode(entry["data"]),np.uint8).reshape(-1,3)
        image = np.zeros_like(d[field]).reshape(-1,24,24)
        x,y,z = records.T
        image[np.repeat(np.arange(len(image)),np.diff(edges).astype(int)),y,x] = z
        match(image.reshape(d[field].shape),d[field])
    if s["pretest"]:
        for key in ("first","angles","headings","donor","actual"):
            match(np.array(data[key]),d[key])
        for mode,arrays in data["models"].items():
            for key,value in [("left",d[mode+"_gain"][:,:,0]),("xy",d[mode+"_xy"])]:
                match(np.frombuffer(base64.b64decode(arrays[key]),"<f8"),value.ravel())
    print("Offline viewer matches raw clips and forecasts.")


def main(path):
    s = json.loads((path/"summary.json").read_text())
    with np.load(path/"evidence.npz",allow_pickle=False) as archive:
        data = dict(archive)
    W = fitting(data,s)
    if s["pretest"]:
        check_scenes(data,s,W)
        decide(s)
    else:
        require(not s["passed"] and "rows" not in s and "cues" not in data,"Early stop ignored")
    gallery(data,s,path/"comparison.html")
    print("Verified all reported gates and counts.")


if __name__=="__main__":
    main(Path(sys.argv[1]))
