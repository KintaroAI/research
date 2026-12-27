"""ts-00034. Match a preceding motion example, then forecast from gated local pixels."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np

SEED = 34001
GAPS = (15,30,60,120)
MODES = ("Match","Reverse","Equal","Shuffle","Direct","Hold","Pixels","Lag")
SIZE = 24
XY = np.indices((SIZE,SIZE))[::-1].transpose(1,2,0)+.5
RATE = .25
BETA = 12.


def unit(v):
    size = np.sqrt((v*v).sum(-1,keepdims=True))
    return np.divide(v,size,out=np.zeros_like(v,dtype=np.float64),where=size>0)


def render(rng,angles,light=None,observed_only=False):
    """Hidden physical trajectories are used to draw the field and score forecasts."""
    n = len(angles)
    center = rng.uniform(6,18,(n,2))
    speed = rng.uniform(1.2,2.5,(n,1))
    rad = np.deg2rad(angles)
    velocity = speed*np.column_stack((np.cos(rad),np.sin(rad)))
    if light is None:
        light = rng.integers(160,241,n)
    times = [-1,0] if observed_only else [-1,0,1]
    frames = []
    for tick in times:
        delta = XY-(center+tick*velocity)[:,None,None,:]
        coverage = (2.3-np.sqrt((delta*delta).sum(-1))).clip(0,1)
        frames.append(np.rint(coverage*light[:,None,None]).astype(np.uint8))
    return np.stack(frames,axis=1),np.column_stack((center,velocity,light))


def centroid(pixels):
    return (pixels.reshape(len(pixels),-1) @ XY.reshape(-1,2))/pixels.sum((1,2))[:,None]


def products(images):
    """Offset channels pool pixel products from the same window in two frames."""
    if images.dtype!=np.uint8 or images.shape[1:]!=(2,SIZE,SIZE):
        raise ValueError("Expected two observed local frames")
    previous,now = images[:,0],images[:,1]
    i,y,x = np.nonzero(previous)
    old = previous[i,y,x].astype(np.int32)
    padded = np.pad(now,((0,0),(4,4),(4,4)))
    values = [np.bincount(i,old*padded[i,y+dy,x+dx],minlength=len(images))
              for dy in range(9) for dx in range(9)]
    return unit(np.column_stack(values))


def fit(clips):
    """An update sees only its 81 inputs and a two-number error computed on the patch."""
    codes = products(clips[:,:2])
    desired = centroid(clips[:,2])-centroid(clips[:,1])
    W = np.zeros((2,81))
    losses = []
    for x,y in zip(codes,desired,strict=True):
        error = y-W@x
        losses.append(float(error@error))
        W += RATE*error[:,None]*x[None,:]
    W.flags.writeable = False
    return W,np.array(losses)


def balanced(rng,cycles):
    return np.concatenate([rng.permutation(8)*45 for _ in range(cycles)])


def single(rng):
    train,world = render(rng,balanced(rng,64))
    W,losses = fit(train)
    held,state = render(rng,balanced(rng,16))
    predicted = centroid(held[:,1])+products(held[:,:2])@W.T
    truth = state[:,:2]+state[:,2:4]
    distances = np.linalg.norm(predicted-truth,axis=-1)
    return dict(train=train,train_state=world,weights=W,training_sq_error=losses,
                check=held,check_state=state,check_xy=predicted,check_error=distances)


def scenes(rng):
    """One ordering and its exact window exchange for each independent placement."""
    gap = np.repeat(GAPS,24*16)
    n = len(gap)
    base = 11.25+15*np.tile(np.repeat(np.arange(24),16),4)
    directions = np.column_stack((base,base+gap))%360
    contrast = np.repeat(rng.integers(160,241,n),2)
    patches,state = render(rng,directions.ravel(),light=contrast)
    # This half of the archive stores unreflected physical windows, before exchange.
    patches = patches.reshape(n,2,3,SIZE,SIZE)
    state = state.reshape(n,2,5)
    first = rng.integers(0,2,n)
    fraction = np.column_stack((1+4*first,5-4*first,np.full(n,3)))/6
    headings = (base[:,None]+fraction*gap[:,None])%360
    cues,cue_state = render(rng,headings.ravel(),observed_only=True)
    cues = cues.reshape(n,3,2,SIZE,SIZE)
    donor = np.empty(n,np.int64)
    for separation in GAPS:
        order = rng.permutation(np.flatnonzero(gap==separation))
        donor[order] = np.roll(order,1)
    if (directions%45==0).any() or (headings%45==0).any() or (donor==np.arange(n)).any():
        raise ValueError("Heading overlap or fixed shuffle point")
    return dict(gap=gap,angles=directions,patches=patches,scene_state=state,headings=headings,
                cues=cues,cue_state=cue_state.reshape(n,3,5),donor=donor,first=first)


def gains(query,features):
    """Local cosine match with a fixed two-way competition."""
    scores = np.einsum("bqd,bld->bql",unit(query),unit(features))
    e = np.exp(BETA*(scores-scores.max(2,keepdims=True)))
    return e/e.sum(2,keepdims=True)


def process(images,W):
    patches = images.reshape(-1,2,SIZE,SIZE)
    f = products(patches).reshape(*images.shape[:2],81)
    u = f@W.T
    p = images.reshape(*images.shape[:2],-1).astype(np.float64)
    return f,u,p


def pool(center,features,weights):
    """No example or identity reaches the downstream forecaster."""
    return weights@center,weights@features


def predict(position,code,W):
    return position+code@W.T


def attend(patches,cues,donor,W):
    """Only observed local pixels, plus a fixed permutation for the shuffled control."""
    n = len(patches)
    if patches.shape!=(n,2,2,SIZE,SIZE) or cues.shape!=(n,3,2,SIZE,SIZE):
        raise ValueError("Only two observed frames per patch or example")
    # Index 2j is the first arrangement, 2j+1 exchanges the two windows.
    scene = np.stack((patches,patches[:,::-1]),axis=1).reshape(2*n,2,2,SIZE,SIZE)
    examples = np.repeat(cues,2,axis=0)
    f,u,pixels = process(scene,W)
    q,v,raw = process(examples,W)
    centers = centroid(scene[:,:,1].reshape(-1,SIZE,SIZE)).reshape(2*n,2,2)
    centers[:,1,0] += SIZE
    g = gains(v,u)
    shuffled = 2*np.repeat(donor,2)+np.arange(2*n)%2
    controls = dict(Match=g,Reverse=g[:,:,::-1],Equal=np.full_like(g,.5),
                    Shuffle=gains(v[shuffled],u),Pixels=gains(raw,pixels),Lag=gains(q,f))
    results = dict(cue_motion=v,local_motion=u)
    for arm,w in controls.items():
        results[arm+"_gain"] = w
        results[arm+"_xy"] = predict(*pool(centers,f,w),W)
    return results,centers,f


def diagnostics(data,out,centers,features):
    """Labels enter here. Direct and Hold are separately marked references."""
    target0 = np.repeat(data["first"],2) ^ (np.arange(len(centers))%2)
    target = np.stack((target0,1-target0),axis=1)
    pos = data["scene_state"]
    future = pos[:,:,:2]+pos[:,:,2:4]
    actual = np.stack((future,future[:,::-1]),axis=1).reshape(len(centers),2,2)
    actual[:,1,0] += SIZE
    w = np.eye(2)[target]
    xy,f = pool(centers,features,w)
    out.update(target=target,actual=actual,Direct_gain=w,Hold_gain=w,
               Direct_xy=predict(xy,f,data["weights"]),Hold_xy=xy)
    return out


def angles(v):
    return np.rad2deg(np.arctan2(v[...,1],v[...,0]))%360


def evaluate(evidence):
    target = evidence["target"]
    scene = np.arange(len(target))[:,None]
    query = np.arange(2)
    actual = evidence["actual"]
    rows = {str(g):{} for g in GAPS}
    for mode in MODES:
        w = evidence[mode+"_gain"]
        gain = w[scene,query,target]
        pred = evidence[mode+"_xy"][:,:2]
        dist = np.linalg.norm(pred-actual[scene,target],axis=-1)
        other = np.linalg.norm(pred-actual[scene,1-target],axis=-1)
        for gap in GAPS:
            subset = np.repeat(evidence["gap"]==gap,2)
            good,preferences = dist[subset]<=1,gain[subset]
            row = dict(queries=good.size,scenes=len(good),hits=int(good.sum()),
                       both=int(good.all(1).sum()),first=int(good[:,0].sum()),
                       other=int((other[subset]<=1).sum()),distance=float(dist[subset].mean()),
                       higher=int((preferences>.5).sum()),ties=int((preferences==.5).sum()),
                       gain=float(preferences.mean()))
            if w.shape[1]==3:
                row["imbalance"] = float(np.abs(w[subset,2,0]-w[subset,2,1]).mean())
            rows[str(gap)][mode] = row
    angle_error = np.abs((angles(evidence["cue_motion"][::2,:2])-evidence["headings"][:,:2]+180)%360-180)
    for gap in GAPS:
        values = angle_error[evidence["gap"]==gap]
        rows[str(gap)]["cue_error"] = dict(mean=float(values.mean()),median=float(np.median(values)),
                                           p95=float(np.percentile(values,95)))
    return rows


def gates(rows):
    checks = {}
    for gap in ("60","120"):
        d = rows[gap]
        m,r = d["Match"],d["Reverse"]
        n,c = m["queries"],m["scenes"]
        checks[gap] = dict(direct=100*d["Direct"]["hits"]>=97*n,choice=100*m["higher"]>=95*n,
            paired=100*m["both"]>=85*c,shuffle=100*(m["both"]-d["Shuffle"]["both"])>=30*c,
            equal=100*(m["both"]-d["Equal"]["both"])>=60*c,
            reversal=100*r["other"]>=85*n,remaining=100*r["hits"]<=10*n)
    checks["strength"] = dict(graded=rows["120"]["Match"]["gain"]-rows["15"]["Match"]["gain"]>=.10)
    return checks


def experiment():
    rng = np.random.default_rng(SEED)
    evidence = single(rng)
    W = evidence["weights"]
    frozen = W.copy()
    hits = int((evidence["check_error"]<=1).sum())
    summary = dict(seed=SEED,fit=512,check=128,passed=False,isolated_hits=hits,
                   isolated_mean_error=float(evidence["check_error"].mean()),
                   pretest=100*hits>=95*128,rate=RATE,beta=BETA,coefficients=W.size)
    if not summary["pretest"]:
        return summary,evidence
    evidence.update(scenes(rng))
    out,center,f = attend(evidence["patches"][:,:,:2],evidence["cues"],evidence["donor"],W)
    evidence.update(diagnostics(evidence,out,center,f))
    np.testing.assert_array_equal(frozen,W)
    rows = evaluate(evidence)
    checks = gates(rows)
    summary.update(rows=rows,checks=checks,passed=all(all(c.values()) for c in checks.values()))
    return summary,evidence


def b64(data):
    return base64.b64encode(data).decode("ascii")


def raster(frames):
    """Lossless x, y, intensity triples with a separate frame offset table."""
    rows = frames.reshape(-1,SIZE*SIZE)
    scene,pixel = np.nonzero(rows)
    data = np.column_stack((pixel%SIZE,pixel//SIZE,rows[scene,pixel])).astype(np.uint8)
    edges = np.cumsum(np.r_[0,np.bincount(scene,minlength=len(rows))]).astype("<u4")
    return dict(edges=b64(edges.tobytes()),data=b64(data.tobytes()))


def gallery(summary,evidence):
    info = dict(check=raster(evidence["check"]),check_xy=evidence["check_xy"].tolist(),
                check_state=evidence["check_state"].tolist(),check_error=evidence["check_error"].tolist())
    if summary["pretest"]:
        info.update(patches=raster(evidence["patches"]),cues=raster(evidence["cues"]),
                    headings=evidence["headings"].tolist(),angles=evidence["angles"].tolist(),
                    donor=evidence["donor"].tolist(),first=evidence["first"].tolist(),
                    actual=evidence["actual"].tolist(),models={})
        for mode in MODES:
            w,xy = evidence[mode+"_gain"],evidence[mode+"_xy"]
            info["models"][mode] = dict(count=w.shape[1],
                left=b64(w[:,:,0].astype("<f8").tobytes()),xy=b64(xy.astype("<f8").tobytes()))
    def compact(record):
        return json.dumps(record,separators=(",",":"),allow_nan=False)
    template = Path(__file__).with_name("cue_motion.html.in").read_text(encoding="utf-8")
    return template.replace("__RESULTS__",compact(summary)).replace("__DATA__",compact(info))


def artifacts():
    report,records = experiment()
    raw = io.BytesIO()
    np.savez_compressed(raw,**records)
    files = {"summary.json":(json.dumps(report,indent=2,allow_nan=False)+"\n").encode(),
             "evidence.npz":raw.getvalue(),"comparison.html":gallery(report,records).encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k,v in files.items()).encode()
    return report,files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out",type=Path)
    group.add_argument("--verify",type=Path)
    args = parser.parse_args()
    report,files = artifacts()
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        for k,body in files.items():
            with (args.out/k).open("xb") as f:
                f.write(body)
        print("Saved",args.out)
    else:
        for k,body in files.items():
            if (args.verify/k).read_bytes()!=body:
                raise RuntimeError("Different bytes for "+k)
        print("Reproduced all artifacts exactly in memory")
    print("Single-disc gate",report["isolated_hits"],"/ 128")
    for gap,row in report.get("rows",{}).items():
        print(gap,"degrees, both hits",row["Match"]["both"],"of",row["Match"]["scenes"])
    print("Pass" if report["passed"] else "Stop")


if __name__=="__main__":
    main()
