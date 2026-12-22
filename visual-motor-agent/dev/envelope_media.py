"""Task 00315. Show training thresholds beside new probe errors and slot assignments."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from envelope_inputs import VISITS
from envelope_threshold import METHODS
from familiarity_media import ORDER, errors, slots
import readme_images as P
from spread_media import COLORS, LABELS, LENGTH, ORDERS, WORLDS, order_label, source_indices
from suffix_media import panel


LINES = ("#007363","#994066","#3554a0")
ENDS = np.cumsum([n for _,_,n in VISITS])


def marks(cost,thresholds):
    return cost[...,None]>np.array([thresholds[m] for m in METHODS],np.float32)


def group(fresh,prior):
    """Each phase counts D's two visits and uses every history just once."""
    labels = np.concatenate([np.full(n,w) for w,_,n in VISITS])
    return {w:[errors(loss)[...,0] for loss in
               (*prior["features"][:,labels==w],fresh[labels==w],prior[w])] for w in WORLDS}


def history(index,start,motion,digest):
    block = int(np.searchsorted(ENDS,index,side="right"))
    world,first,n = VISITS[block]
    local = int(index+n-ENDS[block])
    if world=="Discs":
        frames = motion[local]  # The camera offset is already applied in the recording.
    else:
        frames = cross_data.render(cross_data.episode(world,first+local)[start:start+24])
    np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),digest)
    return frames,f"{world}   ·   Episode {local+1} of this visit"


def stops(bounds,maximum):
    """Visit endpoints plus the first use of each Maximum slot during A."""
    times = np.column_stack((np.r_[0,bounds[:-1]],bounds-1)).ravel()
    _,opens = np.unique(maximum[:bounds[0]],return_index=True)
    return [(t,int(maximum[t])+1 if t in opens else 0) for t in np.union1d(times,opens)]


def by_start(offsets,loss,thresholds):
    """Break down the primary A marks by the first frame of each fresh history."""
    ids = slice(ENDS[1],ENDS[2])
    start = offsets[ids]
    flagged = marks(errors(loss[ids])[:,0],thresholds)[:,0]
    return np.stack([np.bincount(s,minlength=7) for s in (start[flagged],start)],axis=1)


def read(out,prior):
    report = json.loads((out/"summary.json").read_text())
    bounds = json.loads((out/"bounds.json").read_text())
    thresholds = bounds["thresholds"]
    with np.load(out/"fresh.npz") as f:
        offsets,loss,digests = f["offset"],f["loss"],f["sha256"]
    with np.load(prior/"probe.npz") as f:
        groups = group(loss,dict(f))
    ids = source_indices(ORDER)
    cost = errors(loss[ids])[:,0]
    flags = marks(cost,thresholds)
    k = ORDERS.index(ORDER)
    ends = np.cumsum([VISITS[j][2] for j in ORDER])
    with np.load(out/"routes.npz") as f:
        paths = f["chosen"][2,k]
    for j,path in enumerate(paths):
        matrix = [np.bincount(b,minlength=3) for b in np.split(path,ends[:-1])]
        np.testing.assert_array_equal(matrix,report["results"][2][k][j]["matrix"])
    views = []
    motion = np.load(out/"motion.npy",mmap_mode="r")
    for t,focus in stops(ends,paths[0]):
        i = ids[t]
        start = int(offsets[i])
        images,label = history(i,start,motion,digests[i])
        views.append(SimpleNamespace(images=images,label=label,t=t,focus=focus,bounds=ends,start=start,
                                     error=cost[t],flags=flags[:t+1],paths=paths[:,:t+1]))
    return report,groups,thresholds,views,by_start(offsets,loss,thresholds)


def live(view,thresholds):
    p = Page()
    text = p.text
    title = f"MAXIMUM OPENS SLOT {view.focus} DURING A" if view.focus else "FIRST AND LAST EPISODES OF EACH VISIT"
    if view.t==view.bounds[0]:
        title = "FIRST D AFTER A"
    text(28,26,"VM 00300    /    "+title,13,GOOD,True)
    text(932,26,order_label(ORDER)+"    ·    Fresh",15,NOTE,True,"rm")
    text(28,65,view.label,23,INK,True)
    text(932,65,f"Episode {view.t+1:,} of {LENGTH:,}   ·   Start frame {view.start+1}",16,NOTE,True,"rm")
    for i,img in enumerate(view.images[3::4]):
        x = 104+150*i
        panel(p,x,97,94,img)
        text(x,212,f"Input {4*(i+1)}",14,NOTE,False,"mm")
    p.box(622,91,623,221,P.GRID)
    text(28,247,"Frozen predictor uses inputs 1–16 to forecast inputs 17–24",16,INK,True)
    text(932,247,f"Observed error   {view.error:.5f}",17,INK,True,"rm")
    text(176,290,"Threshold",15,NOTE,True,"mm")
    text(303,290,"Mark",15,NOTE,True,"mm")
    for j,c in enumerate(COLORS):
        text(438+131*j,290,f"Slot {j+1}",15,c,True,"mm")
    text(932,290,"Assignment",15,NOTE,True,"rm")
    for i,(method,path) in enumerate(zip(METHODS,view.paths)):
        y = 322+33*i
        if method=="Maximum":
            p.box(24,y-15,936,y+15,PALE)
        flags = view.flags[:,i]
        seen,unfamiliar = slots(path,flags)
        text(28,y,method,15,INK,True)
        text(176,y,f"{thresholds[method]:.5f}",15,INK,False,"mm")
        text(303,y,"Unfamiliar" if flags[-1] else "Familiar",15,INK,True,"mm")
        for j,n in enumerate(seen):
            text(438+131*j,y,f"{unfamiliar[j]}/{n}" if n else "Empty",15,COLORS[j] if n else NOTE,True,"mm")
        chosen = path[-1]
        verb = "Use" if seen[chosen] else "Open"
        text(932,y,f"{verb} slot {chosen+1}",16,COLORS[chosen],True,"rm")
    text(28,427,"Slots show unfamiliar / total before this episode. A matching majority gets priority. Ties count as familiar.",15,NOTE)
    text(28,465,"●  Current",14,NOTE)
    for l,r,j in zip(np.r_[0,view.bounds[:-1]],view.bounds,ORDER):
        text(116+(l+r)/4,465,LABELS[j],14,NOTE,True,"mm")
    for j,path in enumerate(view.paths):
        y = 495+34*j
        text(28,y,METHODS[j],15,INK,True)
        p.box(116,y-9,932,y+9,PALE)
        edges = np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
        for a,b in zip(edges,edges[1:]):
            p.box(116+a/2,y-9,116+(b-1)/2,y+9,COLORS[path[a]])
    for mark in view.bounds[:-1]:
        p.box(116+mark/2,480,116+mark/2,579,P.SURFACE)
    for j,path in enumerate(view.paths):
        x,y = 2*116+view.t,2*(495+34*j)
        p.draw.ellipse((x-15,y-15,x+15,y+15),fill=COLORS[path[-1]],outline=P.SURFACE,width=4)
    return p


def histogram(groups,steps=120):
    """Equal bins per doubling. Use one vertical count scale across fresh sources."""
    edges = .005*2**np.linspace(0,6,steps+1)
    counts = []
    for w in WORLDS:
        data = groups[w][2]
        hist = np.histogram(data,bins=edges)[0]
        if hist.sum()!=len(data):
            raise ValueError("Fresh error outside displayed range")
        counts.append(hist)
    return np.stack(counts)


def distribution(groups,thresholds,offsets):
    p = Page()
    text = p.text
    text(28,26,"VM 00300    /    FROZEN PREDICTOR",13,GOOD,True)
    text(932,26,"90,048 recent training errors    ·    Three fixed thresholds",15,NOTE,True,"rm")
    text(28,63,"Errors to the right of each cutoff signal unfamiliarity",23,INK,True)
    text(28,100,"Training used 24 frames to forecast eight. Here a frozen predictor gets 16 frames to forecast eight.",15,NOTE)
    for j,k in enumerate((1,0,2)):
        m = METHODS[k]
        x = 30+j*306
        p.box(x,127,x+18,131,LINES[k])
        text(x+25,129,f"{m}   {thresholds[m]:.5f}",16,LINES[k],True)
    counts = histogram(groups)
    for j,(world,hist) in enumerate(zip(WORLDS,counts)):
        y = 212+65*j
        text(28,y-37,world,16,INK,True)
        text(28,y-14,f"{sum(hist)} cases",14,NOTE)
        p.box(150,y,930,y+1,P.GRID)
        for i,count in enumerate(hist):
            if count:
                x = 150+i*6.5
                p.box(x,y-max(1,52*count/counts.max()),x+6,y,NOTE)
    for j,m in enumerate(METHODS):
        x = 150+130*np.log2(thresholds[m]/.005)
        p.box(x-1,153,x+1,344,LINES[j])
    for j in range(7):
        text(150+130*j,363,f"{.005*2**j:.3f}",13,NOTE,True,"mm")
    text(28,363,"Error",14,NOTE,True)
    text(28,398,"Unfamiliar",14,NOTE,True)
    for x,name in zip((240,382,515,649,775,891),("A first","A offset","A fresh","D fresh","Discs fresh","A open")):
        text(x,398,name,14,NOTE,True,"mm")
    values = [groups["A"][0],groups["A"][1],*(groups[w][2] for w in WORLDS),groups["A"][3]]
    for i,m in enumerate(METHODS):
        y = 428+29*i
        text(28,y,m,15,LINES[i],True)
        for x,data in zip((240,382,515,649,775,891),values):
            text(x,y,f"{marks(data,thresholds)[:,i].sum()}/{len(data)}",15,INK,i==0,"mm")
    text(28,519,"Maximum on fresh A by start frame",14,INK,True)
    for i,(n,total) in enumerate(offsets):
        x = 355+90*i
        p.box(x-42,507,x+42,530,PALE)
        text(x-35,519,str(i+1),13,NOTE,True)
        text(x+35,519,f"{n}/{total}",14,GOOD,True,"rm")
    text(28,547,"Bars count fresh cases in equal log intervals. A first and A offset refer to the two previous starts.",14,NOTE)
    text(28,575,"Maximum uses one running value. Quantile keeps 90,048 errors for the 99.9th percentile.",15,INK,True)
    return p


def totals(report,k):
    old,shifted,fresh = report["results"]
    counts = [sum(o[k]["passed"] for o in phase) for phase in (old,shifted,fresh)]
    perfect = sum(o[k]["correct"]==LENGTH for o in fresh)
    return counts,perfect


def summary(report):
    p = Page()
    text = p.text
    text(28,26,"VM 00300    /    EPISODE ASSIGNMENTS",13,GOOD,True)
    text(932,26,"Six orders per test    ·    No weight updates",15,NOTE,True,"rm")
    text(28,65,"Can the learner set its own threshold?",24,INK,True)
    text(28,106,"Passes",15,INK,True)
    xs = (215,345,475,587,733,873)
    for x,s in zip(xs,("First","Offset","Fresh","Total","Perfect fresh","Qualified")):
        text(x,106,s,15,NOTE,True,"mm")
    for k,method in enumerate(METHODS):
        y = 141+31*k
        if not k:
            p.box(24,y-15,936,y+15,PALE)
        text(28,y,method,15,INK,True)
        counts,perfect = totals(report,k)
        values = [f"{n}/6" for n in counts]+[f'{report["passes"][method]}/18',f"{perfect}/6",
                "Yes" if report["qualified"][method] else "No"]
        for x,s in zip(xs,values):
            text(x,y,s,15,INK,True,"mm")
    text(28,245,"Fresh orders",15,INK,True)
    text(932,245,"Assignment errors / longest error streak / lowest open accuracy",15,NOTE,True,"rm")
    for k,m in enumerate(METHODS):
        text(336+235*k,281,m,15,INK,True,"mm")
    for j,order in enumerate(report["results"][2]):
        y = 312+29*j
        text(28,y,order_label(ORDERS[j]),15,INK,True)
        for k,row in enumerate(order):
            x = 336+235*k
            lowest = min(row["open"][w][-1]/(1024 if w=="Discs" else 896) for w in WORLDS)
            if row["passed"]:
                p.box(x-111,y-14,x+111,y+14,"#d7efe9")
            label = f'{LENGTH-row["correct"]}  /  {row["longest"]}  /  {lowest:.1%}'
            text(x,y,label,15,GOOD if row["passed"] else INK,row["passed"],"mm")
    text(28,496,"Pass requires ≥99% correct, at most two errors in a row and ≥95% open accuracy in every world.",14,NOTE)
    text(28,523,"Perfect means no fresh assignment errors. Qualification requires all 18 passes and ≤2 errors per fresh order.",14,NOTE)
    text(28,550,"First and Offset reuse the earlier recordings. The six fresh orders share the same 1,632 new histories.",14,NOTE)
    result = "advances" if report["advance"] else "does not advance"
    text(28,578,f"Maximum {result}. Absolute is a control tuned on earlier open letter histories.",15,INK,True)
    return p


def scenes(report,groups,thresholds,views,offsets):
    yield distribution(groups,thresholds,offsets),13*FPS
    for v in views:
        yield live(v,thresholds),5*FPS//2+(2*FPS if v.focus==3 else 0)
    yield summary(report),13*FPS


def render(out,prior):
    report,groups,thresholds,views,offsets = read(out,prior)
    selected = next(v for v in views if v.t==v.bounds[0])
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((summary(report),distribution(groups,thresholds,offsets),live(selected,thresholds))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (220,160,116,96,72,48):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size<200000:
            break
    else:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"route.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(report,groups,thresholds,views,offsets):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","prior"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
