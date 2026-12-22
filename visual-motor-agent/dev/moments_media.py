"""Task 00361. Isolate the clock and the two moments in a copied optimizer."""
import argparse
from pathlib import Path

import numpy as np

import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fourth_media import rate
import inherit_media as I
from moments_route import ARMS
import nearby_inputs
import nearby_media as N
from ongoing_media import tick
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_media import title


NAMES = ("Values",*ARMS,"Full")
SAVES = I.SAVES


def displacement(values):
    """Tick 44 contains one live child step. Slot 2 retains its original values."""
    if values.ndim!=2 or len(values)!=4:
        raise ValueError("Expected four private vectors")
    change = values[3].astype(np.float64)-values[1]
    return np.linalg.norm(change),np.max(np.abs(change))


def contrasts(runs):
    """Successive signed differences on the primary reading in percentage points."""
    if tuple(r.name for r in runs)!=NAMES:
        raise ValueError("The order of the optimizer components matters")
    return np.diff([r.scores[250,"permanent_"]["Key"]["pct"]["DF"] for r in runs])


def read(out,relative,nearby,discs,inherit,arms=ARMS,ticks=SAVES):
    if tuple(arms)!=ARMS or tuple(ticks)!=SAVES:
        raise ValueError("Expected both intermediate policies and all ten measurements")
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.ticks = 346,SAVES
    d.frames = np.load(nearby/"frames.npy",mmap_mode="r")[:6031]
    np.testing.assert_array_equal(d.frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    np.testing.assert_array_equal(d.frames,np.load(inherit/"frames.npy",mmap_mode="r")[:6031])
    state,_ = original(discs,960000)
    with np.load(inherit/"Full"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.runs = []
    for name in NAMES:
        root = out if name in ARMS else inherit
        r = I.arm(root,name,base)
        with np.load(root/name/"44.npz") as f:
            np.testing.assert_array_equal(f["resident"],[1,3])
            r.clock = int(f["steps"][1])-1
            if r.clock!=(0 if name=="Values" else int(f["steps"][0])):
                raise ValueError("Unexpected inherited step count")
            r.l2,r.peak = displacement(f["values"])
            r.parent = f["values"][1]
        d.runs.append(r)
    first = d.runs[0]
    d.kept = I.confirmed(first.writes)
    for r in d.runs[1:]:
        for k in ("keys","writes","parent"):
            np.testing.assert_array_equal(getattr(r,k),getattr(first,k))
        for w in N.RULES:
            np.testing.assert_array_equal(r.routes[w],first.routes[w])
    return d


def trajectory(d):
    p = Page()
    text = p.text
    title(p,d,"ACQUISITION","Paired D + F    ·    percent","How soon do the two specialists disagree correctly?")
    text(28,104,"Both answers must be right on the same changed cell. There are 2,688 such pairs across 896 open histories.",15,NOTE)
    xs = np.linspace(162,891,8)
    for i,m in enumerate(("Live    ·    includes temporary updates","Permanent    ·    confirmed updates only")):
        text((xs[4*i]+xs[4*i+3])/2,144,m,15,INK,True,"mm")
    text(28,177,"Tick",14,NOTE,True)
    columns = [(r,m) for m in N.MODES for r in d.runs]
    for x,(r,_) in zip(xs,columns,strict=True):
        text(x,177,r.name,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 207+28*i
        if i%2 or t==250:
            p.box(20,y-13,940,y+13,"#d6eee9" if t==250 else PALE)
        text(28,y,tick(t),14,INK,True)
        for x,(r,m) in zip(xs,columns,strict=True):
            v = r.scores[t,m]["Key"]["pct"]["DF"]
            text(x,y,f"{v:.2f}",15,GOOD if v>=60 else INK,t==250,"mm")
    text(28,500,"First ≥60%",14,NOTE,True)
    for x,(r,m) in zip(xs,columns,strict=True):
        v = I.crossing(r.scores,d.ticks,m)
        text(x,500,"—" if v is None else tick(v),15,INK,True,"mm")
    text(28,542,f"All four copy D’s weights at tick 44 and take one step. At tick 250, {d.kept[250]} new steps are permanent.",15,INK,True)
    text(28,576,"Green numbers meet the paired target. The crossing row uses measured ticks only. Routing is identical.",14,NOTE)
    return p


def optimizer(d):
    p = Page()
    text = p.text
    title(p,d,"ADAMW","Permanent scores at tick 250    ·    percent","What does each piece of optimizer history add?")
    text(28,106,"Values resets AdamW. Clock keeps the step count. Scale adds the second moment. Full also keeps the first.",15,NOTE)
    xs = (186,338,461,592,737,877)
    for x,s in zip(xs,("Initial step","First L2","Max |step|","F common","F conflict","D + F"),strict=True):
        text(x,153,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 191+35*i
        if i%2:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,r.name,15,INK,True)
        pct = r.scores[250,"permanent_"]["Key"]["pct"]
        vals = (f"{r.clock:,}",f"{r.l2:.5f}",f"{r.peak:.6f}",*(f"{pct[k]:.2f}" for k in ("F_common","F_conflict","DF")))
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,x==xs[-1],"mm")
    text(28,338,"L2 and maximum absolute change measure the first live weight update, before any new steps are confirmed.",14,NOTE)
    text(28,384,"Change in paired D + F for each addition    ·    percentage points",16,INK,True)
    for x,label,gap in zip((175,480,785),("Clock − Values","Scale − Clock","Full − Scale"),contrasts(d.runs),strict=True):
        text(x,428,label,15,NOTE,True,"mm")
        text(x,470,f"{gap:+.2f}",24,GOOD if gap>=5 else BAD if gap<=-5 else INK,True,"mm")
    text(28,521,"Color marks a change of at least five points in either direction. Each comparison keeps the earlier additions.",14,NOTE)
    text(28,568,"F common covers the 13 unchanged successors. F conflict covers the three that differ from D.",15,INK,True)
    return p


def outcome(d):
    p = Page()
    text = p.text
    title(p,d,"RETENTION","Tick 6,000    ·    percent","Do the differences last? What about the old skills?")
    text(28,106,"The visual reader selects the weights. Live includes provisional updates. Kept uses permanent weights only.",15,NOTE)
    xs = np.linspace(184,899,9)
    labels = ("D + F","F all","D conf.","A + D","D all","E","Food","Paddle","Ball")
    for x,s in zip(xs,labels,strict=True):
        text(x,158,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        for j,m in enumerate(N.MODES):
            y = 192+76*i+34*j
            if i%2:
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,r.name+(" kept" if j else " live"),15,INK,True)
            row = r.scores[6000,m]["Key"]
            pct = row["pct"]
            vals = (*(pct[k] for k in ("DF","F","D_conflict","joint","D","E","Discs")),rate(row,"paddle"),rate(row))
            for x,v in zip(xs,vals,strict=True):
                text(x,y,f"{v:.2f}",15,INK,x==xs[0],"mm")
    initial = d.runs[0].scores[0,"permanent_"]["Key"]["pct"]["D_conflict"]
    text(28,502,f"D conf. is accuracy on the three changed cells under D. It must stay within two points of {initial:.2f}% or higher.",14,NOTE)
    text(28,541,"Floors    ·    both pairs ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball has no floor.",15,INK,True)
    text(28,577,"One D specialist and one close variant. Values and Full reuse vm-00342. Clock and Scale are new runs.",14,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"F AT +7",f"Tick {t:,}   ·   {d.kept[t]:,} F updates confirmed","What changes on the three disputed letters?")
    text(28,107,"First open F board at age 3. Gold outlines the three cells where D and F require different answers.",15,NOTE)
    xs = (173,312,451,590,729,868)
    for x,s in zip(xs,("Last input",*NAMES,"Answer +7"),strict=True):
        text(x,150,s,15,INK,True,"mm")
    _,last,target = d.pages["F",3]
    for i,m in enumerate(N.MODES):
        y = 173+179*i
        text(25,y+62,"Kept" if i else "Live",16,INK,True)
        N.highlight(p,xs[0],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        for x,r in zip(xs[1:-1],d.runs,strict=True):
            slot,image = r.samples[t,m]
            N.highlight(p,x,y,image,d.cells)
            guess,_ = decode(image[None,None],d.cells[None,None])
            hits = int((guess[0,0]==d.answers["F",3][d.cells]).sum())
            name = "Base" if slot==4 else f"Slot {slot+1}"
            text(x,y+148,f"{name}    ·    {hits}/3",14,I.P.HUES[slot],True,"mm")
    text(28,547,"Live uses current weights. Kept excludes temporary changes. Counts score just this F example.",15,INK,True)
    text(28,580,"The paired score across all open histories also requires D to be correct on the corresponding cell.",14,NOTE)
    return p


def opening(d):
    p = Page()
    text = p.text
    title(p,d,"RECRUITMENT","Tick 44 of F","All four start with a copy of D’s weights")
    for j,i in enumerate((43,48,52,57,61,66,67,74)):
        panel(p,78+111*j+(20 if j>=6 else 0),109,78,d.frames[i],NOTE if j<6 else GOOD)
    text(28,220,"6 of 24 observed frames",15,NOTE,True)
    text(932,220,"First and last of 8 targets",15,NOTE,True,"rm")
    for x,label in zip((379,616,823),("Initial step","Second moment","First moment"),strict=True):
        text(x,276,label,15,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 320+i*46
        if i%2:
            p.box(20,y-20,940,y+20,PALE)
        text(28,y,r.name,17,INK,True)
        text(379,y,f"{r.clock:,}",16,INK,True,"mm")
        for x,copied in ((616,i>=2),(823,i==3)):
            text(x,y,"Copied from D" if copied else "Zero",16,GOOD if copied else NOTE,True,"mm")
    text(28,512,"The second moment tracks squared gradients. The first tracks signed gradients.",16,INK,True)
    text(28,559,"The step count controls AdamW’s bias correction. We keep the learning rate and all training decisions fixed.",15,NOTE)
    return p


def scenes(d):
    yield forecast(d,0),2*FPS
    yield opening(d),7*FPS
    for t in d.ticks[1:]:
        yield forecast(d,t),2*FPS
    yield trajectory(d),9*FPS
    yield optimizer(d),10*FPS
    yield outcome(d),8*FPS


def render(out,relative,nearby,discs,inherit,arms=ARMS,ticks=SAVES):
    d = read(out,relative,nearby,discs,inherit,arms,ticks)
    save(out,(trajectory(d),optimizer(d),outcome(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","nearby","discs","inherit"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int,default=SAVES)
    render(**vars(parser.parse_args()))
