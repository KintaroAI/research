"""Task 00344. Two distinct visual centers can address the same private predictor."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint, selection
from synapse_media import passes, save
from veto_media import COLORS, REFUSED, title


POLICIES = ("Three","Split","Four")
HUES = (NOTE,"#694b9e","#975224")


def proposed(centers,mapping):
    """Keep a rejection distinct from all real slots, including the last."""
    if not ((centers==REFUSED)|(centers<len(mapping))).all():
        raise ValueError("Invalid routing center")
    result = np.full_like(centers,REFUSED)
    ok = centers!=REFUSED
    result[ok] = mapping[centers[ok]]
    return result


def stats(labels,book,raw,expected):
    """Attribute each committed update to its source window, not its confirmation tick."""
    status = B.state(book,len(labels))
    pure = ~R.mixed(labels)
    rows = []
    for code in (0,1):
        selected = pure&(labels==code)
        kept = selected&(status==B.KEPT)
        visits = int(np.sum(labels[::1000]==code))
        received = len(np.unique(np.flatnonzero(kept&(raw==expected[code]))//1000))
        rows.append((int((selected&(raw!=REFUSED)).sum()),
                     int((selected&(status!=B.SKIP)).sum()),int(kept.sum()),
                     int((selected&(status==B.LOST)).sum()),received,visits))
    return rows


def policy(root,name,ticks,labels):
    folder = root/name
    with np.load(folder/"selection.npz") as f:
        raw = f["chosen"][:len(labels)]
        mapping = f["mapping"] if name=="Split" else np.arange(f["counts"].shape[1])
    if name=="Split":
        np.testing.assert_array_equal(mapping,[2,1,2,0])
    n = int(mapping.max())+1
    slots = proposed(raw,mapping)
    with np.load(folder/"training.npz") as f:
        writes = f["chosen"][:len(labels)]
    R.counts(labels,slots,writes,n)
    book = B.ledger(writes,n)
    B.check(folder,book,ticks)
    keys = selection(root,root,name)
    scores,clips = {},{}
    for t in ticks:
        row = scores[t] = json.loads((folder/f"score_{t}.json").read_text())
        with np.load(folder/f"{t}.npz") as f:
            values = f["values"]
        for world in R.WORLDS:
            choices = keys[t][world]
            np.testing.assert_array_equal(np.bincount(choices,minlength=n),row["Key"]["choice"][world])
            index,k,h = (0,0,8) if world=="Discs" else (384,1,7)
            slot = int(choices[index])
            with np.load(root/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                clips[t,world] = slot,f[world+"_sample"][k,h-1]
    return SimpleNamespace(name=name,n=n,raw=raw,mapping=mapping,slots=slots,book=book,
                           scores=scores,clips=clips,totals=stats(labels,book,raw,(2,2) if name=="Three" else (0,2)))


def read(out,previous,buffer,arms=("Split",),ticks=None):
    if tuple(arms)!=("Split",):
        raise ValueError("Expected the Split treatment")
    if ticks is None:
        with np.load(out/"Split"/"training.npz") as f:
            ticks = [t for t in R.SAVES if t<=len(f["chosen"])]
    if tuple(ticks) not in (R.SEEN,R.SAVES):
        raise ValueError("Incomplete schedule")
    with np.load(previous/"stream.npz") as f:
        labels = f["labels"][:ticks[-1]]
    np.testing.assert_array_equal(labels,(np.arange(ticks[-1])//1000)%4)
    runs = [policy(out if k=="Split" else buffer,k,ticks,labels) for k in POLICIES]
    return SimpleNamespace(number=329,runs=runs,labels=labels,ticks=ticks,cases=R.examples(),
                           frames=np.load(previous/"frames.npy",mmap_mode="r"))


def event(data,t):
    p = Page()
    text = p.text
    i = t-1
    title(p,data,"CENTER TO PREDICTOR",f"Tick {t:,}   ·   {R.WORLDS[data.labels[i]]}",
          "Which center wins, and which slot learns?")
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        step = i+offset
        code = data.labels[step] if step>=0 else 3
        panel(p,x,98,74,data.frames[step+31],GOOD if code==data.labels[i] else NOTE)
        text(x,193,R.WORLDS[code],15,NOTE,True,"mm")
    text(28,231,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,231,"8 observed targets",15,INK,True,"rm")
    left = max(0,i-63)
    for x,s in ((212,"Center"),(390,"Destination"),(568,"Learning"),(794,f"Updates {left+1:,}–{t:,}")):
        text(x,273,s,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 319+j*57
        text(28,y,run.name,16,HUES[j],True)
        for x,count,current in ((212,len(run.mapping),run.raw[i]),(390,run.n,run.slots[i]),
                                (568,run.n,run.book.writes[i])):
            for k in range(count):
                u = x+(k-(count-1)/2)*37
                p.box(u-15,y-15,u+15,y+15,COLORS[k] if k==current else R.NEUTRAL)
                text(u,y,str(k+1),15,"white" if k==current else NOTE,True,"mm")
        for step in range(left,i+1):
            x = 923-4.07*(i-step)
            slot = run.book.writes[step]
            p.box(x,y-14,x+3.1,y+14,COLORS[slot] if slot<run.n else R.NEUTRAL)
    text(28,492,"Split sends centers 1 and 3 to slot 3. Changing centers restarts the 32-proposal wait.",17,INK,True)
    text(28,531,"Gray means no action. Updates affect the working model immediately and can still be discarded.",15,NOTE)
    text(28,568,"World labels are shown to the viewer only. Numbering is local to each bank.",15,NOTE)
    return p


def assignment(data):
    p = Page()
    text = p.text
    title(p,data,"ROUTING",f"{data.ticks[-1]:,} return ticks","Can separate histories teach one predictor?")
    text(28,103,"Split keeps four centers and three sets of private weights. Gray labels describe the opening specializations.",15,NOTE)
    for k,x in enumerate((111,355,593,835)):
        text(x,145,("A","D","Discs","E")[k],16,NOTE,True,"mm")
        slot = int(data.runs[1].mapping[k])+1
        text(x,179,f"Center {k+1}   →   Slot {slot}",16,COLORS[slot-1],True,"mm")
    text(28,228,"Confirmed updates by source world",18,INK,True)
    xs = (281,418,558,699,851)
    for x,label in zip(xs,("Admitted","Updated","Confirmed","Discarded","Visits"),strict=True):
        text(x,266,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        for k,(admitted,updates,confirmed,lost,n,total) in enumerate(run.totals):
            y = 300+j*66+k*28
            if j==1:
                p.box(20,y-14,940,y+14,PALE)
            if not k:
                text(28,y,run.name,16,HUES[j],True)
            text(149,y,R.WORLDS[k],15,INK,True)
            vals = (f"{admitted:,}",f"{updates:,}",f"{confirmed:,}",f"{lost:,}",f"{n}/{total}")
            for h,(x,v) in enumerate(zip(xs,vals,strict=True)):
                text(x,y,v,15,INK,h in (2,4),"mm")
    diff = int((data.runs[1].raw!=data.runs[2].raw).sum())
    text(28,505,f"Split and Four chose different centers on {diff:,} of {data.ticks[-1]:,} ticks, counting refusals.",16,INK,True)
    text(28,542,"Each visit needs a confirmed update via its expected center. Counts use pure 32-frame examples only.",15,NOTE)
    text(28,575,"Updates awaiting confirmation count as updates, outside the Confirmed and Discarded columns.",15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"SHARED PREDICTOR",f"Visual accuracy (%)    ·    {data.ticks[-1]:,} ticks","How much motion accuracy survives?")
    text(28,103,"Three merges A and Discs into one center. Split keeps separate centers. Four also uses separate weights.",15,NOTE)
    xs = (137,229,319,440,536,625,716,802,897)
    text(229,139,"Food by policy",16,INK,True,"mm")
    text(668,139,"Split on the other tests",16,HUES[1],True,"mm")
    text(28,169,"Tick",14,NOTE,True)
    for x,label in zip(xs,(*POLICIES,"A","D","E","A + D","D + E","Poison"),strict=True):
        text(x,169,label,14,NOTE,True,"mm")
    late = [t for t in data.ticks if t>=24000]
    step = 22 if late else 43
    for i,t in enumerate(data.ticks):
        y = 196+i*step
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        text(28,y,tick(t),14,INK,True)
        rows = [r.scores[t]["Key"]["pct"] for r in data.runs]
        vals = [r["Discs"] for r in rows]+[rows[1][k] for k in ("A","D","E","joint","DE","poison")]
        for k,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:.2f}",15,HUES[k] if k<3 else INK,k<3,"mm")
    split = data.runs[1]
    if late:
        n = sum(passes(split.scores[t]["Key"]["pct"]) for t in late)
        caption = f"Split met all targets at {n}/{len(late)} late readings."
    else:
        caption = "6k screen only. These scores cannot establish sustained performance."
    text(28,511,caption,16,INK,True)
    text(28,549,"Targets at every check from 24k    A + D ≥60%, D and E ≥80%, food ≥45%. Pairs require both answers.",15,NOTE)
    text(28,578,"1k follows A, 2k follows Discs. All late readings follow E. The table samples one phase of each late cycle.",14,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    detail = "Opening" if t==0 else f"Tick {t:,}    ·    {R.WORLDS[data.labels[t-1]]} visit"
    title(p,data,"OPEN EXAMPLES",detail,"How do the three policies predict the same scenes?")
    text(28,104,"First letter board at age 3 and first Discs history. Predictions use the working weights if the slot is active.",15,NOTE)
    xs = (155,297,440,582,724,868)
    for x,s in zip(xs,("−7","Last input",*POLICIES,"Observed"),strict=True):
        text(x,140,s,15,INK,True,"mm")
    for i,w in enumerate(R.WORLDS):
        y = 158+i*108
        text(28,y+32,w,18,INK,True)
        text(28,y+60,"+8" if w=="Discs" else "+7",15,NOTE,True)
        for x,frame in zip((xs[0],xs[1],xs[-1]),data.cases[w],strict=True):
            panel(p,x,y,78,frame,GOOD if x==xs[-1] else None)
        for x,run in zip(xs[2:-1],data.runs,strict=True):
            slot,frame = run.clips[t,w]
            panel(p,x,y,78,frame)
            p.box(x-35,y+88,x-24,y+99,COLORS[slot])
            text(x-17,y+94,f"Slot {slot+1}",14,COLORS[slot],True)
    return p


def scenes(data):
    yield assignment(data),6*FPS
    yield forecast(data,0),3*FPS
    for t in range(1,65):
        yield event(data,t),1
    yield forecast(data,1000),3*FPS
    for t in range(981,1093):
        yield event(data,t),1
    yield forecast(data,2000),4*FPS
    for t in range(1981,2045):
        yield event(data,t),1
    yield forecast(data,data.ticks[-1]),5*FPS
    yield assignment(data),7*FPS
    yield trajectory(data),10*FPS


def render(out,previous,buffer,arms=("Split",),ticks=None):
    data = read(out,previous,buffer,arms,ticks)
    save(out,(trajectory(data),assignment(data),forecast(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","previous","buffer"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Split"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
