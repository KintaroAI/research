"""Task 00348. Compare order, visit duration, key allocation and reader choice."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
import fresh_media as F
from interleave_inputs import ARMS, SAVES
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_media import passes, save
from veto_media import COLORS, title


HUES = (NOTE,"#6744a0","#8e4816")
WORLD = ("#2e5394","#177763","#ac5417","#873e71")
EARLY = tuple(t for t in SAVES if t<=16000)


def visits(labels,book):
    """Count final and immediate confirmations by source visit, excluding mixed windows."""
    if len(labels)!=len(book.writes) or not len(labels) or not np.isin(labels,np.arange(4)).all():
        raise ValueError("Missing visit assignments")
    edges = np.r_[0,np.flatnonzero(np.diff(labels))+1,len(labels)]
    rows = []
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        times = book.kept[a+31:b]
        rows.append(SimpleNamespace(start=a+1,end=b,world=int(labels[a]),duration=b-a,
                                    by_end=int((times<=b).sum()),kept=int((times<=len(labels)).sum())))
    return rows


def grouped(run):
    result = []
    for duration in sorted({v.duration for v in run.visits}):
        entries = [v for v in run.visits if v.duration==duration]
        result.append((duration,len(entries),sum(v.kept==0 for v in entries),sum(v.kept for v in entries)))
    return result


def read(out,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected order and duration controls")
    if ticks is None:
        with np.load(out/arms[0]/"training.npz") as f:
            ticks = [t for t in SAVES if t<=len(f["chosen"])]
    if tuple(ticks) not in (EARLY,SAVES):
        raise ValueError("Incomplete schedule")
    runs = []
    for name in arms:
        frames,labels = F.recording(out/name,ticks[-1])
        run = F.policy(out,name,labels,ticks)
        run.frames,run.labels = frames,labels
        run.visits = visits(labels,run.book)
        np.testing.assert_equal(sum(v.kept for v in run.visits),run.stats[1,:4].sum())
        runs.append(run)
    fixed,shuffled,jitter = runs
    np.testing.assert_equal([v.world for v in shuffled.visits],[v.world for v in jitter.visits])
    for run in runs:
        for i in range(0,len(run.visits),4):
            group = run.visits[i:i+4]
            expected = [96,504,1400,2000] if run is jitter else [1000]*4
            if sorted(v.world for v in group)!=list(range(4)) or sorted(v.duration for v in group)!=expected:
                raise ValueError("Unexpected visit schedule")
        np.testing.assert_array_equal(np.bincount(run.labels,minlength=4),[ticks[-1]//4]*4)
    return SimpleNamespace(number=333,ticks=ticks,runs=runs,cases=R.examples())


def scores(data):
    p = Page()
    text = p.text
    title(p,data,"VISUAL ACCURACY",f"{data.ticks[-1]:,} ticks   ·   percent","Do different visit schedules change retention?")
    text(28,103,"Fixed and Shuffled use 1,000 ticks per visit. Jitter follows Shuffled’s order with lengths from 96 to 2,000 ticks.",15,NOTE)
    late = [t for t in data.ticks if t>=24000]
    text(28,165,"Tick",14,NOTE,True)
    for j,run in enumerate(data.runs):
        x = 126+288*j
        text(x+97,135,run.name,17,HUES[j],True,"mm")
        for k,w in enumerate(("A + D","D","E","Food")):
            text(x+k*65,165,w,14,HUES[j],True,"mm")
        for i,t in enumerate(data.ticks):
            y = 190+(21 if late else 37)*i
            if i%2:
                p.box(x-32,y-10,x+227,y+10,PALE)
            if j==0:
                text(28,y,tick(t),14,INK,True)
            row = run.scores[t]["Key"]["pct"]
            for k,w in enumerate(("joint","D","E","Discs")):
                text(x+k*65,y,f"{row[w]:.2f}",14,HUES[j],k==0,"mm")
        if late:
            n = sum(passes(run.scores[t]["Key"]["pct"]) for t in late)
            label = f"{n}/{len(late)} late checks passed"
        else:
            row = run.scores[16000]["Key"]["pct"]
            ok = min(row["D"],row["E"])>=30 and row["Discs"]>=40
            label = "Passed 16k screen" if ok else "Missed 16k screen"
        text(x+97,514,label,15,HUES[j],True,"mm")
    if late:
        text(28,549,"Each check from 24k needs A + D ≥60%, D and E ≥80% and food ≥45%. The table uses visual selection only.",15,NOTE)
    else:
        text(28,549,"The 16k screen needs D and E ≥30% and food ≥40%. Each world has been visible for 4,000 ticks by then.",15,NOTE)
    text(28,579,"A + D counts conflicting positions where both letters are right. Letters use +7 and food uses +8.",14,NOTE)
    return p


def setup(data):
    p = Page()
    text = p.text
    title(p,data,"ROUTING AND UPDATES",f"{data.ticks[-1]:,} ticks","What gets stored after a short visit?")
    text(28,105,"The first four visits in order, with durations in ticks. Each router starts empty and opens at most four keys.",15,NOTE)
    for j,run in enumerate(data.runs):
        y = 144+j*33
        text(28,y,run.name,16,HUES[j],True)
        for k,v in enumerate(run.visits[:4]):
            x = 234+k*198
            p.box(x-94,y-14,x+94,y+14,WORLD[v.world])
            text(x,y,f"{R.WORLDS[v.world]}    {v.duration:,}",15,"white",True,"mm")
    text(28,258,"Key opening tick → slot",16,INK,True)
    text(537,258,"Confirmed updates by source",16,INK,True)
    xs = (176,270,363,456,566,645,723,801,889)
    for x,label in zip(xs,("Key 1","Key 2","Key 3","Key 4",*R.WORLDS,"Mixed"),strict=True):
        text(x,291,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 322+j*31
        text(28,y,run.name,15,HUES[j],True)
        values = [f"{t:,} → {int(k)+1}" if t>0 else "—" for t,k in zip(run.first,run.final,strict=True)]
        values.extend(f"{v:,}" for v in run.stats[1])
        for x,s in zip(xs,values,strict=True):
            text(x,y,s,14,INK,False,"mm")
    text(28,428,"Visits with no confirmed pure update",16,INK,True)
    entries = [(run.name,d,n,missed) for run in data.runs for d,n,missed,_ in grouped(run)]
    for i,(arm,d,n,missed) in enumerate(entries):
        x = 28+i*152
        p.box(x,453,x+143,524,PALE)
        text(x+71,472,f"{arm} {d:,}",14,HUES[ARMS.index(arm)],True,"mm")
        text(x+71,503,f"{missed} / {n}",17,INK,True,"mm")
    text(28,551,"A pure window spans one world for 32 frames. A confirmed update counts toward its source visit, even if delayed.",14,NOTE)
    text(28,578,"Slot numbers are local to each run. Two familiar keys may share their weights. A dash means the key never opened.",14,NOTE)
    return p


def readers(data,t):
    p = Page()
    text = p.text
    title(p,data,"RETRIEVAL DIAGNOSTIC",f"Tick {t:,}   ·   percent","Is a skill missing or does the reader miss it?")
    text(28,104,"Visual picks the closest key. Auto uses past prediction errors. Each forced column uses one slot for every case.",15,NOTE)
    xs = (245,338,431,524,617,815)
    for x,label in zip(xs,("Visual","Auto","Force 1","Force 2","Force 3","Visual reads   1 / 2 / 3"),strict=True):
        text(x,144,label,14,NOTE,True,"mm")
    for i,run in enumerate(data.runs):
        row = run.scores[t]
        for j,w in enumerate(R.WORLDS):
            y = 178+121*i+j*27
            if j%2:
                p.box(20,y-12,940,y+12,PALE)
            if not j:
                text(28,y,run.name,15,HUES[i],True)
            text(137,y,"Food" if w=="Discs" else w,15,INK,True)
            for x,k in zip(xs[:5],("Key","Auto",*F.FORCED),strict=True):
                text(x,y,f"{row[k]['pct'][w]:.2f}",15,HUES[i] if k=="Key" else INK,k=="Key","mm")
            counts = " / ".join(map(str,row["Key"]["choice"][w]))
            text(xs[-1],y,counts if np.any((run.first>0)&(run.first<=t)) else "Base",15,INK,False,"mm")
    text(28,542,"Each letter rule has 896 open histories. Discs has 1,024. Higher scores under a forced slot suggest a routing cost.",14,NOTE)
    text(28,576,"Auto and forcing are evaluation controls only. They do not change training or the visual scores.",14,NOTE)
    return p


def event(data,t):
    p = Page()
    text = p.text
    title(p,data,"FIRST ROUND",f"Tick {t:,} / 4,000","When does each new key start learning?")
    text(28,106,"The latest frame is visible. Color marks the current key and any actual slot update on this tick.",15,NOTE)
    for x,label in ((190,"Frame"),(356,"Key"),(553,"Learning slot"),(774,"Decision")):
        text(x,146,label,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 201+125*j
        text(28,y-15,run.name,16,HUES[j],True)
        code = run.labels[t-1]
        text(28,y+12,R.WORLDS[code],16,WORLD[code],True)
        panel(p,190,y-35,70,run.frames[t-1],WORLD[code])
        for x,n,selected in ((356,4,run.keys[t-1]),(553,3,run.book.writes[t-1])):
            for k in range(n):
                u = x+(k-(n-1)/2)*39
                exists = n==3 or 0<=run.first[k]<=t
                p.box(u-15,y-15,u+15,y+15,COLORS[k] if selected==k else R.NEUTRAL if exists else PALE)
                text(u,y,str(k+1) if exists else "–",15,"white" if selected==k else NOTE,True,"mm")
        text(774,y,F.status(run,t),17,INK,True,"mm")
        for v in run.visits[:4]:
            x0,x1 = 28+904*(v.start-1)/4000,28+904*v.end/4000
            p.box(x0,y+48,x1-1,y+67,WORLD[v.world])
            text((x0+x1)/2,y+58,R.WORLDS[v.world],13,"white",True,"mm")
        x = 28+904*(t-.5)/4000
        p.box(x-3,y+42,x+3,y+73,INK)
        p.box(x-1,y+44,x+1,y+71,"white")
    run = data.runs[-1]
    short = next(v for v in run.visits if v.duration==96)
    if short.start<=t<=short.end+8:
        updates = np.count_nonzero(run.book.writes[short.start-1:min(t,short.end)]<3)
        confirmed = np.count_nonzero(run.book.kept[short.start-1:short.end]<=t)
        text(28,550,f"Jitter    ·    {R.WORLDS[short.world]} visit of 96 ticks    ·    {updates} updates applied    ·    {confirmed} confirmed so far",15,INK,True)
    else:
        text(28,550,"A dash means no key yet. A new key needs 32 compatible requests. Updates can still roll back.",15,NOTE)
    text(28,579,"Timelines are proportional to visit length. World labels are for viewers only. Slot numbers are local.",14,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    title(p,data,"EXAMPLES",f"Tick {t:,}","What does the selected predictor see and forecast?")
    text(28,106,"First board per letter rule at age 3 and first Discs history. Visual selection uses only the observed history.",15,NOTE)
    xs = (145,299,445,591,735,879)
    for x,s in zip(xs,("−7","Last input",*ARMS,"Observed"),strict=True):
        text(x,143,s,15,INK,True,"mm")
    for i,w in enumerate(R.WORLDS):
        y = 161+i*108
        text(28,y+29,w,17,INK,True)
        text(28,y+57,"+8" if w=="Discs" else "+7",15,NOTE,True)
        for x,image in zip((xs[0],xs[1],xs[-1]),data.cases[w],strict=True):
            panel(p,x,y,76,image,GOOD if x==xs[-1] else None)
        for x,run in zip(xs[2:-1],data.runs,strict=True):
            slot,image = run.clips[t,w]
            panel(p,x,y,76,image)
            known = np.any((run.first>0)&(run.first<=t))
            text(x,y+94,f"Slot {slot+1}" if known else "Base",14,COLORS[slot] if known else NOTE,True,"mm")
    return p


def timeline(data):
    """Show regular samples plus all opening events, zooming in on the first short visit."""
    short = next(v for v in data.runs[-1].visits if v.duration==96)
    openings = {int(t) for run in data.runs for t in run.first if 0<t<=4000}
    ticks = set(range(1,4001,32))|openings|{4000}
    ticks.update(range(max(1,short.start-8),min(4000,short.end+8)+1))
    return [(t,5 if t in openings else 1) for t in sorted(ticks)]


def scenes(data):
    yield forecast(data,0),3*FPS
    for t,duration in timeline(data):
        yield event(data,t),duration
    yield setup(data),8*FPS
    yield readers(data,16000),6*FPS
    yield forecast(data,data.ticks[-1]),5*FPS
    if data.ticks[-1]>16000:
        yield readers(data,data.ticks[-1]),6*FPS
    yield scores(data),8*FPS


def render(out,arms=ARMS,ticks=None):
    data = read(out,arms,ticks)
    save(out,(scores(data),setup(data),readers(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
