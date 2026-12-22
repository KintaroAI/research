"""Task 00350. Follow the pending snapshot through a short visit and a switch."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
import fresh_media as F
import interleave_media as I
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_media import passes, save
from veto_media import COLORS, title


HUES = (NOTE,"#6744a0")


def ledger(writes):
    """Snapshots after 8, 40, 72, ... updates are confirmed at 32, 64, 96, ... ."""
    book = B.ledger(writes,3)
    n = len(writes)
    edges = np.r_[0,np.flatnonzero(np.diff(writes))+1,n]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        if writes[a]==3:
            continue
        step = book.run[a:b]
        take = a+8+32*((step+23)//32)
        promote = take+24
        book.waiting[a:b] = np.where(take<=b,take,n+1)
        book.kept[a:b] = np.where(promote<=b,promote,n+1)
        book.lost[a:b] = np.where((promote>b)&(b<n),b+1,n+1)
    return book


def attach(run,labels):
    run.stats = F.coverage(labels,run.book)
    run.short = [v for v in I.visits(labels,run.book) if v.duration==96]
    run.reached = sum(v.kept>0 for v in run.short)
    return run


def read(out,interleave,ticks=None):
    folder = out/"Offset"
    with np.load(folder/"training.npz") as f:
        writes = f["chosen"]
    if ticks is None:
        ticks = [t for t in I.SAVES if t<=len(writes)]
    if tuple(ticks) not in (I.EARLY,I.SAVES) or ticks[-1]!=len(writes):
        raise ValueError("Incomplete schedule")
    frames,labels = F.recording(interleave/"Jitter",len(writes))
    control = F.policy(interleave,"Jitter",labels,ticks)
    np.testing.assert_array_equal(writes,control.book.writes)
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["chosen"],control.keys)
    book = ledger(writes)
    B.check(folder,book,ticks)
    scores,clips = F.readings(out,"Offset",ticks)
    variant = SimpleNamespace(name="Offset",book=book,scores=scores,clips=clips,first=control.first)
    runs = [attach(x,labels) for x in (control,variant)]
    return SimpleNamespace(number=335,frames=frames,labels=labels,runs=runs,ticks=ticks,
                           cases=R.examples(),first=control.short[0],audit=audit(out))


def band(p,book,start,t,y):
    """At a pause, immediately show all lost work. Never color a future update."""
    states = B.state(book,t,start-1)
    for j,state in enumerate(states):
        x = 142+6.65*j
        p.box(x,y-12,x+5.6,y+12,B.HUES[state])
    return states


def detail(data,t):
    p = Page()
    text = p.text
    v = data.first
    code = data.labels[t-1]
    title(p,data,"FIRST 96-TICK VISIT",f"Tick {t:,}    ·    {R.WORLDS[code]}","Which temporary updates survive the switch?")
    for j,offset in enumerate(range(-28,1,4)):
        i = t-1+offset
        x = 80+j*111+(20 if j>=6 else 0)
        world = data.labels[i]
        panel(p,x,99,74,data.frames[i],I.WORLD[world])
        text(x,195,R.WORLDS[world],14,INK,True,"mm")
    text(28,226,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,226,"8 observed targets",15,INK,True,"rm")
    control = data.runs[0]
    writer = int(control.book.writes[t-1])
    text(28,267,"Writing slot",15,INK,True)
    for k in range(3):
        x = 157+39*k
        p.box(x-15,252,x+15,282,COLORS[k] if k==writer else R.NEUTRAL)
        text(x,267,str(k+1),15,"white" if k==writer else NOTE,True,"mm")
    text(294,267,F.status(control,t),15,INK,True)
    text(932,267,f"Consecutive updates    {control.book.run[t-1]:,}",15,INK,True,"rm")
    end = v.end+22
    text(142,314,f"Ticks {v.start:,}–{v.end:,}    ·    one square per tick",14,NOTE,True)
    text(926,314,f"to {end:,}",14,NOTE,True,"rm")
    for j,run in enumerate(data.runs):
        y = 350+47*j
        text(28,y,run.name,16,HUES[j],True)
        p.box(142,y-14,142+6.65*(end-v.start+1),y+14,PALE)
        band(p,run.book,v.start,t,y)
    edge = 142+6.65*96
    p.box(edge-2,326,edge+1,418,INK)
    for j,label in enumerate(("Paused","Live","Pending","Confirmed","Discarded")):
        x = 28+j*179
        p.box(x,443,x+17,460,B.HUES[j])
        text(x+27,452,label,15,NOTE,True)
    text(28,505,"Jitter saves after 32 updates and confirms after 64. Offset saves after 8 and confirms after 32.",16,INK,True)
    text(28,544,"Both repeat every 32 updates. The vertical mark ends the visit. A writer change discards unconfirmed updates.",14,NOTE)
    text(28,578,"Display labels help the viewer. The two learners see the same frames and write to the same slots.",14,NOTE)
    return p


def summaries(data):
    p = Page()
    text = p.text
    title(p,data,"SHORT VISITS",f"{data.ticks[-1]:,} ticks","How much of each 96-tick visit becomes permanent?")
    text(28,105,"Only updates from 32-frame windows inside a visit count here. The final column allows later confirmation.",15,NOTE)
    xs = (110,262,407,551,711,867)
    for x,label in zip(xs,("Starts","World","Applied","Jitter kept","Offset by end","Offset kept"),strict=True):
        text(x,147,label,14,NOTE,True,"mm")
    a,b = data.runs
    for i,(v,w) in enumerate(zip(a.short,b.short,strict=True)):
        y = 182+i*(24 if len(a.short)>4 else 45)
        if i%2:
            p.box(20,y-11,940,y+11,PALE)
        applied = np.sum(a.book.writes[v.start+30:v.end]<3)
        for j,(x,value) in enumerate(zip(xs,(f"{v.start:,}",R.WORLDS[v.world],applied,v.kept,w.by_end,w.kept),strict=True)):
            text(x,y,str(value),15,INK if j<4 else HUES[1],j==5,"mm")
    text(28,489,f"Visits retaining a pure update    Jitter {a.reached}/{len(a.short)}    ·    Offset {b.reached}/{len(b.short)}",17,INK,True)
    text(28,534,f"All mixed updates    {a.stats[0,4]:,} applied    ·    {a.stats[1,4]:,} confirmed by Jitter    ·    {b.stats[1,4]:,} by Offset",15,NOTE)
    text(28,576,"The full 48k test requires a confirmed pure update in at least 10 of 12 short visits and no confirmed mixed updates.",14,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"ACCURACY",f"{data.ticks[-1]:,} ticks    ·    percent","Do the extra confirmed updates help prediction?")
    text(28,104,"Both use the same nearest visual key. Auto is a diagnostic reader that compares errors on observed frames.",15,NOTE)
    late = [t for t in data.ticks if t>=24000]
    text(28,168,"Tick",14,NOTE,True)
    for j,run in enumerate(data.runs):
        xs = np.linspace(134+425*j,470+425*j,5)
        text(xs[2],136,run.name,16,HUES[j],True,"mm")
        for x,label in zip(xs,("D","E","Food","A + D","Auto pair"),strict=True):
            text(x,168,label,14,HUES[j],True,"mm")
        for i,t in enumerate(data.ticks):
            y = 195+i*(21 if late else 37)
            if i%2:
                p.box(xs[0]-39,y-10,xs[-1]+39,y+10,PALE)
            if not j:
                text(28,y,tick(t),14,NOTE,True)
            row = run.scores[t]
            vals = [row["Key"]["pct"][k] for k in ("D","E","Discs","joint")]+[row["Auto"]["pct"]["joint"]]
            for k,(x,v) in enumerate(zip(xs,vals,strict=True)):
                text(x,y,f"{v:.2f}",15,HUES[j],k==3,"mm")
    if late:
        means = [{k:np.mean([r.scores[t]["Key"]["pct"][k] for t in late]) for k in
                  ("D","E","Discs","poison","joint")} for r in data.runs]
        x,y = means
        diffs = "    ".join(f"{label} {y[k]-x[k]:+.2f}" for label,k in zip(("D","E","Food","Poison","A + D"),x,strict=True))
        text(28,523,"Late mean changes in points",15,INK,True)
        text(932,523,diffs,15,HUES[1],True,"rm")
        hits = sum(passes(data.runs[1].scores[t]["Key"]["pct"]) for t in late)
        text(28,556,f"Offset met all four floors on {hits}/{len(late)} late checks. No late mean above may fall by more than one point.",15,NOTE)
    else:
        text(28,531,"The short screen ends at 16k. Long-term comparisons need seven readings from 24k to 48k.",15,NOTE)
    text(28,583,"Late floors    A + D ≥60%    ·    D and E ≥80%    ·    food ≥45%. The paired score requires both letters right.",14,NOTE)
    return p


def audit(out):
    return json.loads((out/"timing.json").read_text())["results"]


def risk(data):
    p = Page()
    text = p.text
    title(p,data,"TIMING AUDIT","Six archived 48k traces","Could an earlier snapshot retain mixed updates?")
    text(28,106,"Each column counts mixed windows that would become permanent under the indicated snapshot schedule.",15,NOTE)
    xs = (283,463,643,823)
    methods = ("Standard","Half","Offset8","Offset16")
    for x,s,r in zip(xs,("Jitter rule","Half blocks","Offset","Later copy"),("32 → 64","16 → 32","8 → 32","16 → 32"),strict=True):
        text(x,151,s,16,INK,True,"mm")
        text(x,181,r,15,NOTE,True,"mm")
    text(28,181,"Trace",15,NOTE,True)
    for j,name in enumerate(("Fixed","Shuffled","Jitter","Loaded","Empty","Three")):
        y = 218+j*35
        if j%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,name,15,INK,True)
        for x,k in zip(xs,methods,strict=True):
            n = data.audit[name][k]["mixed"]
            text(x,y,str(n),16,BAD if n else GOOD,True,"mm")
    text(28,439,"Pure updates retained from all twelve short visits on Jitter",16,INK,True)
    for x,k in zip(xs,methods,strict=True):
        text(x,476,str(data.audit["Jitter"][k]["short_pure"]),17,INK,True,"mm")
    text(28,520,"Arrows show the first snapshot and first confirmation in consecutive updates. Half repeats every 16, others every 32.",14,NOTE)
    text(28,555,"Only the original Jitter rule and Offset were compared in training here. The other columns reuse writer timing.",14,NOTE)
    text(28,583,"These schedules guided the choice of offset. A clean count cannot guarantee safety on new streams.",14,NOTE)
    return p


def scenes(data):
    v = data.first
    yield detail(data,v.start),4*FPS
    for t in range(v.start+1,v.end+23):
        yield detail(data,t),2
    yield detail(data,v.end+22),4*FPS
    yield summaries(data),8*FPS
    yield risk(data),8*FPS
    yield F.forecast(data,data.ticks[-1]),5*FPS
    yield trajectory(data),10*FPS


def render(out,interleave,ticks=None):
    data = read(out,interleave,ticks)
    save(out,(summaries(data),risk(data),trajectory(data)),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","interleave"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
