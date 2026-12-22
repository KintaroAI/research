"""Task 00343. Explain immediate learning and delayed promotion on the return stream."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
import return_media as R
from suffix_media import panel
from synapse_media import passes, save
from veto_media import COLORS, title


SKIP, LIVE, PENDING, KEPT, LOST = range(5)
HUES = (R.NEUTRAL,"#c2851d","#664b95",GOOD,BAD)
BLOCK = 32


def ledger(writes,n,block=BLOCK):
    """Mark when each update first belongs to a pending, committed or lost block."""
    length = len(writes)
    if (writes.ndim!=1 or not length or block<=0 or not np.isin(writes,np.arange(n+1)).all()):
        raise ValueError("Unexpected writes")
    waiting,kept,lost = np.full((3,length),length+1,np.int64)
    run = np.zeros(length,np.int64)
    edges = np.r_[0,np.flatnonzero(np.diff(writes))+1,length]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        if writes[a]==n:
            continue
        run[a:b] = np.arange(1,b-a+1)
        complete = a+block*((run[a:b]-1)//block+1)
        waiting[a:b] = np.where(complete<=b,complete,length+1)
        kept[a:b] = np.where(complete+block<=b,complete+block,length+1)
        # A reading does not close a run, not even at the last tick.
        if b<length:
            lost[a:b] = np.where(complete+block>b,b+1,length+1)
    return SimpleNamespace(writes=writes,n=n,run=run,waiting=waiting,kept=kept,lost=lost)


def state(book,t,start=0):
    """Describe only updates up to tick t as they stood then, without future decisions."""
    if not 0<=start<=t<=len(book.writes):
        raise ValueError("Bad time interval")
    region = slice(start,t)
    return np.select((book.writes[region]==book.n,book.kept[region]<=t,book.lost[region]<=t,
                      book.waiting[region]<=t),(SKIP,KEPT,LOST,PENDING),LIVE)


def clocks(book,t):
    row = state(book,t)
    permanent = np.bincount(book.writes[:t][row==KEPT],minlength=book.n)
    working = np.bincount(book.writes[:t][(row==LIVE)|(row==PENDING)],minlength=book.n)
    return permanent,permanent+working


def check(folder,book,ticks):
    with np.load(folder/"0.npz") as f:
        opening = f["steps"]
    for t in ticks:
        slow,working = clocks(book,t)
        for prefix,delta in (("slow_",slow),("",working)):
            with np.load(folder/f"{prefix}{t}.npz") as f:
                np.testing.assert_array_equal(f["steps"],opening+delta)
        with np.load(folder/f"pending_{t}.npz") as f:
            expected = (int(book.writes[t-1]),int(book.run[t-1])) if t else (book.n,0)
            np.testing.assert_equal((int(f["active"]),int(f["run"])),expected)


def read(out,previous,arms=R.ARMS,ticks=None):
    if tuple(arms)!=R.ARMS:
        raise ValueError("Expected Three and Four")
    if ticks is None:
        with np.load(out/arms[0]/"training.npz") as f:
            ticks = [t for t in R.SAVES if t<=len(f["chosen"])]
    data = R.read(previous,arms,ticks,number=328)
    for control in data.runs:
        run = R.run_data(out,control.name,data.ticks,data.labels)
        for key in ("chosen","writes"):
            np.testing.assert_array_equal(getattr(control,key),getattr(run,key))
        control.buffer = run
        control.book = ledger(run.writes,run.n)
        check(out/run.name,control.book,ticks)
    return data


def band(p,book,t,y):
    start = t-96
    row = state(book,t,start)
    for i,k in enumerate(row):
        x = 147+i*8.15
        p.box(x,y-12,x+6.7,y+12,HUES[k])


def event(data,t):
    p = Page()
    text = p.text
    i = t-1
    title(p,data,"THE FIRST D TO E SWITCH",f"Tick {t:,}    ·    {R.WORLDS[data.labels[i]]}",
          "Which updates survive the switch?")
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        pos = i+offset
        panel(p,x,99,77,data.frames[pos+31],COLORS[1] if pos<3000 else GOOD)
        text(x,196,R.WORLDS[data.labels[pos]],15,INK,True,"mm")
    text(28,230,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,230,"8 observed targets",15,INK,True,"rm")
    text(28,267,"Policy",14,NOTE,True)
    text(147,267,f"Updates at ticks {t-95:,}–{t:,}    ·    one mark per tick",14,NOTE,True)
    for j,run in enumerate(data.runs):
        y = 305+j*57
        text(28,y,run.name,16,R.ARMCOLORS[j+1],True)
        band(p,run.book,t,y)
    for x,k,label in ((28,KEPT,"Committed"),(225,PENDING,"Pending"),(393,LIVE,"Partial"),(544,LOST,"Discarded"),(743,SKIP,"Skipped")):
        p.box(x,397,x+15,412,HUES[k])
        text(x+24,405,label,15,INK,True)
    # Both traces agree on this first boundary. Display the current decision only.
    book = data.runs[0].book
    slot = book.writes[i]
    who = "No update" if slot==book.n else f"Slot {slot+1} learns"
    text(28,457,f"Three    ·    {who}    ·    {book.run[i]} uninterrupted updates",17,INK,True)
    n = int((book.lost==t).sum())
    if n:
        note = f"Discarded {n} updates on this tick. The last committed weights and optimizer are restored."
    elif (book.waiting==t).any():
        note = f"A new block of 32 is pending. {(book.kept==t).sum()} earlier updates became permanent."
    else:
        note = "Working weights predict immediately. A skip or writer change cancels unconfirmed updates."
    text(28,512,note,15,NOTE)
    text(28,562,"A completed block of 32 must survive another 32 updates to become permanent.",15,NOTE)
    return p


def boundary(data):
    p = Page()
    text = p.text
    title(p,data,"THE FIRST SWITCH","Tick 3,001   ·   D gives way to E","What happens to the last 19 updates on D?")
    text(28,102,"Both banks assign slot 2 the same updates here. Each strip shows its previous 96 ticks at that moment.",15,NOTE)
    first,second = data.runs
    np.testing.assert_equal(first.writes[2904:3019],second.writes[2904:3019])
    book = first.book
    if any((a.book.lost[3000:3019]!=3020).any() for a in data.runs):
        raise ValueError("First transition no longer matches the selected interval")
    for j,t in enumerate((3000,3019,3020)):
        y = 145+j*46
        text(28,y,f"Tick {t:,}",15,INK,True)
        band(p,book,t,y)
    for x,k,label in ((28,KEPT,"Committed"),(225,PENDING,"Pending"),(393,LIVE,"Partial"),(544,LOST,"Discarded"),(743,SKIP,"Skipped")):
        p.box(x,270,x+15,285,HUES[k])
        text(x+24,278,label,15,INK,True)
    loss = book.lost==3020
    pure = int((loss&~data.mixed).sum())
    text(28,315,"At 3,019 a block closes. At 3,020 the writer pauses. Both runs roll back all 19 mixed updates",15,INK,True)
    text(28,341,f"and {pure} earlier pure D updates. The last 32 changes never reached permanent storage.",15,INK,True)
    p.box(28,365,932,366,P.GRID)
    text(28,392,"Buffered updates through this reading",17,INK,True)
    text(932,392,f"{data.ticks[-1]:,} ticks",15,NOTE,True,"rm")
    xs = (198,326,449,574,714,865)
    for x,label in zip(xs,("All","Committed","Discarded","Still live","Mixed","Mixed kept"),strict=True):
        text(x,431,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 463+j*33
        text(28,y,run.name,15,R.ARMCOLORS[j+1],True)
        row = state(run.book,data.ticks[-1])
        vals = (row!=SKIP,row==KEPT,row==LOST,(row==LIVE)|(row==PENDING),
                (row!=SKIP)&data.mixed,(row==KEPT)&data.mixed)
        for x,val in zip(xs,vals,strict=True):
            text(x,y,f"{val.sum():,}",15,INK,True,"mm")
    text(28,542,"Mixed windows contain more than one world. Mixed kept counts their committed updates only.",15,NOTE)
    text(28,575,"A completed block needs 32 more consecutive updates for confirmation. Ending a run never forces confirmation.",14,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"DELAYED COMMITMENT",f"Visual accuracy (%)   ·   {data.ticks[-1]:,} ticks",
          "Can delayed commitment protect both rules?")
    text(28,104,"Old D is the immediate-update control from vm-00327. Other columns use temporary weights while active.",15,NOTE)
    late = [t for t in data.ticks if t>=24000]
    for j,(center,run) in enumerate(zip(R.centers(data),data.runs,strict=True)):
        text(center,138,f"{run.name} slots",17,R.ARMCOLORS[j+1],True,"mm")
        for x,label in zip(np.linspace(center-165,center+165,5),("Old D","D","E","Joint","Food"),strict=True):
            text(x,168,label,14,NOTE,True,"mm")
    text(28,168,"Tick",14,NOTE,True)
    step = 22 if late else 44
    for i,t in enumerate(data.ticks):
        y = 195+step*i
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        text(28,y,tick(t),14,INK,True)
        for center,run in zip(R.centers(data),data.runs,strict=True):
            old = run.scores[t]["Key"]["pct"]
            new = run.buffer.scores[t]["Key"]["pct"]
            values = (old["D"],new["D"],new["E"],new["joint"],new["Discs"])
            for k,(x,v,minimum) in enumerate(zip(np.linspace(center-165,center+165,5),values,(80,80,80,60,45),strict=True)):
                text(x,y,f"{v:.2f}",15,(GOOD if v>=minimum else BAD) if k else NOTE,k!=0,"mm")
    for center,run in zip(R.centers(data),data.runs,strict=True):
        if late:
            n = sum(passes(run.buffer.scores[t]["Key"]["pct"]) for t in late)
            text(center,511,f"All targets met at {n}/{len(late)} late checks",16,GOOD if n==len(late) else BAD,True,"mm")
        else:
            text(center,480,"6k screen only",16,NOTE,True,"mm")
    text(28,548,"Green meets target    Joint A + D ≥60%, D and E ≥80%, food ≥45%. Late checks begin at 24k.",15,NOTE)
    text(28,578,"Joint needs both conflicting letters correct at +7. Food is scored at +8. Writer assignments are identical.",14,NOTE)
    return p


def forecast(data,t,world="D"):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"After {t:,} ticks",f"Rule {world} on the same board")
    text(28,105,"First letter board at age 3. Each slot number shows the visual choice. The table covers all open examples.",15,NOTE)
    names = ("Three old","Three buffer","Four old","Four buffer")
    runs = [r for a in data.runs for r in (a,a.buffer)]
    xs = (91,247,402,557,712,869)
    for x,label in zip(xs,("Last input",*names,"Observed +7"),strict=True):
        text(x,149,label,15,INK,True,"mm")
    panel(p,xs[0],178,106,data.cases[world][1])
    panel(p,xs[-1],178,106,data.cases[world][2],GOOD)
    for x,run in zip(xs[1:-1],runs,strict=True):
        slot,frame = run.clips[t,world]
        panel(p,x,178,106,frame)
        text(x,312,f"Slot {slot+1}",16,COLORS[slot],True,"mm")
    p.box(28,341,932,342,P.GRID)
    xs = (236,344,453,559,665,772,878)
    text(28,378,"Accuracy (%)",15,INK,True)
    for x,label in zip(xs,("A","D","E","A + D","Food","Poison","D + E"),strict=True):
        text(x,378,label,15,NOTE,True,"mm")
    for i,(name,run) in enumerate(zip(names,runs,strict=True)):
        y = 412+i*35
        if i%2:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,name,15,INK,True)
        row = run.scores[t]["Key"]["pct"]
        for x,key in zip(xs,("A","D","E","joint","Discs","poison","DE"),strict=True):
            text(x,y,f"{row[key]:.2f}",15,INK,bool(i%2),"mm")
    text(28,570,"Old keeps every update. Buffer commits only confirmed changes. Pair scores require both answers correct.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,3000),5*FPS
    for t in range(2960,3056):
        yield event(data,t),2*FPS if t in (3000,3019,3020) else 2
    yield forecast(data,6000),5*FPS
    yield boundary(data),9*FPS
    if data.ticks[-1]>6000:
        yield forecast(data,data.ticks[-1]),4*FPS
    yield forecast(data,data.ticks[-1],"E"),4*FPS
    yield trajectory(data),9*FPS


def render(out,previous,arms=R.ARMS,ticks=None):
    data = read(out,previous,arms,ticks)
    pages = trajectory(data),boundary(data),forecast(data,data.ticks[-1])
    save(out,pages,scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--previous",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=R.ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
