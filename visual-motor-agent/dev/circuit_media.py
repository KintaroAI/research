"""Task 00353. Track key proposals, live updates and permanent forecasts through every switch."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import passes, save
from trace_train import original
from veto_media import COLORS, REFUSED, title


WORLDS = (*R.WORLDS,COURT)
# The familiar key has no trainable destination.
KEY = np.array([0,0,2,3,1])
SLOT = np.array([3,0,1,2])
VISIT = 800


def trace(labels,keys,writes,prefix):
    """Attribute a write to its source example, even if it is confirmed in a later visit."""
    if (labels.ndim!=1 or not len(labels) or labels.shape!=keys.shape or keys.shape!=writes.shape or
            not (labels<5).all() or not ((keys<4)|(keys==REFUSED)).all()):
        raise ValueError("Invalid assignment trace")
    if not ((writes==3)|(writes==np.r_[SLOT,3][np.minimum(keys,4)])).all():
        raise ValueError("Update disagrees with key")
    starts = np.arange(0,len(labels),VISIT)
    incoming = labels[starts]
    outgoing = np.r_[4,incoming[:-1]]
    if np.any(incoming==outgoing) or not np.array_equal(np.repeat(incoming,VISIT)[:len(labels)],labels):
        raise ValueError("Expected a change at the start of every visit")
    book = B.ledger(np.r_[prefix,writes],3)
    status = B.state(book,len(book.writes),len(prefix))
    mixed = np.arange(len(labels))%VISIT<31
    matrix = np.zeros((5,5,3),int)
    count = []
    for start,a,b in zip(starts,outgoing,incoming,strict=True):
        window = slice(start,start+31)
        n = int((writes[window]<3).sum())
        matrix[a,b] += (1,n,int((status[window]==B.KEPT).sum()))
        count.append(n)
    return SimpleNamespace(labels=labels,keys=keys,writes=writes,status=status,mixed=mixed,
                           matrix=matrix,starts=starts,incoming=incoming,outgoing=outgoing,
                           count=np.array(count))


def read(out,relative,discs,arms=("Cede",),ticks=None):
    if tuple(arms)!=("Cede",):
        raise ValueError("Expected one Cede bank")
    folder = out/"Cede"
    with np.load(folder/"selection.npz") as f:
        if ticks is None:
            ticks = f["ticks"].tolist()
        if tuple(ticks) not in (C.SAVES,C.SHORT) or f["cede"].any() or not (f["mapping"]==SLOT).all():
            raise ValueError("Unexpected checkpoints or key mapping")
        np.testing.assert_array_equal(ticks,f["ticks"])
        keys,writes = f["chosen"],f["writes"]
        routes = {w:f[w+"_route"] for w in WORLDS}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"],writes)
    frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    with np.load(out/"stream.npz") as f, np.load(relative/"Cede"/"training.npz") as old:
        data = trace(f["labels"][:ticks[-1]],keys,writes,old["chosen"])
    data.number,data.ticks,data.frames = 338,ticks,frames
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    data.truth = R.examples()
    history,future = first_case()
    data.truth[COURT] = history[-8],history[-1],future[-1]
    data.scores,data.samples = {},{}
    for j,t in enumerate(ticks):
        for mode,stem in (("",""),("permanent_","slow_")):
            row = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            data.scores[t,mode] = row
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = [*f["values"],base]
            for world,route in routes.items():
                np.testing.assert_array_equal(np.bincount(route[j],minlength=4),row["choice"][world])
                if t not in (0,6000,ticks[-1]):
                    continue
                index,sample,h = (0,0,7) if world in ("Discs",COURT) else (384,1,6)
                slot = int(route[j,index])
                with np.load(out/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                    data.samples[t,mode,world] = slot,f[world+"_sample"][sample,h]
    data.before = json.loads((relative/"Cede"/"score_0.json").read_text())["Key"]
    data.copy = json.loads((folder/"score_0.json").read_text())["Copy"]
    return data


def examples(d):
    """In visit order, show the first arrival and the first maximum mixed-write switch into each world."""
    chosen = {0}
    for world in np.unique(d.incoming):
        visits = np.flatnonzero(d.incoming==world)
        chosen.add(int(visits[d.count[visits].argmax()]))
    return sorted(chosen)


def event(d,visit,offset):
    p = Page()
    text = p.text
    a,b = d.outgoing[visit],d.incoming[visit]
    i = d.starts[visit]+offset
    title(p,d,"SWITCHES",f"Tick {i+1:,}   ·   visit {visit+1}",f"{WORLDS[a]} → {WORLDS[b]}     ·     {offset+1} ticks since the change")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        old = offset+delta<0
        x = 78+111*j+(20 if j>=6 else 0)
        panel(p,x,100,77,d.frames[31+i+delta],NOTE if old else GOOD)
        text(x,198,WORLDS[a if old else b],14,NOTE if old else GOOD,True,"mm")
    text(28,235,"6 snapshots of 24 observed frames",15,INK,True)
    text(932,235,"First and last of 8 targets",15,INK,True,"rm")
    for y,name,n,active in ((292,"Selected key",4,d.keys[i]),(353,"Updating slot",3,d.writes[i])):
        text(28,y,name,16,INK,True)
        for k in range(n):
            x = 229+k*49
            color = COLORS[SLOT[k] if n==4 else k]
            p.box(x-17,y-17,x+17,y+17,color if k==active else R.NEUTRAL)
            text(x,y,str(k+1),16,"white" if k==active else NOTE,True,"mm")
    key = int(d.keys[i])
    dest = "Refused" if key==REFUSED else "Fixed base" if key==0 else C.location(SLOT[key])
    text(467,292,f"Destination    {dest}",16,INK,True)
    state = ("Skipped","Still live","Pending","Confirmed","Discarded")[d.status[i]]
    text(467,353,f"Write at study end    {state}",16,B.HUES[d.status[i]] if d.status[i] else NOTE,True)
    text(28,422,"Mixed window" if d.mixed[i] else "Single world",16,NOTE if d.mixed[i] else GOOD,True)
    text(222,422,"The first 31 windows contain frames from both worlds. Labels are for display only.",15,INK)
    text(28,485,"Key 1 selects the fixed base. Keys 2, 3 and 4 can train slots 1, 2 and 3 after 32 consecutive proposals.",15,NOTE)
    text(28,549,"Shown in order    ·    opening switch and first visit to each world with its most mixed updates.",15,NOTE)
    return p


def flow(d):
    p = Page()
    text = p.text
    title(p,d,"WRITES",f"Through tick {len(d.labels):,}","Which switches allow learning on mixed windows?")
    xs = np.linspace(213,916,7)
    for x,s in zip(xs,("Pure","Key miss","Refused","Writes","Wrong slot","Kept","Lost"),strict=True):
        text(x,119,s,14,NOTE,True,"mm")
    for k,w in enumerate(WORLDS):
        mask = (d.labels==k)&~d.mixed
        keys,writes,status = d.keys[mask],d.writes[mask],d.status[mask]
        vals = (len(keys),((keys!=REFUSED)&(keys!=KEY[k])).sum(),(keys==REFUSED).sum(),
                (writes<3).sum(),((writes<3)&(writes!=SLOT[KEY[k]])).sum(),
                (status==B.KEPT).sum(),(status==B.LOST).sum())
        y = 153+30*k
        if k%2:
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,w,15,INK,True)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,307,"Pure windows only. A and Discs share the fixed base. Kept and lost exclude updates still live or pending.",14,NOTE)
    text(28,354,"From ↓     To →",16,INK,True)
    xs = np.linspace(250,873,5)
    for x,w in zip(xs,WORLDS,strict=True):
        text(x,354,w,15,NOTE,True,"mm")
    for i,w in enumerate(WORLDS):
        y = 387+28*i
        text(28,y,w,15,INK,True)
        for x,(n,total,kept) in zip(xs,d.matrix[i],strict=True):
            text(x,y,f"{n}  /  {total}  /  {kept}" if n else "—",15,BAD if kept else INK if total else NOTE,True,"mm")
    text(28,541,"Each cell counts switches   /   mixed writes   /   mixed writes kept. The first switch comes from Breakout.",14,INK,True)
    n,total,kept = d.matrix.sum((0,1))
    text(28,577,f"{n} switches    ·    {total} mixed updates    ·    {kept} confirmed    ·    Wrong keys are counted separately from refusals.",14,NOTE)
    return p


def forecasts(d,t):
    p = Page()
    text = p.text
    title(p,d,"FORECASTS",f"Tick {t:,}","Which predictions depend on unconfirmed updates?")
    xs = np.linspace(218,870,5)
    for x,w in zip(xs,WORLDS,strict=True):
        h = 8 if w in ("Discs",COURT) else 7
        text(x,110,f"{w}   +{h}",15,INK,True,"mm")
        _,last,target = d.truth[w]
        slot,live = d.samples[t,"",w]
        _,slow = d.samples[t,"permanent_",w]
        for j,im in enumerate((last,live,slow,target)):
            panel(p,x,139+93*j,77,im,COLORS[slot] if j in (1,2) else NOTE)
        text(x,517,C.location(slot),15,COLORS[slot],True,"mm")
    for i,name in enumerate(("Last input","Live","Permanent","Observed","Reader")):
        text(28,177+i*93 if i<4 else 517,name,15,INK,True)
    text(28,566,"First letter board at age 3 and first motion histories. The same visual reader selects both forecasts.",15,NOTE)
    return p


def accuracy(d,mode=""):
    p = Page()
    text = p.text
    title(p,d,"ACCURACY    /    "+("PERMANENT" if mode else "LIVE"),"Open histories    ·    percent",
          "Can the five skills survive repeated switches?")
    text(28,109,"Late floors    ·    A + D ≥60%, D and E ≥80%, food ≥45% and paddle ≥70%. Red marks a missed floor.",15,NOTE)
    text(28,157,"Tick",14,NOTE,True)
    xs = np.linspace(168,898,8)
    for x,label in zip(xs,("A","D","E","A + D","Food","Poison","Paddle","Ball"),strict=True):
        text(x,157,label,14,NOTE,True,"mm")
    late = [t for t in d.ticks if t>=24000]
    for j,t in enumerate(d.ticks):
        y = 190+j*(25 if late else 56)
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        row = d.scores[t,mode]
        vals = [row["pct"][w] for w in ("A","D","E","joint","Discs","poison")]
        for x,v,floor in zip(xs,(*vals,rate(row,"paddle"),rate(row)),(0,80,80,60,45,0,70,0),strict=True):
            low = t>=24000 and v<floor
            text(x,y,f"{v:.2f}",15,BAD if low else INK,low,"mm")
    for j,(name,k) in enumerate((("Live",""),("Permanent","permanent_"))):
        y = 499+j*31
        text(28,y,name,15,INK,True)
        if late:
            rows = [d.scores[t,k] for t in late]
            n = sum(passes(r["pct"]) and rate(r,"paddle")>=70 for r in rows)
            balls = sum(C.ball_gain(r,d.before,d.copy) for r in rows)
            line = f"Late checks    ·    old skills and paddle ≥70%    {n}/7     ·    ball ≥2 points over opening and copy    {balls}/7"
        else:
            row = d.scores[6000,k]
            pct = row["pct"]
            line = f"At 6k     ·     A + D {pct['joint']:.2f}%      D {pct['D']:.2f}%      E {pct['E']:.2f}%      Food {pct['Discs']:.2f}%      Paddle {rate(row,'paddle'):.2f}%"
        text(151,y,line,15,NOTE)
    text(28,573,"Live includes provisional updates. Permanent keeps confirmed blocks. A and Discs share the fixed base destination.",14,NOTE)
    return p


def scenes(d):
    yield forecasts(d,0),3*FPS
    for visit in examples(d):
        for offset in range(0,80,2):
            yield event(d,visit,offset),1
    yield flow(d),8*FPS
    yield forecasts(d,6000),4*FPS
    if d.ticks[-1]>6000:
        yield forecasts(d,d.ticks[-1]),5*FPS
    yield accuracy(d),8*FPS
    yield accuracy(d,"permanent_"),8*FPS


def render(out,relative,discs,arms=("Cede",),ticks=None):
    data = read(out,relative,discs,arms,ticks)
    save(out,(accuracy(data),accuracy(data,"permanent_"),flow(data)),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
