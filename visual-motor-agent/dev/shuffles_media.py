"""Task 00365. Follow recruitment through a new 4,096-frame disturbance."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from cohere_media import decisions
import cross_data
import decoy_media as D
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import rate
import nearby_inputs
import nearby_media as N
import repack_media as P
from return_media import NEUTRAL
from shuffles_inputs import ARMS, LENGTH, PREFIX, TICKS
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_media import title


def origin(t,prefix=PREFIX):
    """Source of all 63 frames in the 32 overlapping windows of a completed block."""
    if t is None:
        return "No allocation"
    if t<=62:
        return "Court + shuffle" if prefix else "Court + F"
    if t<=prefix:
        return "Shuffle"
    return "Shuffle + F" if t<=prefix+62 else "F"


def allocations(f):
    steps = np.flatnonzero(f["split"])
    if len(steps)>1 or (bool(len(steps))!=(int(f["parent"])>=0)):
        raise ValueError("Inconsistent slot allocation")
    when = int(steps[0]+1) if len(steps) else None
    checks = decisions(f["agreement"],f["required"],f["rejected"],f["split"]) if "agreement" in f else {}
    return SimpleNamespace(when=when,parent=int(f["parent"]),checks=checks)


def audit(writes,status):
    """Final retention by the original 32-frame source window."""
    if writes.shape!=status.shape or writes.shape!=(LENGTH,):
        raise ValueError("Wrong experiment length")
    tick = np.arange(1,len(writes)+1)
    mixed = (tick<32)|((tick>PREFIX)&(tick<PREFIX+32))
    f = tick>=PREFIX+32
    kept = status==B.KEPT
    return tuple(int(x.sum()) for x in (kept&~mixed&~f,kept&mixed,kept&f&(writes<3),
                                        f&(writes==3),kept&f&(writes==3)))


def arm(out,name,base,prefix):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],TICKS)
        r = allocations(f)
        r.writes,r.keys = f["writes"],f["chosen"]
        routes = {w:f[w+"_route"] for w in N.RULES}
    r.name = name
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(r.writes,f["chosen"])
    book = B.ledger(np.r_[np.where(prefix==3,4,prefix),r.writes],4)
    r.counts = audit(r.writes,B.state(book,len(book.writes),len(prefix)))
    r.scores,r.samples = {},{}
    for j,t in enumerate(TICKS):
        n = 3+int(r.when is not None and t>=r.when)
        for m in N.MODES:
            rows = json.loads((folder/f"{m}score_{t}.json").read_text())
            for w,route in routes.items():
                np.testing.assert_array_equal(np.bincount(route[j],minlength=n+1),rows["Key"]["choice"][w])
            r.scores[t,m] = rows
        with np.load(folder/f"{t}.npz") as f:
            values = [*f["values"],base]
        if len(values)!=n+1:
            raise ValueError("Wrong private bank size")
        for w,q in routes.items():
            index = int(q[j,384])
            r.samples[t,w] = P.display(index,n),D.sample(out,values[index],w)
    return r


def read(out,relative,discs,nearby,repack,decoy,cohere,arms=ARMS,ticks=TICKS):
    if tuple(arms)!=ARMS or tuple(ticks)!=TICKS:
        raise ValueError("Expected both policies and eight measurements")
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number = 350
    d.frames = np.load(out/"frames.npy",mmap_mode="r")[:LENGTH+31]
    np.testing.assert_array_equal(d.frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    np.testing.assert_array_equal(d.frames[PREFIX+31:],np.load(nearby/"frames.npy",mmap_mode="r")[31:6031])
    with np.load(relative/"Cede"/"training.npz") as f:
        prefix = f["chosen"]
    with np.load(out/"clean.npz") as f:
        d.clean = allocations(f)
    state,_ = original(discs,960000)
    with np.load(out/arms[0]/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.runs = [arm(out,name,base,prefix) for name in arms]
    d.controls = {}
    for name,path,offset in (("Clean",repack,0),("Short immediate",decoy,256),("Short agreement",cohere,256)):
        d.controls[name] = {(t,m):D.score(path,t+offset,m)["Key"]["pct"]["DF"]
                            for t in ((500,6000) if offset else (500,3000,6000)) for m in N.MODES}
    return d


def gate(d):
    p = Page()
    text = p.text
    title(p,d,"RECRUITMENT","4,096 shuffled frames    ·    6,000 F frames","Can the last slot survive a longer shuffle?")
    text(28,107,"Immediate opens after 32 high-error refusals. Agreement also requires the block mean to reach the parent’s length.",14,NOTE)
    xs = (294,407,557,720,877)
    for x,s in zip(xs,("Opens","Parent","Block source","F frames seen","Rejected"),strict=True):
        text(x,145,s,14,NOTE,True,"mm")
    for i,r in enumerate((*d.runs,d.clean)):
        y = 180+i*33
        if i==1:
            p.box(20,y-15,940,y+15,PALE)
        prefix = 0 if i==2 else PREFIX
        text(28,y,"Clean agreement" if i==2 else r.name,15,INK,True)
        vals = (f"{r.when:,}" if r.when else "—",f"Slot {r.parent+1}" if r.when else "—",origin(r.when,prefix),
                f"{max(0,r.when-prefix):,}" if r.when else "—",
                str(sum(not passed for _,_,passed in r.checks.values())) if i else "—")
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,14,INK,True,"mm")
    text(28,285,"The clean agreement control records decisions only. Court means Breakout. Each block spans 63 frames.",14,NOTE)
    checks = d.runs[1].checks
    text(28,327,"Long stream    ·    length of the block mean minus the parent requirement",16,INK,True)
    text(930,327,f"{len(checks)} blocks",14,NOTE,True,"rm")
    limit = max(PREFIX+128,max(checks,default=0))
    for v in (0,-.04,-.08):
        y = 378-1280*v
        text(79,y,f"{v:.2f}",13,NOTE,True,"rm")
        p.box(95,y,927,y+1,NOTE if v==0 else NEUTRAL)
    for t,(actual,required,passed) in checks.items():
        x = 95+832*t/limit
        y = 378-1280*np.clip(actual-required,-.08,.02)
        p.box(x-2,y-3,x+2,y+3,GOOD if passed else BAD)
    x = 95+832*PREFIX/limit
    p.box(x-1,348,x+1,490,INK)
    text(95,510,"Tick 1",13,NOTE,True)
    text(x,510,"F begins",13,NOTE,True,"rm")
    text(28,547,"Each mark is a completed block. Green admits the child. The plot clips margins below −0.08 and above +0.02.",14,NOTE)
    text(28,579,"We chose the rule using a shorter shuffle. Overlapping frames make these decisions dependent.",14,NOTE)
    return p


def exposure(d):
    p = Page()
    text = p.text
    title(p,d,"EQUAL EXPOSURES","Paired D + F    ·    percent","Do both answers improve once F arrives?")
    text(28,104,"Pairing requires both predictions right on a changed cell. Live includes provisional updates. Kept excludes them.",14,NOTE)
    xs = np.linspace(347,884,6)
    for k,n in enumerate((500,3000,6000)):
        text((xs[2*k]+xs[2*k+1])/2,141,f"{n:,} F frames",16,INK,True,"mm")
    for x,s in zip(xs,("Live","Kept")*3,strict=True):
        text(x,173,s,14,NOTE,True,"mm")
    rows = dict(d.controls)
    for r in d.runs:
        rows["Long "+r.name.lower()] = {(n,m):r.scores[n+PREFIX,m]["Key"]["pct"]["DF"]
                                        for n in (500,3000,6000) for m in N.MODES}
    for i,(name,table) in enumerate(rows.items()):
        y = 211+i*34
        if i>=3:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,name,15,INK,True)
        vals = (table.get((n,m)) for n in (500,3000,6000) for m in N.MODES)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,"—" if v is None else f"{v:.2f}",15,GOOD if v and v>=60 else INK,True,"mm")
    text(28,386,"Clean is vm-00340 with immediate recruitment. Short uses 256 shuffled frames. Only recorded readings are shown.",14,NOTE)
    text(28,428,"Updates on the 4,096-frame prelude and subsequent F stream",16,INK,True)
    xs = np.linspace(282,866,5)
    for x,s in zip(xs,("Shuffle kept","Mixed kept","F to old kept","F to 4","F to 4 kept"),strict=True):
        text(x,465,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 498+32*i
        text(28,y,r.name,15,INK,True)
        for x,v in zip(xs,r.counts,strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,573,"Kept counts permanent updates by source. F to 4 counts all F-only steps on the child. Mixed includes both switches.",14,NOTE)
    return p


def result(d):
    p = Page()
    text = p.text
    title(p,d,"FINAL READING",f"Tick {LENGTH:,}   ·   6,000 F frames","Does the child learn F while the earlier skills survive?")
    text(28,103,"D, F and pair use 2,688 conflicts. Force 4 sends F to slot 4 even when the reader prefers a different predictor.",14,NOTE)
    for j,labels in enumerate((("D","F","Pair","F force 4","D → 2","F → 4","F all"),
                               ("A + D","D all","E","Food","Poison","Paddle","Ball hits"))):
        xs = np.linspace(269,892,7)
        y0 = 145+j*189
        for x,s in zip(xs,labels,strict=True):
            text(x,y0,s,14,NOTE,True,"mm")
        for i,(r,m) in enumerate((r,m) for r in d.runs for m in N.MODES):
            y = y0+33+i*33
            if i>=2:
                p.box(20,y-15,940,y+15,PALE)
            text(28,y,r.name+(" kept" if m else " live"),15,INK,True)
            rows = r.scores[LENGTH,m]
            row = rows["Key"]
            pct,c = row["pct"],row["choice"]
            if j==0:
                vals = [f"{pct[k]:.2f}" for k in ("D_conflict","F_conflict","DF")]
                vals.extend((f"{rows['Fourth']['pct']['F_conflict']:.2f}" if r.when else "—",
                             str(c["D"][1]),str(c["F"][3]) if r.when else "—",f"{pct['F']:.2f}"))
            else:
                vals = [f"{pct[k]:.2f}" for k in ("joint","D","E","Discs","poison")]
                vals.extend((f"{rate(row,'paddle'):.2f}",str(row["ball"]["hits"])))
            for x,s in zip(xs,vals,strict=True):
                text(x,y,s,15,INK,True,"mm")
    text(28,521,"Scores are percentages. Arrows count selections out of 896. Ball hits count visible targets out of 1,005.",14,NOTE)
    text(28,566,"Floors    ·    both pairs ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball has no floor.",15,INK,True)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"TRAINING",f"Tick {t:,}   ·   {max(0,t-PREFIX):,} F frames","Which predictor is allowed to learn?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        k = t+delta
        label,color = ("Court",NOTE) if k<1 else ("Shuffle",BAD) if k<=PREFIX else ("F",GOOD)
        panel(p,x,93,78,d.frames[k+30],color)
        text(x,192,label,14,color,True,"mm")
    text(28,225,"6 of 24 observed frames",15,INK,True)
    text(932,225,"First and last of 8 targets",15,INK,True,"rm")
    text(299,267,"Writer",15,NOTE,True,"mm")
    text(500,267,"64 recent decisions    ·    newest on right",14,NOTE,True)
    for j,r in enumerate(d.runs):
        y = 307+80*j
        text(28,y,r.name,16,INK,True)
        for k,label in enumerate(("Court","D","E","Child")):
            x = 203+64*k
            active = r.writes[t-1]==k
            p.box(x-28,y-18,x+28,y+18,P.HUES[k] if active else NEUTRAL)
            text(x,y,label,14,"white" if active else NOTE,True,"mm")
        for pos in range(max(0,t-64),t):
            x = 926-(t-1-pos)*7
            k = int(r.writes[pos])
            p.box(x,y-15,x+5,y+15,P.HUES[k] if k<4 else NEUTRAL)
        when = r.when
        line = f"Slot 4 opened at tick {when:,}    ·    {origin(when)}." if when and when<=t else "Slot 4 available."
        text(28,y+36,line,14,NOTE,True)
    checks = d.runs[1].checks
    if t in checks:
        v,q,ok = checks[t]
        line = f"Agreement    ·    block {v:.5f}    ·    parent {q:.5f}    ·    "+("Open" if ok else "Wait")
    else:
        line = "Agreement tests each full block of 32 refused high-error observations against its proposed parent."
    text(28,476,line,15,INK,True)
    text(28,528,"Gray means idle. Court is Breakout. The child is slot 4. Rule F begins on tick 4,097.",15,NOTE)
    text(28,571,"Sampled timeline    ·    opening, block decisions, the switch and first F updates. World labels are for display only.",14,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"OPEN HISTORIES",f"Tick {t:,}   ·   {max(0,t-PREFIX):,} F frames","What do the visual readers predict at +7?")
    text(28,107,"First paired board at age 3. Gold marks the three changed letters. Both readers see the same last page.",15,NOTE)
    xs = (150,323,500,677,857)
    for x,s in zip(xs,("−7","Last input",*ARMS,"Answer +7"),strict=True):
        text(x,145,s,15,INK,True,"mm")
    for j,w in enumerate(N.RULES):
        y = 169+179*j
        text(28,y+62,w,24,INK,True)
        earlier,last,target = d.pages[w,3]
        panel(p,xs[0],y,128,earlier)
        N.highlight(p,xs[1],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        for x,r in zip(xs[2:4],d.runs,strict=True):
            slot,img = r.samples[t,w]
            N.highlight(p,x,y,img,d.cells)
            text(x,y+146,"Base" if slot==4 else f"Slot {slot+1}",15,P.HUES[slot],True,"mm")
    text(28,544,"Last input → D or F",16,INK,True)
    for x,change in zip((369,591,814),d.changes,strict=True):
        text(x,544,change,17,INK,True,"mm")
    text(28,578,"Both forecasts use live weights, including provisional learning. The labels show the actual visual lookup.",14,NOTE)
    return p


def scenes(d):
    times = set(range(1,97,4))|set(range(PREFIX-14,PREFIX+146,4))|set(d.runs[1].checks)
    special = {PREFIX,PREFIX+32}
    for r in d.runs:
        if r.when:
            special.add(r.when)
    for t in sorted(times|special):
        yield event(d,t),FPS if t in special else 1
    yield gate(d),7*FPS
    for t in (PREFIX,4596,7096,LENGTH):
        yield forecast(d,t),2*FPS
    yield exposure(d),9*FPS
    yield result(d),8*FPS


def render(out,relative,discs,nearby,repack,decoy,cohere,arms=ARMS,ticks=TICKS):
    d = read(out,relative,discs,nearby,repack,decoy,cohere,arms,ticks)
    save(out,(gate(d),exposure(d),result(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs","nearby","repack","decoy","cohere"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int,default=TICKS)
    render(**vars(parser.parse_args()))
