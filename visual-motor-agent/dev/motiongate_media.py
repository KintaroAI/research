"""Task 00367. Test a recruitment rule from letters on a moving Breakout court."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
from cohere_media import decisions
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from return_media import NEUTRAL
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_media import COLORS, REFUSED, title


def closest(checks):
    """The failed block with the smallest shortfall. Break ties by earliest tick."""
    rejected = [(q-v,t) for t,(v,q,ok) in checks.items() if not ok]
    return min(rejected)[1] if rejected else None


def evidence(path):
    with np.load(path) as f:
        return decisions(f["agreement"],f["required"],f["rejected"],f["cede"])


def activity(r,prefix,n):
    """Training belongs to Breakout only after release and on single-world windows."""
    writes = r.writes[:n]
    if len(writes)!=n:
        raise ValueError("Requested more training ticks than were recorded")
    book = B.ledger(np.r_[prefix,writes],3)
    kept = B.state(book,len(book.writes),len(prefix))==B.KEPT
    after = np.arange(1,n+1)>=(r.when or n+1)
    after[:31] = False
    active = after&(writes==0)
    return (int((r.keys[31:n]!=REFUSED).sum()),int((writes<3).sum()),int(active.sum()),
            int((active&kept).sum()),int(kept[:31].sum()))


def read(out,fresh,discs,previous,cede,relative,arms=("Cede",),ticks=None):
    folder = out/"Cede"
    if ticks is None:
        with np.load(folder/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(arms)!=("Cede",) or tuple(ticks) not in (C.SHORT,C.SAVES):
        raise ValueError("Expected a single Cede policy and a complete measurement sequence")
    frames = np.load(out/"frames.npy",mmap_mode="r")
    for root in (cede,relative):
        np.testing.assert_array_equal(frames[:31+ticks[-1]],np.load(root/"frames.npy",mmap_mode="r")[:31+ticks[-1]])
    np.testing.assert_array_equal(frames[:31],np.load(previous/"frames.npy",mmap_mode="r")[-31:])
    with np.load(fresh/"Empty"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(fresh/"Empty"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    runs = [C.arm(relative,"Cede",C.SAVES,base,prefix),C.arm(out,"Cede",ticks,base,prefix)]
    for r,name in zip(runs,("Immediate","Agreement"),strict=True):
        r.name = name
        r.activity = activity(r,prefix,ticks[-1])
    checks = evidence(folder/"selection.npz")
    later = {}
    if runs[1].when is None:
        extended = evidence(folder/"extended_route.npz")
        if {t:v for t,v in extended.items() if t<=ticks[-1]}!=checks:
            raise ValueError("Decision-only prefix changed")
        later = {t:v for t,v in extended.items() if t>ticks[-1]}
    history,future = first_case()
    return SimpleNamespace(number=352,runs=runs,ticks=ticks,frames=frames,history=history,future=future,
                           checks=checks,later=later,near=closest(checks))


def gate(d):
    p = Page()
    text = p.text
    title(p,d,"MOTION TRANSFER",f"Through training tick {d.ticks[-1]:,}","Does a moving court look consistent enough?")
    text(28,103,"After 32 high-error refusals, compare the length of their mean signature with a familiar key’s mean length.",15,NOTE)
    checks = d.checks
    rejected = sum(not ok for _,_,ok in checks.values())
    when = d.runs[1].when
    text(28,145,f"{len(checks):,} completed blocks    ·    {rejected:,} rejected    ·    "+
         (f"slot released at {when:,}" if when else "no slot released"),16,INK,True)
    text(28,184,"Block minus requirement    ·    a margin of zero is enough to release a slot",15,NOTE,True)
    for value in (0,-.05,-.10,-.15):
        y = 219-980*value
        text(82,y,f"{value:.2f}",13,NOTE,True,"rm")
        p.box(96,y,925,y+1,NOTE if not value else NEUTRAL)
    for t,(v,q,ok) in checks.items():
        x = 96+829*t/d.ticks[-1]
        y = 219-980*np.clip(v-q,-.15,.02)
        p.box(x-1.5,y-2,x+1.5,y+2,GOOD if ok else BAD)
        if t==d.near:
            p.draw.ellipse((2*x-10,2*y-10,2*x+10,2*y+10),outline=INK,width=3)
    text(96,392,"Tick 1",13,NOTE)
    text(492,392,"Lower clip at −0.15    ·    upper clip at +0.02",13,NOTE,False,"mm")
    text(925,392,f"Tick {d.ticks[-1]:,}",13,NOTE,False,"rm")
    if d.near:
        v,q,_ = checks[d.near]
        text(28,438,f"Closest rejection    ·    tick {d.near:,}    ·    {v:.6f} versus {q:.6f}    ·    shortfall {q-v:.6f}",16,INK,True)
    if d.later:
        opens = next((t for t,(_,_,ok) in d.later.items() if ok),None)
        label = f"release at tick {opens:,}" if opens else "no release"
        text(28,489,f"Routing only from 6k to 48k    ·    {len(d.later):,} further blocks    ·    {label}.",16,INK,True)
        text(28,528,"Training and accuracy checks stopped at 6k. The later decisions are excluded from the plot.",14,NOTE)
    text(28,569,"Adjacent blocks overlap in their input frames. The temporary agreement sum uses 16,384 bytes plus counters.",14,NOTE)
    return p


def activity_page(d):
    p = Page()
    text = p.text
    title(p,d,"TRAINING",f"Matched through tick {d.ticks[-1]:,}","Which histories can train a Breakout predictor?")
    text(28,105,"Immediate is vm-00337 Cede. Agreement adds the consistency test on the same stream. Slot 1 starts on A and Discs.",14,NOTE)
    xs = np.linspace(211,882,6)
    for x,s in zip(xs,("Release tick","Admitted","All steps","Court steps","Court kept","Mixed kept"),strict=True):
        text(x,152,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 195+35*i
        if i:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,r.name,15,INK,True)
        release = r.when if r.when and r.when<=d.ticks[-1] else None
        for x,v in zip(xs,(release,*r.activity),strict=True):
            text(x,y,"—" if v is None else f"{v:,}",15,INK,True,"mm")
    text(28,278,"Admitted counts Breakout-only windows. The total includes outgoing E updates in the first 31 mixed windows.",14,NOTE)
    text(28,320,"Release merges the familiar keys onto the fixed base. Slot 1 then starts again from the reference state.",15,INK,True)
    text(28,371,"Final visual scores    ·    percent",17,INK,True)
    xs = np.linspace(191,893,8)
    for x,s in zip(xs,("A","D","A + D","E","Food","Poison","Paddle","Ball"),strict=True):
        text(x,417,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 456+34*i
        text(28,y,r.name,15,INK,True)
        row = r.scores[d.ticks[-1]]["Key"]
        vals = (*(row["pct"][k] for k in ("A","D","joint","E","Discs","poison")),rate(row,"paddle"),rate(row))
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:.2f}",15,INK,True,"mm")
    text(28,551,"The reference key sets a threshold only. Its learned specialist weights never initialize the court predictor.",14,NOTE)
    return p


def progress(d):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT","Open histories    ·    +8","What do the readers predict after the decision?")
    text(28,105,"Each reading tests 1,024 paddles and 1,005 visible balls. A prediction must be within two pixels.",15,NOTE)
    xs = np.linspace(168,886,8)
    for i,s in enumerate(("Paddle %","Ball hits","Slot 1 reads","Base reads")):
        text((xs[2*i]+xs[2*i+1])/2,146,s,16,INK,True,"mm")
    text(28,181,"Tick",14,NOTE,True)
    for x,r in zip(xs,d.runs*4,strict=True):
        text(x,181,r.name,13,NOTE,True,"mm")
    for j,t in enumerate(d.ticks):
        y = 213+j*(24 if len(d.ticks)>4 else 52)
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,f"{t:,}",14,INK,True)
        rows = [r.scores[t]["Key"] for r in d.runs]
        counts = [row["choice"][COURT] for row in rows]
        vals = (*(f"{rate(row,'paddle'):.2f}" for row in rows),*(str(row["ball"]["hits"]) for row in rows),
                *(str(c[0]) for c in counts),*(str(c[3]) if len(c)==4 else "—" for c in counts))
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,t==d.ticks[-1],"mm")
    if len(d.ticks)==4:
        text(28,434,"Advancing past 6k requires release, 40% paddle accuracy and retention of the previous skills.",15,INK,True)
    row = d.runs[1].scores[d.ticks[-1]]["Copy"]
    text(28,520,f"Copying the last input    ·    paddle {rate(row,'paddle'):.2f}%    ·    ball {row['ball']['hits']:,} hits",16,INK,True)
    text(28,568,"Before release, slot 1 is still a familiar predictor. A visual selection alone does not imply a Breakout update.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"WRITER DECISIONS",f"Tick {t:,}","When can a writer take the court?")
    i = t-1
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        k = i+delta
        panel(p,x,97,77,d.frames[k+31],GOOD if k>=0 else NOTE)
        text(x,195,"Court" if k>=0 else "E",14,NOTE,True,"mm")
    text(28,231,"6 of 24 observed frames",15,INK,True)
    text(932,231,"First and last of 8 targets",15,INK,True,"rm")
    for x,s in ((288,"Key"),(510,"Writer"),(708,"Release"),(870,"All steps")):
        text(x,278,s,15,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 323+j*61
        text(28,y,r.name,16,INK,True)
        for x,n,k in ((288,4,r.keys[i]),(510,3,r.writes[i])):
            for a in range(n):
                u = x+(a-(n-1)/2)*43
                p.box(u-17,y-17,u+17,y+17,COLORS[a] if a==k else NEUTRAL)
                text(u,y,str(a+1),15,"white" if a==k else NOTE,True,"mm")
        text(708,y,"Yes" if r.when and r.when<=t else "Waiting",15,INK,True,"mm")
        text(870,y,f"{(r.writes[:t]<3).sum():,}",15,INK,True,"mm")
    if t in d.checks:
        v,q,ok = d.checks[t]
        line = f"Block {v:.6f}    ·    requirement {q:.6f}    ·    "+("release" if ok else "wait")
        if t==d.near:
            line += "    ·    closest rejection"
    else:
        line = "Both banks receive the same completed examples. Gray squares mark inactive keys and writers."
    text(28,449,line,16,INK,True)
    text(28,506,"After 32 high-error refusals, Immediate releases a slot. Agreement first tests the consistency of the block.",14,NOTE)
    text(28,561,"Sampled timeline    ·    opening, selected block tests, closest rejection if seen, and final training tick.",14,NOTE)
    return p


def forecast(d,t,h=8):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT",f"Tick {t:,}   ·   +{h}","Can either reader see the ball and the paddle?")
    text(28,109,"First open history, shown at every measured checkpoint. Both policies predict even when training is refused.",15,NOTE)
    xs = (134,364,594,824)
    for x,label in zip(xs,("Last input","Immediate","Agreement","Observed"),strict=True):
        text(x,174,label,16,INK,True,"mm")
    for x,img in zip(xs,(d.history[-1],*(r.clips[t,COURT][1][h-1] for r in d.runs),d.future[h-1]),strict=True):
        panel(p,x,215,172,img)
    for x,r in zip(xs[1:3],d.runs,strict=True):
        slot = r.clips[t,COURT][0]
        text(x,422,C.location(slot),16,COLORS[slot],True,"mm")
    text(28,490,"The visual reader can still select a slot that has never received a court update.",16,INK,True)
    text(28,556,"Scores use the forecast at +8. The final sequence also shows each earlier step for this example.",14,NOTE)
    return p


def scenes(d):
    stop = d.ticks[-1]
    focus = {r.when for r in d.runs if r.when and r.when<=stop}|{stop}
    if d.near:
        focus.add(d.near)
    times = set(range(1,104,2))|focus
    for t in focus:
        times.update(range(max(1,t-32),min(stop+1,t+32),4))
    if d.checks:
        times.update(np.linspace(list(d.checks)[0],list(d.checks)[-1],16).astype(int) if len(d.checks)<16
                     else np.asarray(list(d.checks))[np.linspace(0,len(d.checks)-1,16).astype(int)])
    for t in sorted(times):
        yield event(d,t),2*FPS if t in focus else 1
    yield gate(d),8*FPS
    for t in d.ticks[:-1]:
        yield forecast(d,t),2*FPS if len(d.ticks)==4 else FPS
    for h in range(1,9):
        yield forecast(d,stop,h),2*FPS if h==8 else FPS//2
    yield progress(d),8*FPS
    yield activity_page(d),8*FPS


def render(out,fresh,discs,previous,cede,relative,arms=("Cede",),ticks=None):
    d = read(out,fresh,discs,previous,cede,relative,arms,ticks)
    save(out,(gate(d),progress(d),activity_page(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","fresh","discs","previous","cede","relative"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
