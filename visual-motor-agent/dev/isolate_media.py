"""Task 00368. Check whether a separated block can release a motion specialist."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
import motiongate_media as M
from return_media import NEUTRAL
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_media import COLORS, title


def isolate(value,cosine):
    return value>=.5 and cosine<.5 and value>=2*cosine


def opportunity(rows):
    """Report only the first accepted block or the first difference from the old path."""
    for i,row in enumerate(rows):
        separate = isolate(row["agreement"],row["cosine"])
        approved = row["agreement"]>=row["required"] or separate
        if row["accepted"]!=approved:
            raise ValueError("Recorded decision disagrees with the admission rule")
        changed = row["accepted"]!=row["original"]
        if changed or approved:
            if i+1!=len(rows):
                raise ValueError("Evidence extends beyond an acceptance or divergence")
            return row["last"] if approved else None,changed
    return None,False


def tests(path):
    with np.load(path) as f:
        steps = np.flatnonzero(f["agreement"]!=-1)
        rows = [(int(i+1),float(a),float(b),float(c),bool(ok)) for i,a,b,c,ok in zip(
            steps,*(f[k][steps] for k in ("agreement","required","cosine","cede")),strict=True)]
        if len(steps):
            np.testing.assert_array_equal(f["isolated"][steps],[isolate(a,c) for _,a,_,c,_ in rows])
            np.testing.assert_array_equal(f["cede"][steps],[a>=b or isolate(a,c) for _,a,b,c,_ in rows])
    return rows


def read(out,fresh,discs,previous,cede,relative,motiongate,arms=("Cede",),ticks=None):
    folder = out/"Cede"
    if ticks is None:
        with np.load(folder/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(arms)!=("Cede",) or tuple(ticks) not in (C.SHORT,C.SAVES):
        raise ValueError("Unexpected Cede measurements")
    frames = np.load(out/"frames.npy",mmap_mode="r")
    for root in (cede,relative,motiongate):
        np.testing.assert_array_equal(frames[:31+ticks[-1]],np.load(root/"frames.npy",mmap_mode="r")[:31+ticks[-1]])
    np.testing.assert_array_equal(frames[:31],np.load(previous/"frames.npy",mmap_mode="r")[-31:])
    with np.load(fresh/"Empty"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(fresh/"Empty"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    runs = [C.arm(root,"Cede",times,base,prefix)
            for root,times in ((relative,C.SAVES),(motiongate,C.SHORT),(out,ticks))]
    for name,r in zip(("Immediate","Strict","Isolated"),runs,strict=True):
        r.name = name
        r.activity = M.activity(r,prefix,6000)
    checks = tests(folder/"selection.npz")
    if ([t for t,*_ in checks]!=[43,75] or not all(a<b for _,a,b,_,_ in checks)
            or not checks[0][1]<2*checks[0][3] or checks[0][-1] or not checks[1][-1]):
        raise ValueError("The two recorded motion decisions changed")
    comparisons = json.loads((out/"regression.json").read_text())
    history,future = first_case()
    return SimpleNamespace(number=353,runs=runs,ticks=ticks,checks=checks,comparisons=comparisons,
                           frames=frames,history=history,future=future)


def gate(d):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT","Two completed blocks","Is the new block far enough from every known key?")
    text(28,105,"The first 32 requests include the switch out of E. The next block contains only Breakout. Both face the same rule.",14,NOTE)
    for x,label in zip((85,230,363,505,642,796),("Tick","Length","Required","Max cosine","Twice max","Decision"),strict=True):
        text(x,154,label,14,NOTE,True,"mm")
    for i,(t,a,b,c,ok) in enumerate(d.checks):
        y = 193+i*37
        if i%2:
            p.box(20,y-16,940,y+16,PALE)
        vals = (str(t),f"{a:.5f}",f"{b:.5f}",f"{c:.5f}",f"{2*c:.5f}","Release" if ok else "Wait")
        for x,s in zip((85,230,363,505,642,796),vals,strict=True):
            text(x,y,s,15,(GOOD if ok else BAD) if x==796 else INK,True,"mm")
    text(28,273,"Strict needs the length of the mean signature to reach the familiar requirement. Both blocks fall short.",15,NOTE)
    text(28,319,"Exception    ·    length ≥0.50, maximum cosine with any key <0.50 and length ≥ twice that cosine.",15,INK,True)
    text(28,362,"The first block fails the last check. The second meets all three conditions and releases slot 1.",15,NOTE)
    text(28,409,"At 6,000 ticks",15,INK,True)
    for x,s in zip((322,470,610,757,885),("Release","Court steps","Court kept","Paddle","Ball hits"),strict=True):
        text(x,409,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 444+30*i
        text(28,y,r.name,15,INK,True)
        q = r.scores[6000]["Key"]
        vals = (str(r.when) if r.when and r.when<=6000 else "—",f"{r.activity[2]:,}",f"{r.activity[3]:,}",
                f"{rate(q,'paddle'):.2f}%",str(q["ball"]["hits"]))
        for x,s in zip((322,470,610,757,885),vals,strict=True):
            text(x,y,s,15,INK,True,"mm")
    text(28,563,"Immediate is vm-00337. Strict uses the original test alone. Isolated adds the exception to Strict.",14,NOTE)
    return p


def regression(d):
    p = Page()
    text = p.text
    title(p,d,"REGRESSION","Decision checks only","Does the exception spend a slot on shuffled letters?")
    text(28,108,"Compare release decisions on the earlier short and long shuffles and on a clean F arrival. None of these runs train.",14,NOTE)
    xs = (248,394,554,713,865)
    for x,h in zip(xs,("Shuffled ticks","Blocks","Opens","F frames","New path"),strict=True):
        text(x,157,h,14,NOTE,True,"mm")
    for i,(name,prefix) in enumerate((("Short",256),("Long",4096),("Clean",0))):
        rows = d.comparisons[name]
        when,changed = opportunity(rows)
        y = 199+i*42
        if i%2:
            p.box(20,y-19,940,y+19,PALE)
        text(28,y,name,15,INK,True)
        vals = (f"{prefix:,}",str(len(rows)),f"{when:,}" if when else "—",
                f"{max(0,when-prefix):,}" if when else "—","Changed" if changed else "Same")
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,BAD if x==xs[-1] and changed else INK,True,"mm")
    text(28,334,"Why did the exception apply or fail?",16,INK,True)
    text(28,378,"Each dot shows one block. Only dots in the shaded region can pass the extra test.",14,NOTE)
    for j,(name,rows) in enumerate([("Court",[(v,c) for _,v,_,c,_ in d.checks])]+
                                   [(name,[(q["agreement"],q["cosine"]) for q in d.comparisons[name]])
                                    for name in ("Short","Long","Clean")]):
        y = 411+j*31
        text(28,y,name,14,INK,True)
        # Margin is positive when every inequality is strict in the passing direction.
        p.box(170,y-9,810,y+9,PALE)
        p.box(490,y-9,810,y+9,"#d6eee9")
        for value,cosine in rows:
            margin = min(value-.5,.5-cosine,value-2*cosine)
            x = 490+320*np.clip(margin,-1,1)
            p.box(x-2,y-6,x+2,y+6,GOOD if isolate(value,cosine) else BAD)
        text(927,y,f"{sum(isolate(v,c) for v,c in rows)}/{len(rows)}",14,INK,True,"rm")
    text(170,534,"−1",13,NOTE)
    text(490,534,"0",13,NOTE,True,"mm")
    text(810,534,"+1",13,NOTE,False,"rm")
    text(28,573,"Axis shows the smallest margin across the three tests, clipped to ±1. These recordings informed the design.",14,NOTE)
    return p


def progress(d):
    p = Page()
    text = p.text
    title(p,d,"PREDICTIONS","Open histories    ·    +8","Does release improve the paddle and the ball?")
    text(28,104,"Paddle scores use 1,024 histories. Ball hits use 1,005 visible targets. Each needs a location within two pixels.",14,NOTE)
    xs = np.linspace(187,876,6)
    text(28,172,"Tick",14,NOTE,True)
    for j,s in enumerate(("Paddle %","Ball hits")):
        text(xs[1+3*j],140,s,16,INK,True,"mm")
    for x,r in zip(xs,d.runs*2,strict=True):
        text(x,172,r.name,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 201+i*(25 if len(d.ticks)>4 else 47)
        if i%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,f"{t:,}",14,INK,True)
        for j,r in enumerate(d.runs):
            q = r.scores[t]["Key"] if t in r.scores else None
            text(xs[j],y,"—" if q is None else f"{rate(q,'paddle'):.2f}",15,INK,j==2,"mm")
            text(xs[j+3],y,"—" if q is None else str(q["ball"]["hits"]),15,INK,j==2,"mm")
    row = d.runs[-1].scores[d.ticks[-1]]
    text(28,521,f"Copying the last frame    ·    paddle {rate(row['Copy'],'paddle'):.2f}%    ·    {row['Copy']['ball']['hits']} ball hits",16,INK,True)
    text(28,569,"Strict stopped at 6k. Dashes indicate no accuracy reading. The ball needs two points above opening and copy.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"TRAINING EXAMPLES",f"Breakout tick {t:,}","When can the new motion predictor start learning?")
    for j,offset in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+111*j+(20 if j>=6 else 0)
        frame = t+offset
        panel(p,x,96,77,d.frames[frame+30],GOOD if frame>0 else NOTE)
        text(x,195,"Court" if frame>0 else "E",14,NOTE,True,"mm")
    text(28,232,"6 of 24 observed frames",15,INK,True)
    text(932,232,"First and last of 8 targets",15,INK,True,"rm")
    for x,s in ((288,"Key"),(510,"Writer"),(708,"Release"),(869,"Steps")):
        text(x,278,s,15,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 322+50*j
        text(28,y,r.name,16,INK,True)
        for x,n,k in ((288,4,r.keys[t-1]),(510,3,r.writes[t-1])):
            for a in range(n):
                u = x+(a-(n-1)/2)*43
                p.box(u-17,y-17,u+17,y+17,COLORS[a] if a==k else NEUTRAL)
                text(u,y,str(a+1),15,"white" if a==k else NOTE,True,"mm")
        text(708,y,"Yes" if r.when and r.when<=t else "Waiting",15,INK,True,"mm")
        text(869,y,f"{(r.writes[:t]<3).sum():,}",15,INK,True,"mm")
    line = "The first 11 steps continue the outgoing E writer. Gray squares mark inactive keys and writers."
    for last,v,b,c,ok in d.checks:
        if t==last:
            line = f"Length {v:.5f}    ·    required {b:.5f}    ·    twice the maximum cosine {2*c:.5f}    ·    "+("Release" if ok else "Wait")
    text(28,492,line,15,INK,True)
    text(28,554,"Release merges two familiar keys onto the fixed base. Slot 1 resets to the reference state to learn the court.",14,NOTE)
    return p


def forecast(d,t,h=8):
    p = Page()
    text = p.text
    title(p,d,"OPEN FORECASTS",f"Tick {t:,}    ·    +{h}","Does the new writer move the paddle correctly?")
    text(28,110,"First open Breakout history. All display labels reflect the actual visual selection.",15,NOTE)
    xs = (107,292,478,664,850)
    for x,s in zip(xs,("Last input",*(r.name for r in d.runs),"Observed"),strict=True):
        text(x,186,s,16,INK,True,"mm")
    panel(p,xs[0],235,145,d.history[-1])
    panel(p,xs[-1],235,145,d.future[h-1])
    for x,r in zip(xs[1:4],d.runs,strict=True):
        if t not in r.scores:
            text(x,305,"Stopped at 6k",15,NOTE,True,"mm")
            continue
        slot,images = r.clips[t,COURT]
        panel(p,x,235,145,images[h-1],COLORS[slot])
        text(x,423,C.location(slot),15,COLORS[slot],True,"mm")
    text(28,497,"Before release, slot 1 is a familiar predictor. After release, the same slot learns Breakout.",16,INK,True)
    text(28,558,"All eight forecasts use the last 24 observed frames. Scores use +8 only.",14,NOTE)
    return p


def retention(d):
    p = Page()
    text = p.text
    title(p,d,"RETENTION","Visual reader    ·    percent","What happens to the old skills after release?")
    text(28,106,"Strict only has a 6k comparison. The other policies also have a matched final reading if the run continued.",14,NOTE)
    xs = np.linspace(257,889,7)
    for x,s in zip(xs,("A + D","D","E","Food","Poison","Paddle","Ball hits"),strict=True):
        text(x,157,s,14,NOTE,True,"mm")
    rows = [(r,t) for t in sorted({6000,d.ticks[-1]}) for r in d.runs if t in r.scores]
    for i,(r,t) in enumerate(rows):
        y = 197+i*38
        row = r.scores[t]["Key"]
        if t>6000:
            p.box(20,y-17,940,y+17,PALE)
        text(28,y,f"{r.name}   ·   {t//1000}k",15,INK,True)
        vals = (*(f"{row['pct'][k]:.2f}" for k in ("joint","D","E","Discs","poison")),
                f"{rate(row,'paddle'):.2f}",str(row["ball"]["hits"]))
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,True,"mm")
    late = [t for t in d.ticks if t>=24000]
    if late:
        for j,r in enumerate((d.runs[0],d.runs[-1])):
            records = [r.scores[t]["Key"] for t in late]
            count = sum(C.passes(q["pct"]) and rate(q,"paddle")>=70 for q in records)
            minimum = min(rate(q,"paddle") for q in records)
            text(28,417+37*j,f"{r.name}    ·    {count}/{len(late)} late checks passed    ·    lowest late paddle {minimum:.2f}%",16,INK,True)
    text(28,514,"From 24k    ·    A + D ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball is evaluated separately.",14,NOTE)
    text(28,565,"All conditions share the same training stream. The exception was developed on these recordings.",14,NOTE)
    return p


def scenes(d):
    special = {z[0] for z in d.checks}
    for t in sorted(set(range(1,111,2))|special):
        yield event(d,t),3*FPS if t in special else 1
    yield gate(d),8*FPS
    for t in (500,3000,6000):
        yield forecast(d,t),2*FPS
    for h in range(1,9):
        yield forecast(d,d.ticks[-1],h),2*FPS if h==8 else FPS//2
    yield progress(d),8*FPS
    yield retention(d),8*FPS
    yield regression(d),8*FPS


def render(out,fresh,discs,previous,cede,relative,motiongate,arms=("Cede",),ticks=None):
    d = read(out,fresh,discs,previous,cede,relative,motiongate,arms,ticks)
    save(out,(gate(d),progress(d),regression(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","fresh","discs","previous","cede","relative","motiongate"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
