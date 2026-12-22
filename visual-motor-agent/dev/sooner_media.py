"""Task 00377. Compare earlier access with forecast quality on the same recording."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arrivals_media import ARMS, HUES, trial
import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from recover_media import END, JOIN, TICKS, accounting
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import COLORS, title


def summary(row):
    v = row["pct"]
    return (v["joint"],v["D"],v["E"],v["Discs"],v["poison"],rate(row,"paddle"),row["ball"]["hits"])


def arm(out,frames,frozen,i):
    folder = out/"Cede"
    with np.load(folder/"0.npz") as f,np.load(folder/"slow_0.npz") as g:
        base = frozen[f["indices"]]
        tail = f["steps"]-g["steps"]
    np.testing.assert_array_equal(tail[:2],[0,0])
    prefix = np.full(tail[2],2,np.uint8)
    r = C.arm(out,"Cede",TICKS,base,prefix)
    r.name = ARMS[i]
    r.control = trial(folder/"selection.npz",frames,2-i)
    r.count = accounting(r.writes,prefix,JOIN)
    r.permanent = json.loads((folder/f"permanent_score_{END}.json").read_text())["Key"]
    with np.load(folder/f"slow_{END}.npz") as f:
        bank = [*f["values"],base]
    k = r.clips[END,COURT][0]
    with np.load(out/"forecasts"/f"{fingerprint(bank[k])}.npz") as f:
        r.committed = f["Breakout_sample"][0]
    r.early = [t for t,v in r.control.rows.items() if t<JOIN+63 and v.passed]
    r.mixed_e = ((r.keys==3)&r.count.mixed).sum()
    return r


def read(out,recover,discs):
    frames = np.load(recover/"frames.npy",mmap_mode="r")[:END+31]
    if (out/"frames.npy").exists():
        np.testing.assert_array_equal(frames,np.load(out/"frames.npy",mmap_mode="r")[:END+31])
    state,_ = original(discs,960000)
    runs = [arm(root,frames,state["weights"].numpy(),i) for i,root in enumerate((recover,out))]
    history,future = first_case()
    return SimpleNamespace(number=362,frames=frames,runs=runs,history=history,future=future)


def timing(d):
    p = Page()
    text = p.text
    a,b = d.runs
    title(p,d,"RELEASE TIMING","Matched recording    ·    same starting memory",
          f"The relaxed rule starts training {a.when-b.when:,} ticks earlier")
    text(28,108,"Both paths see 4,096 shuffled frames in groups of eight, then 6,000 ordered frames. No reset or switch signal.",14,NOTE)
    text(28,156,"Two consecutive exceptions required    ·    only the motion multiplier changes",16,INK,True)
    for j,r in enumerate(d.runs):
        y = 208+j*46
        text(28,y,r.name,15,HUES[j],True)
        text(146,y,"2 × peak < mean at eight ticks" if not j else "Peak < mean at eight ticks",15,INK,True)
        text(496,y,f"Early single passes   {len(r.early)}",14,NOTE)
        text(930,y,f"Release at {r.when:,}",15,INK,True,"rm")
    text(28,301,"Early passes include shuffled input in the test histories. Neither policy accepted two early blocks in a row.",14,NOTE)
    xs = (216,356,493,614,741,874)
    for x,h in zip(xs,("Ordered","Past 500","Steps","Kept","Still live","Discarded"),strict=True):
        text(x,354,h,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 397+j*43
        text(28,y,r.name,15,HUES[j],True)
        vals = (r.when-JOIN,r.when-JOIN-500,(r.writes==0).sum(),r.count.kept,r.count.live,r.count.lost)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}",15,BAD if x==356 and v>0 else INK,True,"mm")
    text(28,496,"Ordered counts frames before and including release. Steps count court updates. Kept counts permanent steps.",14,NOTE)
    text(28,546,f"Each E key absorbed {b.mixed_e} mixed windows. Their E weight updates rolled back. All kept steps were ordered.",14,NOTE)
    return p


def progress(d):
    p = Page()
    text = p.text
    title(p,d,"OPEN TESTS","Paddle accuracy    ·    percent","Does earlier access improve the final prediction?")
    text(28,108,"All readings use the same 1,024 paddle histories. Difference is Relaxed minus Strict in percentage points.",14,NOTE)
    xs = (184,325,462,592,726,879)
    for x,s in zip(xs,("Ordered","Steps S","Steps R","Strict","Relaxed","Difference"),strict=True):
        text(x,163,s,14,NOTE,True,"mm")
    text(28,163,"Tick",14,NOTE,True)
    for j,t in enumerate((*TICKS,END)):
        y = 204+j*34
        kept = j==len(TICKS)
        if j%2 or kept:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,"Final kept" if kept else f"{t:,}",15,INK,True)
        steps = [r.count.kept if kept else (r.writes[:t]==0).sum() for r in d.runs]
        a,b = [rate(r.permanent if kept else r.scores[t]["Key"],"paddle") for r in d.runs]
        vals = (f"{max(t-JOIN,0):,}",*(f"{v:,}" for v in steps),f"{a:.2f}",f"{b:.2f}",f"{b-a:+.2f}")
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,15,(GOOD if b>a else BAD) if x==879 and b!=a else INK,True,"mm")
    text(28,529,"Steps S and R count court updates for Strict and Relaxed. The final kept row excludes temporary updates.",14,NOTE)
    text(28,567,"The target is 70% at 6,000 ordered frames. The two paths share the same underlying recording.",14,NOTE)
    return p


def forecast(d,t,h=8,kept=False):
    p = Page()
    text = p.text
    title(p,d,"OPEN BREAKOUT",f"Tick {t:,}    ·    +{h}    ·    "+("committed" if kept else "live"),
          "What changes on the first open court history?")
    xs = (148,369,590,811)
    for x,s in zip(xs,("Last input","Strict","Relaxed","Observed"),strict=True):
        text(x,116,s,15,INK,True,"mm")
    panel(p,xs[0],145,140,d.history[-1])
    panel(p,xs[-1],145,140,d.future[h-1])
    for i,r in enumerate(d.runs):
        image = r.committed if kept else r.clips[t,COURT][1]
        panel(p,xs[1+i],145,140,image[h-1],HUES[i])
    text(28,329,"After 6,000 ordered observations    ·    percentages except ball hits out of 1,005",15,INK,True)
    pos = np.linspace(242,889,7)
    for x,s in zip(pos,("A + D","D","E","Food","Poison","Paddle","Ball hits"),strict=True):
        text(x,371,s,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        for j,record in enumerate((r.scores[END]["Key"],r.permanent)):
            y = 409+(2*i+j)*32
            text(28,y,r.name+(" kept" if j else " live"),15,HUES[i],True)
            for x,v in zip(pos,summary(record),strict=True):
                text(x,y,str(v) if x==pos[-1] else f"{v:.2f}",14,INK,True,"mm")
    text(28,565,"Targets    ·    A + D ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. The ball is evaluated separately.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"SAME INPUT",f"Tick {t:,}    ·    ordered frame {t-JOIN:,}","When can each path learn from the court?")
    for j in range(8):
        x = 78+115*j
        panel(p,x,123,86,d.frames[t+23+j])
        text(x,237,f"{t-7+j:,}",14,NOTE,True,"mm")
    for x,s in ((245,"Last test"),(450,"Active writer"),(669,"Court steps"),(862,"Kept")):
        text(x,299,s,15,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 355+65*j
        text(28,y,r.name,16,HUES[j],True)
        q = next(q for u,q in reversed(r.control.rows.items()) if u<=t)
        status = "Release" if q.ok else "First pass" if q.passed else "Reject"
        text(245,y,f"{status} at {q.t:,}",15,INK,True,"mm")
        for i in range(3):
            x = 450+(i-1)*48
            on = r.writes[t-1]==i
            p.box(x-18,y-18,x+18,y+18,COLORS[i] if on else PALE)
            text(x,y,str(i+1),15,"white" if on else NOTE,True,"mm")
        text(669,y,f"{(r.writes[:t]==0).sum():,}",15,INK,True,"mm")
        text(862,y,f"{(r.count.confirmed<=t).sum():,}",15,INK,True,"mm")
    text(28,493,"The exception needs two consecutive passes. Slot 1 resets to the reference weights at release.",15,INK,True)
    text(28,555,"The first 32 court updates become permanent after 32 more consecutive updates. Gray means idle.",14,NOTE)
    return p


def scenes(d):
    for r in reversed(d.runs):
        for t in range(r.when-36,r.when+7):
            yield event(d,t),2*FPS if t in (r.when-32,r.when) else 2
    yield timing(d),8*FPS
    for t in (4596,6000,7096):
        yield forecast(d,t),2*FPS
    for h in range(1,9):
        yield forecast(d,END,h),3*FPS if h==8 else FPS//2
    yield forecast(d,END,kept=True),4*FPS
    yield progress(d),9*FPS


def render(out,recover,discs):
    d = read(out,recover,discs)
    save(out,(timing(d),progress(d),forecast(d,END)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","recover","discs"):
        p.add_argument("--"+name,type=Path,required=True)
    render(**vars(p.parse_args()))
