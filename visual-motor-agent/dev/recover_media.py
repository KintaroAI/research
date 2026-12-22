"""Task 00375. Show the cost of waiting and the learning that follows release."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
import peak_media as P
from recover_inputs import END, JOIN, TICKS
from smooth_media import decision
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from twice_media import intervals
from veto_media import COLORS, title


def opportunities(data,frames,order):
    checks = {}
    for i in np.flatnonzero(data["agreement"]!=-1):
        t = int(i)+1
        q = P.window(frames,order,t)
        np.testing.assert_allclose([q.near,q.far],[data["near"][i],data["far"][i]],rtol=0,atol=1e-12)
        q.reason = decision(*(data[k][i] for k in ("agreement","required","cosine")),q.near,q.far)
        q.passed = q.reason in ("Exception","Standard")
        q.ok = bool(data["cede"][i])
        checks[t] = q
    return checks,intervals(data["requests"],data["armed"],checks)


def accounting(writes,prior,join):
    """Separate the two switch regions from the pure court windows by source time."""
    all_writes = np.r_[prior,writes]
    book = B.ledger(all_writes,3)
    status = B.state(book,len(all_writes),len(prior))
    t = np.arange(1,len(writes)+1)
    mixed = (t<=31)|((t>join)&(t<=join+31))
    kept = status==B.KEPT
    if (kept&(mixed|(t<=join)|(writes!=0))).any():
        raise ValueError("Unexpected permanent update outside the ordered court")
    return SimpleNamespace(kept=kept.sum(),lost=(status==B.LOST).sum(),
                           live=np.isin(status,[B.LIVE,B.PENDING]).sum(),mixed=mixed,
                           confirmed=book.kept[len(prior):]-len(prior))


def read(out,isolate,discs):
    root = out/"Cede"
    frames = np.load(out/"frames.npy",mmap_mode="r")[:END+31]
    with np.load(out/"stream.npz") as f:
        order = f["order"]
    source = np.load(isolate/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[31:],source[31+order])
    np.testing.assert_array_equal(order[JOIN:],np.arange(JOIN,END))
    with np.load(root/"selection.npz") as f:
        route = dict(f)
    state,_ = original(discs,960000)
    with np.load(root/"0.npz") as f,np.load(root/"slow_0.npz") as g:
        base = state["weights"].numpy()[f["indices"]]
        tail = f["steps"]-g["steps"]
    np.testing.assert_array_equal(tail[:2],[0,0])
    prior = np.full(tail[2],2,np.uint8)
    r = C.arm(out,"Cede",TICKS,base,prior)
    counts = accounting(r.writes,prior,JOIN)
    checks,spans = opportunities(route,frames,order)
    terminal = json.loads((root/f"permanent_score_{END}.json").read_text())["Key"]
    with np.load(root/f"slow_{END}.npz") as f:
        bank = [*f["values"],base]
    k = int(route["Breakout_route"][-1,0])
    with np.load(out/"forecasts"/f"{fingerprint(bank[k])}.npz") as f:
        confirmed = f["Breakout_sample"][0]
    context = json.loads((isolate/"Cede"/"score_6000.json").read_text())["Key"]
    history,future = first_case()
    return SimpleNamespace(number=360,frames=frames,order=order,r=r,checks=checks,spans=spans,
                           terminal=terminal,confirmed=confirmed,counts=counts,context=context,
                           history=history,future=future)


def gate(d):
    p = Page()
    text = p.text
    r = d.r
    ordered = r.when-JOIN
    title(p,d,"CONTINUOUS STREAM","4,096 shuffled    +    6,000 ordered",
          f"Court training starts on ordered frame {ordered:,}")
    text(28,107,"Groups of eight frames arrive in random order. The next 6,000 arrive in order without a reset or switch signal.",14,NOTE)
    early = sum(q.passed and t<JOIN+63 for t,q in d.checks.items())
    text(28,148,f"Early single-block passes    {early}    ·    target 500 ordered frames    ·    delay {ordered-500:+,} frames",15,INK,True)
    text(28,193,"Every first pass and the next block",16,INK,True)
    xs = (282,394,513,624,751,883)
    for x,s in zip(xs,("Tick","2 × peak","8-tick mean")*2,strict=True):
        text(x,232,s,14,NOTE,True,"mm")
    for j,(a,b,status) in enumerate(d.spans):
        y = 269+37*j
        if j%2:
            p.box(20,y-17,940,y+17,PALE)
        text(28,y,"Groups" if a<=JOIN else "Ordered",15,INK,True)
        text(130,y,status,15,GOOD if status=="Release" else BAD,True)
        for k,t in enumerate((a,b)):
            q = d.checks[t]
            vals = (f"{t:,}",f"{2*q.near:.4f}",f"{q.far:.4f}")
            for x,v in zip(xs[k*3:k*3+3],vals,strict=True):
                text(x,y,v,15,INK,True,"mm")
    text(28,391,"The exception needs two consecutive passes. For each, twice the largest one-step change must be below",14,NOTE)
    text(28,418,"the mean eight-step change. All six blocks passed the distance check. No strict agreement test succeeded.",14,NOTE)
    mixed = d.counts.mixed
    keys = int(((r.keys!=255)&mixed).sum())
    text(28,469,f"{d.counts.kept:,} confirmed updates    ·    {d.counts.live:,} still live    ·    {d.counts.lost:,} discarded",17,INK,True)
    text(28,516,f"The first {keys} mixed windows entered the E key. Their weight changes rolled back. The key changes remained.",14,NOTE)
    text(28,561,"Every newly confirmed update came from the ordered court. Blocks share some underlying images.",14,NOTE)
    return p


def scores(d):
    p = Page()
    text = p.text
    title(p,d,"OPEN TESTS","Visual reader    ·    live vs committed","How much does the court specialist learn?")
    text(28,107,"Live readings include any pending changes. The final kept row uses permanent weights on the same histories.",14,NOTE)
    xs = np.linspace(191,892,9)
    for x,h in zip(xs,("Ordered","Steps","Paddle","Ball hits","A + D","D","E","Food","Poison"),strict=True):
        text(x,153,h,14,NOTE,True,"mm")
    text(28,153,"Tick",14,NOTE,True)
    for j,t in enumerate((*TICKS,END)):
        y = 190+j*33
        kept = j==len(TICKS)
        if j%2 or kept:
            p.box(20,y-15,940,y+15,PALE)
        q = d.terminal if kept else d.r.scores[t]["Key"]
        text(28,y,"Final kept" if kept else f"{t:,}",15,GOOD if kept else INK,True)
        steps = d.counts.kept if kept else (d.r.writes[:t]==0).sum()
        vals = (f"{max(0,t-JOIN):,}",f"{steps:,}",f"{rate(q,'paddle'):.2f}",str(q['ball']['hits']),
                *(f"{q['pct'][k]:.2f}" for k in ("joint","D","E","Discs","poison")))
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,14,INK,x==xs[2],"mm")
    text(28,494,"Steps count court updates. Scores are percentages except ball hits out of 1,005. Paddle target is 70%.",14,NOTE)
    text(28,535,f"For context, vm-00353 reached {rate(d.context,'paddle'):.2f}% paddle on its first 6,000 frames, starting 4,096 frames earlier.",14,NOTE)
    text(28,571,"The targets for earlier skills are A + D ≥60%, D and E ≥80%, and food ≥45%.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    label = "Shuffled" if t<=JOIN else f"Ordered frame {t-JOIN:,}"
    title(p,d,"OBSERVATIONS",f"Tick {t:,}    ·    {label}","What evidence unlocks a court update?")
    text(28,110,"Last eight arriving frames. Numbers identify their original positions in the court recording.",15,NOTE)
    for j in range(8):
        i = t-8+j
        x = 80+114*j
        panel(p,x,159,92,d.frames[31+i],GOOD if i>=JOIN else NOTE)
        text(x,278,f"{d.order[i]+1:,}",14,INK,True,"mm")
    k = next(i for i in reversed(d.checks) if i<=t)
    q = d.checks[k]
    verdict = "Release" if q.ok else "First pass" if q.passed else "Reject"
    text(28,333,f"Last test at {k:,}    ·    {verdict}    ·    twice peak {2*q.near:.4f}    ·    eight-tick mean {q.far:.4f}",16,INK,True)
    text(28,411,"Active writer",16,INK,True)
    for j in range(3):
        x = 193+52*j
        active = d.r.writes[t-1]==j
        p.box(x-20,391,x+20,431,COLORS[j] if active else PALE)
        text(x,411,str(j+1),16,"white" if active else NOTE,True,"mm")
    text(381,411,f"Court updates    {(d.r.writes[:t]==0).sum():,}    ·    confirmed    {(d.counts.confirmed<=t).sum():,}",16,INK,True)
    text(28,497,"The first 32 updates become permanent after 32 more uninterrupted updates. Gray slots mean no training.",14,NOTE)
    text(28,556,"Source positions and order labels explain the recording. They do not inform the router.",14,NOTE)
    return p


def forecast(d,h):
    p = Page()
    text = p.text
    title(p,d,"OPEN BREAKOUT",f"First open history    ·    +{h}","How does the live forecast compare with kept weights?")
    text(28,114,"All predictions use the same 24 observed frames. The final two forecasts differ only in the weight snapshot.",14,NOTE)
    xs = (104,292,480,668,856)
    for x,s in zip(xs,("Last input","Before release","Final live","Final kept","Observed"),strict=True):
        text(x,188,s,16,INK,True,"mm")
    images = (d.history[-1],d.r.clips[4596,COURT][1][h-1],d.r.clips[END,COURT][1][h-1],d.confirmed[h-1],d.future[h-1])
    for x,im in zip(xs,images,strict=True):
        panel(p,x,228,146,im)
    for x,s in zip(xs[1:4],("Tick 4,596","Tick 10,096","Tick 10,096"),strict=True):
        text(x,416,s,15,NOTE,True,"mm")
    text(28,492,"The paddle and ball are scored at +8 using a two-pixel tolerance. This example is fixed across all horizons.",14,NOTE)
    text(28,553,"Paddle accuracy and visible ball hits use all open histories with the corresponding target.",14,NOTE)
    return p


def scenes(d):
    pauses = {t for a,b,_ in d.spans for t in (a,b)}
    first_kept = int(d.counts.confirmed.min())
    for start,stop in ((2851,2892),(JOIN-10,JOIN+14),(5059,d.r.when+2),(first_kept-4,first_kept+1)):
        for t in range(start,stop):
            yield event(d,t),2*FPS if t in pauses or t in (JOIN+1,first_kept) else 1
    yield gate(d),8*FPS
    for h in range(1,9):
        yield forecast(d,h),3*FPS if h==8 else FPS//2
    yield scores(d),10*FPS


def render(out,isolate,discs):
    d = read(out,isolate,discs)
    save(out,(gate(d),scores(d),forecast(d,8)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","isolate","discs"):
        p.add_argument("--"+name,type=Path,required=True)
    render(**vars(p.parse_args()))
