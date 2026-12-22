"""Task 00370. Compare release and frame changes under two playback orders."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
from isolate_media import isolate
from scramble_inputs import LENGTH
from suffix_media import panel
from synapse_media import save
from veto_media import COLORS, title

HUES = (GOOD,"#734ba8")
SHOW = 224


def changes(frames):
    """Tick one compares the first court frame with the last preceding letter frame."""
    return np.abs(np.diff(frames[30:].astype(np.int16),axis=0)).mean(axis=(1,2))


def blocks(record,change):
    """Match each test with the 32 changes entering its consecutive requests."""
    end = np.flatnonzero(record["agreement"]!=-1)
    if not np.array_equal(end,np.flatnonzero(record["cede"] | record["rejected"])):
        raise ValueError("Incomplete test log")
    rows = {}
    last = 0
    for j in end:
        t = int(j)+1
        if t<last+32 or not record["requests"][t-32:t].all():
            raise ValueError("Missing or overlapping requests")
        a,b,c = (float(record[k][j]) for k in ("agreement","required","cosine"))
        extra = isolate(a,c)
        ok = a>=b or extra
        if (record["isolated"][j]!=extra or record["cede"][j]!=ok
                or record["rejected"][j]==ok or (ok and j!=end[-1])):
            raise ValueError("Invalid release decision")
        rows[t] = SimpleNamespace(tick=t,value=a,required=b,cosine=c,ok=ok,
                                  change=change[t-32:t].mean(),extra=extra)
        last = t
    return rows


def arm(folder):
    frames = np.load(folder/"frames.npy",mmap_mode="r")
    loss = np.load(folder/"loss.npy")
    with np.load(folder/"stream.npz") as f:
        order = f["order"]
    with np.load(folder/"selection.npz") as f:
        data = dict(f)
    if (frames.shape!=(31+LENGTH,64,64) or loss.shape!=(LENGTH,2)
            or data["writes"].shape!=(LENGTH,) or np.any(data["writes"]>3)):
        raise ValueError("Invalid recording length or proposed slot")
    np.testing.assert_array_equal(np.sort(order),np.arange(LENGTH))
    delta = changes(frames)
    rows = blocks(data,delta)
    when = next((t for t,r in rows.items() if r.ok),None)
    return SimpleNamespace(name=folder.name,frames=frames,order=order,loss=loss.mean(0,dtype=float),
                           delta=delta,blocks=rows,when=when,writes=data["writes"],
                           adjacent=np.count_nonzero(np.abs(np.diff(order))==1))


def read(out):
    a,b = (arm(out/name) for name in ("Ordered","Random"))
    np.testing.assert_array_equal(a.order,np.arange(LENGTH))
    np.testing.assert_array_equal(b.frames[:31],a.frames[:31])
    np.testing.assert_array_equal(b.frames[31:],a.frames[31+b.order])
    return SimpleNamespace(number=355,runs=(a,b))


def headline(d):
    a,b = d.runs
    if a.when and b.when and b.when<a.when:
        return f"Shuffled frames get a slot {a.when-b.when} ticks earlier"
    if a.when and b.when:
        return ("Both orders release a slot at the same tick" if a.when==b.when
                else "Both orders release a slot")
    return "Only the ordered court releases a slot" if a.when else "The ordered control failed to release"


def decisions(d):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT", "Routing only    ·    4,096 frames per order",headline(d))
    text(28,106,"Each arm sees the same frames and starts with the same memory. No model weights change.",15,NOTE)
    xs = (211,337,453,568,674,814)
    for x,s in zip(xs,("Ticks","Agreement","Cutoff","Cosine","Change","Decision"),strict=True):
        text(x,151,s,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        times = list(r.blocks)
        for i,t in enumerate(times[:1]+times[-1:] if len(times)>1 else times):
            q = r.blocks[t]
            y = 188+(2*j+i)*34
            if j:
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,r.name,15,HUES[j],True)
            result = ("Exception" if q.value<q.required else "Standard") if q.ok else "Reject"
            vals = (f"{t-31}–{t}",f"{q.value:.4f}",f"{q.required:.4f}",f"{q.cosine:.4f}",
                    f"{q.change:.3f}","Release · "+result if q.ok else result)
            for x,s in zip(xs,vals,strict=True):
                text(x,y,s,14,INK,x in (337,814),"mm")
    a,b = d.runs
    if b.when in a.blocks and not a.blocks[b.when].ok and len(b.blocks)==1:
        l,r = a.blocks[b.when],b.blocks[b.when]
        if r.value<l.value and r.cosine<l.cosine:
            text(28,293,f"At tick {b.when}, the shuffled block agrees less internally but is farther from its nearest familiar key.",15,INK,True)
    text(28,329,"First and last completed tests. Change averages 32 incoming absolute pixel differences on the 0–255 scale.",14,NOTE)
    text(28,364,"Agreement is the length of the mean signature. The standard test compares it with a familiar key’s cutoff.",14,NOTE)
    text(28,395,"The exception requires agreement ≥0.5, nearest cosine <0.5 and agreement ≥ twice that cosine.",14,INK,True)
    cols = (191,309,441,578,708,846)
    for x,s in zip(cols,("Rejects","Release","Slot 1","Slot 2","Slot 3","Skipped"),strict=True):
        text(x,443,s,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 478+34*j
        text(28,y,r.name,15,HUES[j],True)
        vals = (len(r.blocks)-int(bool(r.when)),r.when or "—",*np.bincount(r.writes,minlength=4))
        for x,v in zip(cols,vals,strict=True):
            text(x,y,f"{v:,}" if isinstance(v,(int,np.integer)) else v,15,INK,True,"mm")
    text(28,564,"Slot counts are proposed writes only. Tests stop at release. The initial proposals continue the outgoing E stream.",14,NOTE)
    return p


def motion(d):
    p = Page()
    text = p.text
    title(p,d,"RECORDED MOTION","Same pixels    ·    different neighbors","How abrupt is the change from one frame to the next?")
    text(28,107,"Mean absolute pixel difference from the previous frame, averaged over 32 ticks. The router never sees this statistic.",14,NOTE)
    x = lambda t: 73+839*(t-33)/(SHOW-33)
    y = lambda v: 343-72*v
    for k in range(4):
        p.box(73,y(k),912,y(k)+1,PALE)
        text(56,y(k),str(k),14,NOTE,True,"rm")
    for j,r in enumerate(d.runs):
        points = [(2*x(t),2*y(r.delta[t-32:t].mean())) for t in range(33,SHOW+1)]
        p.draw.line(points,fill=HUES[j],width=5)
        for t,q in r.blocks.items():
            if 33<=t<=SHOW:
                u,v = x(t),y(q.change)
                p.box(u-5,v-5,u+5,v+5,HUES[j])
                text(u,v-19,"Release" if q.ok else "Reject",13,HUES[j],True,"mm")
    for t in (33,75,112,150,187,SHOW):
        text(x(t),363,str(t),13,NOTE,True,"mm")
    text(480,389,"Tick at end of window    ·    each window spans 32 court-to-court changes",14,NOTE,False,"mm")
    xs = (246,434,637,838)
    for u,h in zip(xs,("Neighbor pairs","Mean change","Latent MSE","Pixel MSE"),strict=True):
        text(u,433,h,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        k = 468+34*j
        text(28,k,r.name,15,HUES[j],True)
        for u,s in zip(xs,(f"{r.adjacent:,} / 4,095",f"{r.delta[1:].mean():.4f}",*(f"{v:.6f}" for v in r.loss)),strict=True):
            text(u,k,s,15,INK,True,"mm")
    text(28,543,"Pairs count original neighbors in either direction. Mean change covers all 4,095 court-to-court transitions.",14,NOTE)
    text(28,574,"Reference errors use all 4,096 windows and the frozen predictor. They include the switch from letters.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"PLAYBACK",f"Tick {t} of {SHOW} shown","Can the router tell continuous motion from shuffled frames?")
    text(28,104,"The counters show the original frame numbers. Each rightmost tile shows the absolute pixel difference.",15,NOTE)
    for j,r in enumerate(d.runs):
        x = 240+480*j
        text(x,148,r.name,18,HUES[j],True,"mm")
        prev,now = r.frames[t+29:t+31]
        diff = np.abs(now.astype(np.int16)-prev).astype(np.uint8)
        images = (prev,now,diff)
        labels = (f"Frame {r.order[t-2]+1:,}" if t>1 else "Last E",f"Frame {r.order[t-1]+1:,}","Difference")
        for u,a,h in zip((x-143,x,x+143),images,labels,strict=True):
            panel(p,u,179,122,a,HUES[j] if u==x else None)
            text(u,329,h,14,NOTE,True,"mm")
        text(x,366,f"Mean change   {r.delta[t-1]:.3f}   /   255",16,INK,True,"mm")
        row = next((v for u,v in reversed(r.blocks.items()) if u<=t),None)
        if row:
            status = "Released" if row.ok else "Rejected"
            text(x,411,f"{status} at tick {row.tick}    ·    agreement {row.value:.4f}",16,HUES[j],True,"mm")
            text(x,442,f"Cutoff {row.required:.4f}    ·    twice the cosine {2*row.cosine:.4f}",14,NOTE,False,"mm")
        else:
            text(x,411,"No completed block",16,NOTE,True,"mm")
        text(x-48,502,"Proposed slot",15,INK,True,"rm")
        for k in range(3):
            u = x-14+48*k
            active = r.writes[t-1]==k
            p.box(u-18,484,u+18,520,COLORS[k] if active else PALE)
            text(u,502,str(k+1),15,"white" if active else NOTE,True,"mm")
    text(480,563,"All gray means skip. This playback records routing only. No gradients or accuracy tests.",15,NOTE,False,"mm")
    return p


def scenes(d):
    pause = {t for r in d.runs for t in r.blocks if t<=SHOW}
    for t in range(1,SHOW+1):
        yield event(d,t),2*FPS if t in pause or t==1 else 1
    yield decisions(d),10*FPS
    yield motion(d),9*FPS


def render(out):
    d = read(out)
    save(out,(decisions(d),motion(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
