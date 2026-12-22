"""Task 00371. Show which temporal orders pass the local continuity check."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from isolate_media import isolate
from scramble_media import HUES, LENGTH
from suffix_media import panel
from synapse_media import save
from veto_media import COLORS, title

PALETTE = (*HUES,"#965015")
SHOW = 192


def distances(frames,t):
    """One-based arrival, with 31 earlier images preceding the first arrival."""
    if not 1<=t<=len(frames)-31:
        raise ValueError("No complete window at this tick")
    x = frames[t-1:t+31].astype(np.int16)
    return np.stack([np.abs(x[8:]-x[8-lag:32-lag]).mean((1,2)) for lag in (1,8)])


def decision(agreement,cut,cosine,near,far):
    if agreement>=cut:
        return "Standard"
    if not isolate(agreement,cosine):
        return "Geometry"
    if 2*near>=far:
        return "Motion"
    return "Exception"


def checks(data,frames):
    steps = np.flatnonzero(data["agreement"]!=-1)
    for col in ("near","far"):
        np.testing.assert_array_equal(np.flatnonzero(data[col]!=-1),steps)
    np.testing.assert_array_equal(steps,np.flatnonzero(data["rejected"] | data["cede"]))
    result = {}
    last = 0
    for j in steps:
        t = int(j)+1
        if t<last+32 or not data["requests"][t-32:t].all():
            raise ValueError("Not a fresh 32-request block")
        a,b,c,n,f = (float(data[k][j]) for k in ("agreement","required","cosine","near","far"))
        np.testing.assert_allclose([n,f],distances(frames,t).mean(1),rtol=0,atol=1e-12)
        reason = decision(a,b,c,n,f)
        ok = reason in ("Standard","Exception")
        if (data["isolated"][j]!=isolate(a,c) or ok!=data["cede"][j] or ok==data["rejected"][j]
                or (ok and j!=steps[-1])):
            raise ValueError("Logged allocation disagrees with recorded evidence")
        result[t] = SimpleNamespace(t=t,agreement=a,cut=b,cosine=c,near=n,far=f,ok=ok,reason=reason)
        last = t
    return result


def read(out,scramble):
    runs = []
    for name in ("Ordered","Random","Chunks"):
        source = (out if name=="Chunks" else scramble)/name
        frames = np.load(source/"frames.npy",mmap_mode="r")
        with np.load(source/"stream.npz") as f:
            order = f["order"]
        with np.load(out/name/"selection.npz") as f:
            data = dict(f)
        if frames.shape!=(31+LENGTH,64,64) or data["writes"].shape!=(LENGTH,):
            raise ValueError("Missing motion recording or proposed writes")
        np.testing.assert_array_equal(np.sort(order),np.arange(LENGTH))
        if name=="Ordered":
            np.testing.assert_array_equal(order,np.arange(LENGTH))
        else:
            np.testing.assert_array_equal(frames[:31],runs[0].frames[:31])
            np.testing.assert_array_equal(frames[31:],runs[0].frames[31+order])
        if name=="Chunks" and (np.any(np.diff(order.reshape(-1,8),axis=1)!=1) or np.any(order[::8]%8)):
            raise ValueError("Broken source groups")
        rows = checks(data,frames)
        when = next((t for t,q in rows.items() if q.ok),None)
        old,same = None,None
        if name!="Chunks":
            with np.load(source/"selection.npz") as f:
                releases = np.flatnonzero(f["cede"])
                old = int(releases[0])+1 if len(releases) else None
                same = all(np.array_equal(f[k],data[k]) for k in ("chosen","writes"))
        runs.append(SimpleNamespace(name=name,order=order,frames=frames,rows=rows,when=when,old=old,
                                    same=same,writes=data["writes"]))
    return SimpleNamespace(number=356,runs=runs)


def selected(r):
    """First two opportunities per arm, and any later release."""
    times = list(r.rows)[:2]
    if r.when and r.when not in times:
        times.append(r.when)
    return [r.rows[t] for t in times]


def conclusion(d):
    a,b,c = d.runs
    if a.when!=75 or not a.same:
        return "The ordered recording changed its decisions"
    if b.when:
        return "Shuffling individual frames still gets a slot"
    if c.when:
        return "Shuffled groups of eight frames get a slot"
    return "Neither shuffled recording gets a slot"


def overview(d):
    p = Page()
    text = p.text
    title(p,d,"LOCAL CONTINUITY","4,096 ticks each    ·    no training",conclusion(d))
    text(28,105,"Ordered plays the original court. Random shuffles frames. Chunks keeps order within shuffled groups of eight.",14,NOTE)
    xs = (234,378,511,655,769,885)
    for x,h in zip(xs,("Neighbors","Old release","New release","Tests","Motion veto","Proposals"),strict=True):
        text(x,151,h,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 189+i*36
        if i%2:
            p.box(20,y-17,940,y+17,PALE)
        text(28,y,r.name,15,PALETTE[i],True)
        vals = (f"{np.count_nonzero(np.abs(np.diff(r.order))==1):,} / 4,095",
                "Untested" if r.same is None else str(r.old or "None"),str(r.when or "None"),
                str(len(r.rows)),str(sum(q.reason=="Motion" for q in r.rows.values())),
                f"{(r.writes<3).sum():,}")
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,x==511,"mm")
    text(28,305,"Neighbors count consecutive source images in either direction. Old releases are from vm-00355.",14,NOTE)
    text(28,336,"Proposals count all eligible writes, including the initial E transition. No model parameters change.",14,NOTE)
    text(28,386,"When is a slot released?",17,INK,True)
    text(28,426,"After 32 requests, agreement at or above the familiar cutoff still suffices. Otherwise two checks must pass.",14,NOTE)
    text(28,463,"1    Geometry    ·    agreement ≥0.5, nearest cosine <0.5 and agreement ≥ twice the cosine.",15,INK,True)
    text(28,500,"2    Motion    ·    twice the one-tick change must be smaller than the eight-tick change.",15,INK,True)
    text(28,555,"Motion veto counts blocks that passed geometry but failed the new motion check. Tests end on release.",14,NOTE)
    return p


def evidence(d):
    p = Page()
    text = p.text
    title(p,d,"RELEASE TESTS","Mean absolute changes    ·    0–255","Which condition decided each early test?")
    text(28,105,"First two tests per recording, plus any later release. Each test compares 24 images at both lags.",14,NOTE)
    xs = (179,279,384,486,585,685,846)
    for x,h in zip(xs,("Tick","Agreement","Cutoff","Cosine","1 tick","8 ticks","Decision"),strict=True):
        text(x,153,h,14,NOTE,True,"mm")
    j = 0
    for i,r in enumerate(d.runs):
        for q in selected(r):
            y = 192+j*34
            if i%2:
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,r.name,15,PALETTE[i],True)
            vals = (str(q.t),*(f"{v:.4f}" for v in (q.agreement,q.cut,q.cosine,q.near,q.far)),
                    ("Release" if q.ok else "Reject")+" · "+q.reason)
            for x,s in zip(xs,vals,strict=True):
                text(x,y,s,14,INK,x==846,"mm")
            j += 1
    a,b,c = d.runs
    text(28,488,"Ordered key choices and proposed writes "+("match" if a.same else "differ from")+" vm-00355.",15,INK,True)
    if c.when:
        q = c.rows[c.when]
        if q.reason=="Exception":
            text(28,528,f"At tick {c.when}, Chunks passes the motion check    ·    2 × {q.near:.4f} = {2*q.near:.4f} < {q.far:.4f}.",15,INK,True)
    text(28,570,"The test evaluates allocation only. There are no accuracy measurements on the new paths.",14,NOTE)
    return p


def detail(d):
    p = Page()
    text = p.text
    t = d.runs[2].when or 75
    title(p,d,"SOURCE ORDER",f"Ticks {t-23}–{t}    ·    all three recordings",
          "What can survive a shuffle of short sequences?")
    text(28,104,"Each square shows whether the preceding image was the original predecessor. Bars show absolute change.",14,NOTE)
    for i,r in enumerate(d.runs):
        y = 152+125*i
        text(28,y,r.name,15,PALETTE[i],True)
        values = distances(r.frames,t)
        neighbors = np.diff(r.order[t-25:t])==1
        for k,matched in enumerate(neighbors):
            x = 185+30*k
            p.box(x,y-7,x+15,y+8,GOOD if matched else BAD)
            for j,col in enumerate((INK,"#a1aec0")):
                u = x+9*j
                p.box(u,y+86-23*values[j,k],u+6,y+86,col)
        text(28,y+35,f"{neighbors.sum()}/24 in order",14,NOTE)
        text(28,y+66,f"{values[0].mean():.3f}  /  {values[1].mean():.3f}",14,INK,True)
    for x,s,col in ((28,"Original step",GOOD),(225,"New neighbor",BAD),(435,"1-tick change",INK),(664,"8-tick change","#a1aec0")):
        p.box(x,514,x+15,529,col)
        text(x+25,522,s,14,NOTE,True)
    text(28,568,"Numbers on the left are the 1-tick and 8-tick means. All bars use the same 0–3 scale.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"RECORDED MOTION",f"Tick {t}    ·    original frame numbers","Does a short sequence look continuous?")
    for x,h in ((180,"8 earlier"),(300,"1 earlier"),(420,"Now"),(616,"Latest test"),(851,"Proposed slot")):
        text(x,122,h,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 153+137*i
        text(28,y+48,r.name,15,PALETTE[i],True)
        for lag,x in ((8,180),(1,300),(0,420)):
            u = t-lag
            panel(p,x,y,93,r.frames[30+u],None if lag else PALETTE[i])
            text(x,y+111,f"{r.order[u-1]+1:,}" if u>0 else "E",14,NOTE,True,"mm")
        q = next((q for j,q in reversed(r.rows.items()) if j<=t),None)
        if q:
            text(616,y+19,("Released" if q.ok else "Rejected")+f" at {q.t}",16,PALETTE[i],True,"mm")
            text(616,y+52,f"1 tick  {q.near:.3f}    ·    8 ticks  {q.far:.3f}",14,NOTE,False,"mm")
            text(616,y+84,q.reason,14,INK,True,"mm")
        else:
            text(616,y+48,"No completed test",15,NOTE,True,"mm")
        for a in range(3):
            u = 851+46*(a-1)
            on = r.writes[t-1]==a
            p.box(u-18,y+30,u+18,y+66,COLORS[a] if on else PALE)
            text(u,y+48,str(a+1),15,"white" if on else NOTE,True,"mm")
    text(28,573,"Motion passes if twice the 1-tick change is below the 8-tick change. Gray slots mean skip. No training.",14,NOTE)
    return p


def scenes(d):
    special = {q.t for r in d.runs for q in selected(r)}
    for t in sorted(set(range(1,SHOW+1))|special):
        yield event(d,t),2*FPS if t in special or t==1 else 1
    yield detail(d),8*FPS
    yield evidence(d),9*FPS
    yield overview(d),9*FPS


def render(out,scramble):
    d = read(out,scramble)
    save(out,(overview(d),evidence(d),detail(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--scramble",type=Path,required=True)
    render(**vars(parser.parse_args()))
