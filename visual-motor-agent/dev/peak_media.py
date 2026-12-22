"""Task 00373. Find jumps missed by a peak change check on the last 24 targets."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from smooth_media import LENGTH, PALETTE, decision, distances
from suffix_media import panel
from synapse_media import save
from veto_media import COLORS, title


def window(frames,order,t):
    """Show all 32 incoming differences. Only the last 24 count in the decision."""
    if t<33 or t>len(order):
        raise ValueError("Need 32 incoming court changes")
    x = frames[t-2:t+31].astype(np.int16)
    jumps = np.abs(np.diff(x,axis=0)).mean((1,2))
    near,far = distances(frames,t)
    np.testing.assert_array_equal(jumps[-24:],near)
    return SimpleNamespace(jumps=jumps,seams=np.diff(order[t-33:t])!=1,
                           targets=np.arange(t-31,t+1),near=near.max(),far=far.mean(),mean=near.mean())


def contrasts(out,scramble,smooth,prior,number):
    runs = []
    for name in ("Ordered","Random","Chunks"):
        folder = (smooth if name=="Chunks" else scramble)/name
        frames = np.load(folder/"frames.npy",mmap_mode="r")
        with np.load(folder/"stream.npz") as f:
            order = f["order"]
        with np.load(out/name/"selection.npz") as f:
            data = dict(f)
        with np.load(prior/name/"selection.npz") as f:
            old = np.flatnonzero(f["cede"])
            changed = [int(np.count_nonzero(data[k]!=f[k])) for k in ("chosen","writes")]
        rows = {}
        for j in np.flatnonzero(data["agreement"]!=-1):
            t = int(j)+1
            q = window(frames,order,t)
            np.testing.assert_allclose([q.near,q.far],[data["near"][j],data["far"][j]],rtol=0,atol=1e-12)
            q.agreement,q.cut,q.cosine = (float(data[k][j]) for k in ("agreement","required","cosine"))
            q.reason = decision(q.agreement,q.cut,q.cosine,q.near,q.far)
            q.passed = q.reason in ("Exception","Standard")
            q.ok,q.t = bool(data["cede"][j]),t
            rows[t] = q
        opened = np.flatnonzero(data["cede"])
        when = int(opened[0])+1 if len(opened) else None
        if (len(order)!=LENGTH or len(opened)>1 or (when and max(rows)!=when)
                or ("armed" not in data and any(q.ok!=q.passed for q in rows.values()))):
            raise ValueError("Invalid opportunity log")
        runs.append(SimpleNamespace(name=name,frames=frames,order=order,rows=rows,when=when,
                                    old=int(old[0])+1 if len(old) else None,changed=changed,
                                    writes=data["writes"],data=data))
    return SimpleNamespace(number=number,runs=runs)


def overview(d):
    p = Page()
    text = p.text
    release = d.runs[2].when
    title(p,d,"PEAK CHANGE","Routing only    ·    4,096 ticks each",
          f"The grouped shuffle gets a slot at tick {release:,}" if release else "No slot for the grouped shuffle")
    text(28,106,"The old check used average change. The new check uses the largest one-tick change among the same 24 images.",14,NOTE)
    xs = (207,349,493,644,780,901)
    for x,h in zip(xs,("Old release","New release","Tests","Δ choices","Δ writes","Proposals"),strict=True):
        text(x,155,h,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 192+34*j
        if j%2:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,r.name,15,PALETTE[j],True)
        vals = (r.old,r.when,len(r.rows),*r.changed,(r.writes<3).sum())
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}" if v is not None else "None",15,INK,x==349,"mm")
    text(28,302,"Changes compare with vm-00356. Proposals include the initial switch from E. No training took place.",14,NOTE)
    text(28,349,"One square per completed test    ·    the sequence stops at release",16,INK,True)
    for j,r in enumerate(d.runs):
        y = 389+33*j
        text(28,y,r.name,14,PALETTE[j],True)
        for i,q in enumerate(r.rows.values()):
            x = 135+6.1*i
            p.box(x,y-7,x+4,y+7,GOOD if q.ok else BAD if q.reason=="Geometry" else NOTE)
    for x,c,s in ((29,GOOD,"Release"),(226,BAD,"Geometry failed"),(503,NOTE,"Motion failed")):
        p.box(x,492,x+12,504,c)
        text(x+25,498,s,14,NOTE,True)
    text(28,560,"Ordered uses the original court. Random shuffles frames. Chunks shuffles intact eight-frame groups.",14,NOTE)
    return p


def detail(d):
    p = Page()
    text = p.text
    r = d.runs[2]
    title(p,d,"GROUPED SHUFFLE","Mean absolute change    ·    0–255","Which jumps did the motion check see?")
    text(28,106,"Each bar measures change since the preceding image. Squares mark jumps between original eight-frame groups.",14,NOTE)
    for j,t in enumerate((r.old,r.when)):
        q = r.rows[t]
        y = 155+169*j
        text(28,y,f"Tick {t:,}",16,INK,True)
        text(28,y+35,"Release" if q.ok else "Reject",15,GOOD if q.ok else BAD,True)
        text(28,y+69,f"Peak   {q.near:.4f}",14,NOTE)
        for k,(v,seam) in enumerate(zip(q.jumps,q.seams,strict=True)):
            x = 188+23*k
            color = "#a4b2c1" if k<8 else INK
            p.box(x,y+71-30*v,x+14,y+71,color)
            if seam:
                p.box(x+2,y+80,x+12,y+90,BAD)
        text(188,y+114,"First 8 excluded",13,NOTE,True)
        text(372,y+114,f"Last 24    ·    2 × peak = {2*q.near:.4f}    ·    8-tick mean = {q.far:.4f}",14,INK,True)
    q = r.rows[r.when]
    skipped = int(np.argmax(q.jumps[:8]))
    text(28,490,f"Tick {q.targets[skipped]:,} changed by {q.jumps[skipped]:.4f}. Only ticks {q.targets[8]:,}–{r.when:,} contribute to the peak.",16,INK,True)
    text(28,535,"The distance exception needs twice the peak to fall below the mean change across eight ticks.",14,NOTE)
    text(28,569,"The original strict agreement rule can still release a slot on its own. These tests use overlapping histories.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"RECORDED MOTION",f"Tick {t:,}    ·    source frame numbers","What does the router see at a jump?")
    for x,s in ((185,"Previous"),(318,"Current"),(450,"Change"),(637,"Last completed test"),(861,"Proposed slot")):
        text(x,123,s,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 155+135*j
        text(28,y+46,r.name,15,PALETTE[j],True)
        a,b = r.frames[t+29:t+31]
        diff = np.abs(a.astype(np.int16)-b).astype(np.uint8)
        for u,v,label in zip((185,318,450),(a,b,diff),(f"{r.order[t-2]+1:,}",f"{r.order[t-1]+1:,}",f"{diff.mean():.3f}"),strict=True):
            panel(p,u,y,94,v,PALETTE[j] if u==318 else None)
            text(u,y+112,label,14,NOTE,True,"mm")
        q = next((q for i,q in reversed(r.rows.items()) if i<=t),None)
        if q:
            status = "Release" if q.ok else "First pass" if q.passed else "Reject"
            text(637,y+15,f"{status} at {q.t:,}",16,PALETTE[j],True,"mm")
            text(637,y+48,f"Twice peak   {2*q.near:.4f}",14,NOTE,False,"mm")
            text(637,y+80,f"8-tick mean   {q.far:.4f}",14,NOTE,False,"mm")
        else:
            text(637,y+48,"No completed test",14,NOTE,True,"mm")
        for k in range(3):
            u = 861+44*(k-1)
            on = k==r.writes[t-1]
            p.box(u-17,y+31,u+17,y+65,COLORS[k] if on else PALE)
            text(u,y+48,str(k+1),15,"white" if on else NOTE,True,"mm")
    text(28,572,"Change is the mean absolute pixel difference from the last image. Gray slots mean skip. No model training.",14,NOTE)
    return p


def scenes(d):
    c = d.runs[2]
    top = c.when
    skip = top-31+np.argmax(c.rows[top].jumps[:8])
    for t in [*range(33,89),*range(top-32,top+7)]:
        yield event(d,t),3*FPS if t in (c.old,skip,top) else 2
    yield detail(d),10*FPS
    yield overview(d),10*FPS


def render(out,scramble,smooth):
    d = contrasts(out,scramble,smooth,smooth,358)
    save(out,(overview(d),detail(d)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","scramble","smooth"):
        p.add_argument("--"+name,type=Path,required=True)
    render(**vars(p.parse_args()))
