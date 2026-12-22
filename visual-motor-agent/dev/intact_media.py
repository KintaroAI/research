"""Task 00359. Compare the fresh guarded run with immediate key incorporation."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cross_data
import readme_images as P
from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
import guard_media as G
import nearby_inputs
import nearby_media as N
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import title


def first(before,after):
    """Select by saved reading and then by history row, without consulting any outcomes."""
    if before.shape!=after.shape or before.ndim!=2:
        raise ValueError("Need aligned history selections")
    rows = np.argwhere(before!=after)
    return tuple(map(int,rows[0])) if len(rows) else None


def read(out,relative,nearby,discs,arms=("Cede",),ticks=None):
    d = N.read(out,relative,discs,arms,ticks)
    d.number = 344
    np.testing.assert_array_equal(d.frames,np.load(nearby/"frames.npy",mmap_mode="r")[:6031])
    with np.load(nearby/"Cede"/"selection.npz") as old, np.load(out/"Cede"/"selection.npz") as f:
        np.testing.assert_array_equal(old["ticks"],f["ticks"])
        before,after = old["F_route"],f["F_route"]
        d.read_changes = (before!=after).sum(1)
        d.counts = np.stack([(r==1).sum(1) for r in (before,after)])
        d.proposals = [int((r["chosen"][31:]==2).sum()) for r in (old,f)]
        d.added = [int(r["counts"][-1,2]-r["counts"][0,2]) for r in (old,f)]
        d.drift = []
        for r in (old,f):
            a,b = r["sums"][[0,-1],2].astype(float)
            cosine = a@b/np.linalg.norm(a)/np.linalg.norm(b)
            d.drift.append(0. if np.array_equal(a,b) else np.degrees(np.arccos(np.clip(cosine,-1.,1.))))
        d.added_f = int(f["incorporated"][31:].sum())
        d.buffers = f["work"][0].nbytes+f["pending"][0].nbytes
        d.arrival = SimpleNamespace(name="Arrival",n=3,keys=np.stack((old["chosen"],f["chosen"])),
                 writes=np.stack((old["writes"],f["writes"])),frames=d.frames,
                 full=np.r_[np.full(31,4),np.full(6000,5)],
                 promoted=f["promoted"],immediate=np.isin(old["chosen"],(1,2,3)))
        d.arrival.run,promoted,used = G.accounting(f["writes"],3)
        np.testing.assert_array_equal(used,f["incorporated"])
        np.testing.assert_array_equal(promoted,f["promoted"])
    d.example = None
    pair = first(before,after)
    if pair is not None:
        time,row = pair
        t = d.ticks[time]
        f = nearby_inputs.exam()
        a,b = divmod(row,128)
        images = cross_data.render(np.vstack((f["history"][a,b,[-8,-1]],f["future"][a,b,6])))
        cells = np.flatnonzero(f["future"][a,b,6]!=cross_data.exam("D")["future"][a,b,6])
        panels = []
        state,_ = original(discs,960000)
        for root,route in ((nearby,before),(out,after)):
            k = int(route[time,row])
            with np.load(root/"Cede"/f"{t}.npz") as checkpoint:
                v = state["weights"].numpy()[checkpoint["indices"]] if k==3 else checkpoint["values"][k]
            with np.load(root/"forecasts"/f"{fingerprint(v)}.npz") as q:
                panels.append((G.destination(3,k),q["F_pixels"][row]))
        d.example = t,row,images,cells,panels
    d.old = {t:json.loads((nearby/"Cede"/f"score_{t}.json").read_text())["Key"]["pct"] for t in d.ticks}
    return d


def compare(d):
    p = Page()
    text = p.text
    title(p,d,"ROUTING MEMORY","Fresh training    ·    6,000 ticks","What changes when the D key waits for confirmation?")
    xs = (327,531,720,881)
    for x,name in zip(xs,("F → D proposals","Added to D","D key angle","F → D reads"),strict=True):
        text(x,131,name,15,NOTE,True,"mm")
    for j,name in enumerate(("Immediate","Guarded")):
        y = 177+j*46
        if j:
            p.box(20,y-19,940,y+19,PALE)
        text(28,y,name,17,INK,True)
        for x,n in zip(xs,(d.proposals[j],d.added[j],f"{d.drift[j]:.4f}°",f"{d.counts[j,-1]}/896"),strict=True):
            text(x,y,str(n),16,INK,True,"mm")
    text(28,268,"Proposals use F-only training windows. Reads count the open F histories sent to D at the final checkpoint.",14,NOTE)
    xs = np.linspace(232,875,5)
    for x,s in zip(xs,("Changed reads","F old","F guarded","D + F old","D + F guarded"),strict=True):
        text(x,320,s,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 356+32*i
        old,new = d.old[t],d.scores[t,""]["pct"]
        text(28,y,f"{t:,}",15,INK,True)
        text(xs[0],y,str(d.read_changes[i]),15,INK,True,"mm")
        for x,v in zip(xs[1:],(old["F"],new["F"],old["DF"],new["DF"]),strict=True):
            text(x,y,f"{v:.2f}%",15,INK,True,"mm")
    text(28,501,"F uses all 14,336 cells. Paired D + F counts both answers on 2,688 conflicts. Reads are compared at each tick.",14,NOTE)
    text(28,551,f"Two key buffers add {d.buffers:,} bytes. Guarded incorporated {d.added_f:,} F-only examples into its keys.",16,INK,True)
    return p


def changed(d):
    t,row,images,cells,panels = d.example
    p = Page()
    text = p.text
    title(p,d,"FIRST CHANGED READ",f"Tick {t:,}    ·    F row {row}","Which prediction reaches the reader?")
    text(28,116,"First changed F selection, ordered by tick and then by zero-based row. Gold marks the three conflicting cells.",15,NOTE)
    for x,label,img in zip((111,293,475,657,839),("−7","Last input","Immediate","Guarded","Observed +7"),
                           (images[0],images[1],panels[0][1],panels[1][1],images[2]),strict=True):
        text(x,196,label,16,INK,True,"mm")
        N.highlight(p,x,228,img,cells)
    for x,(name,_) in zip((475,657),panels,strict=True):
        text(x,398,name,15,GOOD,True,"mm")
    text(28,481,"The reader always gives an answer, including when the writer refuses to learn from that pattern.",16,INK,True)
    text(28,541,"This comparison uses each run’s own archived forecast on the same 24 observed frames.",15,NOTE)
    return p


def event(d,i):
    page = G.event(d,d.arrival,i)
    page.box(0,563,960,600,P.SURFACE)
    page.text(28,578,"First 96 ticks of F. Both runs still use the original 32-proposal delay before updating a specialist.",14,NOTE)
    return page


def trajectory(d):
    page = N.trajectory(d)
    page.box(0,506,960,544,P.SURFACE)
    live,kept = (d.scores[6000,m]["DF"] for m in N.MODES)
    page.text(28,525,f"Both right through the 6k test    ·    final live {live:,} of 2,688    ·    final permanent {kept:,} of 2,688",15,INK,True)
    return page


def scenes(d):
    times,markers = G.events(d.arrival)
    for i in times:
        yield event(d,i),FPS if i in markers else 1
    if d.example is not None:
        yield changed(d),6*FPS
    yield compare(d),8*FPS
    yield N.board(d,6000),6*FPS
    yield trajectory(d),8*FPS
    yield N.report(d),8*FPS


def render(out,relative,nearby,discs,arms=("Cede",),ticks=None):
    d = read(out,relative,nearby,discs,arms,ticks)
    pages = (compare(d),changed(d) if d.example is not None else N.board(d,6000),trajectory(d))
    save(out,pages,scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","nearby","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
