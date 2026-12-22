"""Task 00364. Compare optimizer restarts during unequal six-world visits."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from nearby_media import MODES
from ongoing_media import tick
from repack_media import HUES
import resident_media as R
from return_media import NEUTRAL
from suffix_media import panel
from synapse_media import save
import temper_media as T
from trace_train import original
from uneven_route import ARMS
from veto_media import title


def boundaries(order,lengths,labels):
    """Return true visit boundaries and mixed histories, including a partial last visit."""
    edges = np.r_[0,np.cumsum(lengths)]
    if len(order)!=len(lengths) or (lengths<=31).any() or (np.diff(order)==0).any() or order[0]==5:
        raise ValueError("Unexpected world sequence")
    np.testing.assert_array_equal(labels,np.repeat(order,lengths)[:len(labels)])
    ids = np.searchsorted(edges[1:],np.arange(len(labels)),side="right")
    return edges,ids,np.arange(len(labels))-edges[ids]<31


def interruptions(writes,cold):
    """Distinguish a broken cold run from one still waiting for confirmation."""
    changes = np.r_[0,1+np.flatnonzero(np.diff(writes)),len(writes)]
    active = cold[changes[:-1]]&(np.diff(changes)<64)
    return changes[:-1][active&(changes[1:]<len(writes))],bool(active[-1])


def grouped(d):
    """Count confirmed updates by completed visit duration, excluding the fixed base."""
    r = d.runs[1]
    rows = {}
    for j,(a,b) in enumerate(zip(d.edges[:-1],d.edges[1:],strict=True)):
        slot = int(R.TARGET[d.order[j]])
        if b>len(d.labels) or slot==4:
            continue
        correct = (~r.mixed[a:b])&(r.writes[a:b]==slot)
        retained = correct&(r.status[a:b]==B.KEPT)
        rows.setdefault(int(b-a),[]).append((correct.sum(),retained.sum()))
    for length,counts in sorted(rows.items()):
        writes,kept = np.asarray(counts).T
        yield length,len(counts),int(writes.sum()),int(kept.sum()),int((kept==0).sum())


def read(out,repack,discs,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Standard and Quarter")
    if ticks is None:
        with np.load(out/"Quarter"/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(ticks) not in (C.SHORT,C.SAVES):
        raise ValueError("Missing measurements")
    with np.load(out/"stream.npz") as f:
        labels,order = f["labels"][:ticks[-1]],f["order"]
        edges,ids,mixed = boundaries(order,f["lengths"],labels)
    frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[:31],np.load(repack/"frames.npy",mmap_mode="r")[-31:])
    with np.load(repack/"Cede"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(out/"Quarter"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    runs,routes = zip(*(R.arm(out,name,ticks,prefix,base,labels) for name in arms),strict=True)
    for w in R.WORLDS:
        np.testing.assert_array_equal(routes[0][w],routes[1][w])
    for key in ("keys","writes","cold","evicted","residents","status"):
        np.testing.assert_array_equal(getattr(runs[0],key),getattr(runs[1],key))
    # Replace the fixed-period reporting masks from the equal-visit reader.
    for r in runs:
        r.mixed = mixed
        r.wrong = ~mixed&(r.writes<4)&(r.writes!=R.TARGET[labels])
    r = runs[1]
    slow = T.slow_runs(r.writes,r.cold)
    for name,want in zip(arms,(np.zeros_like(slow),slow),strict=True):
        np.testing.assert_array_equal(np.load(out/name/"cold_rate.npy"),want,strict=True)
    failed,pending = interruptions(r.writes,r.cold)
    if r.cold.sum()!=len(failed)+pending+(r.evicted<4).sum():
        raise ValueError("Unaccounted optimizer activation")
    d = SimpleNamespace(number=349,ticks=ticks,frames=frames,labels=labels,order=order,edges=edges,ids=ids,
                        runs=runs,slow=slow,failed=failed,pending=pending)
    d.history,d.future = first_case()
    return d


def access(d):
    p = Page()
    text = p.text
    r = d.runs[1]
    title(p,d,"UPDATE ACCESS",f"Through tick {d.ticks[-1]:,}","Which visits leave permanent updates?")
    text(28,106,"Each row pools completed visits to Breakout, D, E and F. Steps must use only the current world and its correct writer.",14,NOTE)
    xs = (93,252,422,603,819)
    for x,s in zip(xs,("Duration","Visits","Updates","Permanent","Visits with none kept"),strict=True):
        text(x,148,s,14,NOTE,True,"mm")
    for j,vals in enumerate(grouped(d)):
        y = 179+j*26
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        for k,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:,}",15,BAD if k==4 and v else INK,k in (0,3),"mm")
    text(28,451,"Updates enter permanent storage in blocks of 32 after another 32 uninterrupted steps. Both runs share the schedule.",14,NOTE)
    text(28,492,f"Cold starts {r.cold.sum()}    ·    interrupted {len(d.failed)}    ·    pending {int(d.pending)}    ·    optimizer evictions {(r.evicted<4).sum()}",16,INK,True)
    text(28,535,f"Quarter    ·    {d.slow.sum():,} updates at 0.000075, {((r.writes<4)&~d.slow).sum():,} at 0.000300. Standard uses 0.000300 throughout.",15,NOTE)
    text(28,571,"The first 31 windows after each switch mix two worlds. A and Discs use the fixed base.",14,NOTE)
    return p


def trend(d):
    p = Page()
    text = p.text
    title(p,d,"VISUAL SELECTION","Open predictions    ·    percent","Do smaller updates help during uneven visits?")
    text(28,105,"Quarter reduces the rate for runs begun without saved optimizer history, even after the first confirmation.",15,NOTE)
    xs = np.linspace(163,899,8)
    for j,s in enumerate(("D + F live","D + F kept","Paddle live","Paddle kept")):
        text((xs[2*j]+xs[2*j+1])/2,146,s,16,INK,True,"mm")
    text(28,179,"Tick",14,NOTE,True)
    for x,name in zip(xs,ARMS*4,strict=True):
        text(x,179,name,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 208+i*(25 if len(d.ticks)>4 else 50)
        if i%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        rows = [r.scores[t,m] for m in MODES for r in d.runs]
        values = [row["pct"]["DF"] for row in rows]+[rate(row,"paddle") for row in rows]
        for k,(x,v) in enumerate(zip(xs,values,strict=True)):
            fail = t>=24000 and v<(60 if k<4 else 70)
            text(x,y,f"{v:.2f}",15,BAD if fail else INK,fail,"mm")
    text(28,533,"D + F needs both answers right on a changed cell at +7. Paddle uses a two-pixel tolerance at +8.",15,INK,True)
    text(28,574,"Kept uses permanent weights only. Live includes steps that can roll back. Late floors are 60% and 70%.",14,NOTE)
    return p


def trade(d):
    p = Page()
    text = p.text
    r = d.runs[1]
    late = [t for t in d.ticks if t>=24000]
    times = late or [6000]
    title(p,d,"RETENTION","24k through 48k" if late else "6k only","What happens to the worst and average paddle scores?")
    text(28,109,"A decline beyond two points in the mean counts as a tradeoff. Ball hits pool the repeated readings." if late else
         "This early screen cannot establish stability later. The table applies the stricter late floors to one reading.",15,NOTE)
    xs = (309,431,566,707,857)
    for x,s in zip(xs,("Minimum","At tick","Mean","All floors","Ball hits"),strict=True):
        text(x,157,s,15,NOTE,True,"mm")
    means = {}
    for i,(run,m) in enumerate((run,m) for run in d.runs for m in MODES):
        y = 197+i*37
        if i>=2:
            p.box(20,y-17,940,y+17,PALE)
        rows = [run.scores[t,m] for t in times]
        low,avg,passed,hits = T.metrics(rows)
        means[run.name,m] = avg
        worst = min(times,key=lambda t:rate(run.scores[t,m],"paddle"))
        vals = (f"{low:.2f}%",tick(worst),f"{avg:.2f}%",f"{passed}/{len(times)}",f"{hits}/{sum(row['ball']['n'] for row in rows):,}")
        text(28,y,run.name+(" permanent" if m else " live"),15,INK,True)
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,True,"mm")
    if late:
        a,b = (means["Quarter",m]-means["Standard",m] for m in MODES)
        text(28,364,f"Mean change    ·    Quarter minus Standard     ·     live {a:+.2f} points     ·     permanent {b:+.2f} points",16,INK,True)
    text(28,407,"Floors    ·    D + F and A + D ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball has no floor.",15,NOTE)
    kept = r.status==B.KEPT
    ok = kept&~r.mixed&~r.wrong
    line = "    ·    ".join(f"{s} {(ok&(r.writes==k)).sum():,}" for k,s in enumerate(R.SLOTS))
    text(28,460,"Correct permanent steps    ·    "+line,15,INK,True)
    text(28,511,f"Mixed windows    ·    {(r.mixed&(r.writes<4)).sum():,} updates, {(r.mixed&kept).sum():,} kept. Wrong single-world updates kept    ·    {(r.wrong&kept).sum():,}.",15,INK,True)
    text(28,562,"The two policies use identical visual choices and optimizer replacements. Scores cover one new visit order.",14,NOTE)
    return p


def visits(d):
    r = d.runs[1]
    selected = {0}
    starts = np.r_[True,r.writes[1:]!=r.writes[:-1]]
    for first in (np.flatnonzero(starts&(r.writes==0)&~r.cold),d.failed):
        if len(first):
            selected.add(int(d.ids[first[0]]))
    return sorted(selected)


def event(d,i):
    p = Page()
    text = p.text
    r = d.runs[1]
    j = d.ids[i]
    a,b = d.edges[j:j+2]
    prev = R.WORLDS[d.order[j-1]] if j else "F"
    w = R.WORLDS[d.labels[i]]
    title(p,d,"WRITER ACCESS",f"Tick {i+1:,}   ·   visit {j+1}",f"{prev} → {w}    ·    frame {i+1-a:,} of {b-a:,}")
    for k,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+k*111+(20 if k>=6 else 0)
        old = i+delta<a
        panel(p,x,96,72,d.frames[31+i+delta],NOTE if old else GOOD)
        text(x,192,prev if old else w,14,NOTE if old else GOOD,True,"mm")
    text(28,235,"6 of 24 observed frames",15,INK,True)
    text(932,235,"First and last of 8 targets",15,INK,True,"rm")
    for x,label in ((287,"Updating slot"),(555,"Saved optimizer history"),(830,"Learning rate")):
        text(x,277,label,15,NOTE,True,"mm")
    for k,run in enumerate(d.runs):
        y = 322+58*k
        text(28,y,run.name,16,INK,True)
        for x,slots in ((287,(r.writes[i],)),(555,r.residents[i])):
            for index,label in enumerate(("Court","D","E","F")):
                u = x+(index-1.5)*51
                p.box(u-22,y-17,u+22,y+17,HUES[index] if index in slots else NEUTRAL)
                text(u,y,label,13,"white" if index in slots else NOTE,True,"mm")
        lr = "Idle" if r.writes[i]==4 else "0.000075" if k and d.slow[i] else "0.000300"
        text(830,y,lr,17,GOOD if k and d.slow[i] else INK,True,"mm")
    line = "No optimizer step." if r.writes[i]==4 else "A saved optimizer is available. Both use the standard rate."
    if d.slow[i]:
        line = "This run began without a saved optimizer. Quarter holds its lower rate until a pause or switch."
    if r.evicted[i]<4:
        line = f"First promotion evicts the {R.SLOTS[r.evicted[i]]} optimizer. The specialist keeps its weights."
    text(28,444,line,16,INK,True)
    text(28,499,"Court means Breakout. Gray squares indicate an idle writer or an optimizer outside the two saved slots.",14,NOTE)
    text(28,558,"Selected visits    ·    opening, first warm Breakout run and first interrupted cold start if seen.",14,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT",f"Tick {t:,}   ·   forecast +8","Where do the two predictors put the paddle?")
    text(28,109,"First open history. Live and permanent predictions use the same visual selection.",15,NOTE)
    xs = (226,428,630,832)
    for x,label in zip(xs,("Last input",*ARMS,"Answer +8"),strict=True):
        text(x,166,label,16,INK,True,"mm")
    for i,m in enumerate(MODES):
        y = 200+169*i
        text(28,y+61,"Kept" if i else "Live",15,INK,True)
        for x,img in zip(xs,(d.history[-1],*(r.samples[t,m,COURT][1] for r in d.runs),d.future[-1]),strict=True):
            panel(p,x,y,128,img)
    text(28,558,"Scores use 1,024 paddle targets and 1,005 visible ball targets. Both require a location within two pixels.",14,NOTE)
    return p


def scenes(d):
    r = d.runs[1]
    for j in visits(d):
        a,b = d.edges[j],min(d.edges[j+1],len(d.labels))
        times = set(range(a,min(a+165,b),6))
        times.add(b-1)
        for mask in (r.cold,r.evicted<4):
            times.update(a+int(i) for i in np.flatnonzero(mask[a:b])[:1])
        for i in sorted(times):
            yield event(d,i),FPS if i==b-1 or r.evicted[i]<4 or r.cold[i] else 1
    for t in sorted({0,6000,d.ticks[-1]}):
        yield forecast(d,t),2*FPS
    for page in (access,trend,trade,T.accuracy):
        yield page(d),8*FPS


def render(out,repack,discs,arms=ARMS,ticks=None):
    d = read(out,repack,discs,arms,ticks)
    save(out,(access(d),trend(d),trade(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","repack","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
