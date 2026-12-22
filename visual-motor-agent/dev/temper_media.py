"""Task 00360. Compare constant and quarter-rate starts after optimizer replacement."""
import argparse
import json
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
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import title


def slow_runs(writes,cold):
    """A first promotion changes residency but never resets the current run's rate."""
    if writes.shape!=cold.shape or writes.ndim!=1 or not len(writes) or np.any(cold&(writes==4)):
        raise ValueError("Inconsistent cold starts")
    change = np.r_[True,writes[1:]!=writes[:-1]]
    if np.any(cold&~change):
        raise ValueError("Cold activation within a continuous run")
    start = np.maximum.accumulate(np.where(change,np.arange(len(writes)),0))
    return cold[start]


def metrics(rows):
    values = [rate(r,"paddle") for r in rows]
    return min(values),float(np.mean(values)),sum(R.meets(r) for r in rows),sum(r["ball"]["hits"] for r in rows)


def read(out,repack,resident,discs,arms=("Replace",),ticks=None):
    if tuple(arms)!=("Replace",):
        raise ValueError("Expected Replace")
    folder = out/"Replace"
    if ticks is None:
        with np.load(folder/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(ticks) not in (C.SHORT,C.SAVES):
        raise ValueError("Unexpected measurement times")
    info = json.loads((folder/"info.json").read_text())
    if info["lr"]!=.0003 or info["cold_lr"]!=.000075:
        raise ValueError("Unexpected learning rates")
    with np.load(resident/"stream.npz") as f:
        labels = f["labels"]
    with np.load(repack/"Cede"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    old,prior = R.arm(resident,"Replace",C.SAVES,prefix,base,labels)
    new,routes = R.arm(out,"Replace",ticks,prefix,base,labels[:ticks[-1]])
    for k in ("keys","writes","cold","evicted","residents"):
        np.testing.assert_array_equal(getattr(old,k)[:ticks[-1]],getattr(new,k))
    for k,r in routes.items():
        np.testing.assert_array_equal(prior[k][:len(r)],r)
    slow = np.load(folder/"cold_rate.npy")
    np.testing.assert_array_equal(slow_runs(new.writes,new.cold),slow,strict=True)
    old.name,new.name = "Original","Quarter"
    frames = np.load(resident/"frames.npy",mmap_mode="r")
    d = SimpleNamespace(number=345,runs=(old,new),ticks=ticks,slow=slow,labels=labels[:len(slow)],frames=frames,
                        focus=32000 if ticks[-1]>=32000 else 6000)
    d.history,d.future = first_case()
    row = list(ticks).index(d.focus)
    d.slot = int(routes[COURT][row,0])
    for root,r in ((resident,old),(out,new)):
        r.court = {}
        for mode,stem in zip(MODES,("","slow_"),strict=True):
            with np.load(root/"Replace"/f"{stem}{d.focus}.npz") as f:
                v = base if d.slot==4 else f["values"][d.slot]
            with np.load(root/"forecasts"/f"{fingerprint(v)}.npz") as f:
                r.court[mode] = f["Breakout_sample"][0]
    return d


def visits(d):
    """Opening, first cold and warm Breakout runs, and the prior study's 32k low point."""
    r = d.runs[1]
    starts = np.r_[True,np.diff(r.writes)!=0]
    chosen = {0,(d.focus-1)//R.PERIOD}
    for cold in (False,True):
        times = np.flatnonzero(starts&(r.writes==0)&(r.cold==cold))
        if len(times):
            chosen.add(int(times[0])//R.PERIOD)
    return sorted(chosen)


def event(d,i):
    p = Page()
    text = p.text
    r = d.runs[1]
    start = i-i%R.PERIOD
    before = int(d.labels[start-1]) if start else 5
    w = R.WORLDS[d.labels[i]]
    title(p,d,"LEARNING RATE",f"Tick {i+1:,}    ·    visit {start//R.PERIOD+1}",f"{R.WORLDS[before]} → {w}    ·    which updates change?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        old = i+delta<start
        panel(p,x,96,72,d.frames[31+i+delta],NOTE if old else GOOD)
        text(x,192,R.WORLDS[before] if old else w,14,NOTE if old else GOOD,True,"mm")
    text(28,235,"6 of 24 observed frames",15,INK,True)
    text(932,235,"First and last of 8 targets",15,INK,True,"rm")
    for x,label in ((287,"Updating slot"),(555,"Saved optimizer history"),(830,"Learning rate")):
        text(x,278,label,15,NOTE,True,"mm")
    for j,run in enumerate(d.runs):
        y = 324+j*61
        text(28,y,run.name,16,INK,True)
        for x,slots in ((287,(r.writes[i],)),(555,r.residents[i])):
            for k in range(4):
                u = x+(k-1.5)*51
                p.box(u-22,y-17,u+22,y+17,HUES[k] if k in slots else NEUTRAL)
                text(u,y,("Court","D","E","F")[k],13,"white" if k in slots else NOTE,True,"mm")
        lr = "Idle" if r.writes[i]==4 else "0.000075" if j and d.slow[i] else "0.000300"
        text(830,y,lr,17,GOOD if j and d.slow[i] else INK,True,"mm")
    line = "No optimizer step this tick." if r.writes[i]==4 else "Writer resumed with saved history."
    if d.slow[i]:
        line = "This run started without saved moments. Quarter keeps its lower rate until a pause or switch."
    if r.evicted[i]<4:
        line = f"First promotion replaces the {R.SLOTS[r.evicted[i]]} optimizer history. Quarter stays at the lower rate."
    text(28,456,line,16,INK,True)
    text(28,508,"Court means Breakout. A cold start resets both moments and the step counter. Both policies retain the weights.",14,NOTE)
    text(28,560,"Selected visits    ·    opening, first cold and warm court runs if seen, and the comparison checkpoint.",14,NOTE)
    return p


def forecast(d,h=8):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT",f"Tick {d.focus:,}   ·   forecast +{h}","How do the live and confirmed forecasts compare?")
    text(28,109,"First open history, selected before scoring. The live predictor includes temporary updates.",15,NOTE)
    text(28,148,f"Same visual selection in every column    ·    {'Frozen base' if d.slot==4 else 'slot '+str(d.slot+1)}",15,INK,True)
    for x,label in zip((228,430,632,834),("Last input","Original","Quarter","Observed"),strict=True):
        text(x,193,label,15,INK,True,"mm")
    for i,mode in enumerate(MODES):
        y = 219+i*165
        text(20,y+63,"Permanent" if i else "Live",15,INK,True)
        for x,img in zip((228,430,632,834),(d.history[-1],*(r.court[mode][h-1] for r in d.runs),d.future[h-1]),strict=True):
            panel(p,x,y,128,img)
    text(28,558,"The table scores all 1,024 paddle histories and 1,005 visible balls at +8 within two pixels.",15,NOTE)
    return p


def trend(d):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT","Open histories at +8","Does a smaller cold update reduce paddle dips?")
    text(28,105,"Original always uses 0.000300. Quarter uses 0.000075 throughout a run begun without saved optimizer history.",14,NOTE)
    xs = np.linspace(183,894,8)
    for j,label in enumerate(("Live paddle %","Kept paddle %","Live ball hits","Kept ball hits")):
        text((xs[2*j]+xs[2*j+1])/2,146,label,16,INK,True,"mm")
    text(28,179,"Tick",14,NOTE,True)
    for x,r in zip(xs,d.runs*4,strict=True):
        text(x,179,r.name,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 208+i*(25 if len(d.ticks)>4 else 50)
        if i%2 or t==32000:
            p.box(20,y-12,940,y+12,"#d6eee9" if t==32000 else PALE)
        text(28,y,tick(t),14,INK,True)
        rows = [r.scores[t,m] for m in MODES for r in d.runs]
        for x,row in zip(xs[:4],rows,strict=True):
            v = rate(row,"paddle")
            text(x,y,f"{v:.2f}",15,BAD if v<70 and t>=24000 else INK,t==32000,"mm")
        for x,row in zip(xs[4:],rows,strict=True):
            text(x,y,str(row["ball"]["hits"]),15,INK,False,"mm")
    text(28,534,"Kept uses permanent weights only. Live includes updates that may still roll back. Red marks a late miss below 70%.",14,NOTE)
    text(28,574,"Paddle scores use 1,024 targets. Ball counts use 1,005 visible targets at each reading.",15,INK,True)
    return p


def outcome(d):
    p = Page()
    text = p.text
    title(p,d,"TRADEOFFS","Live and permanent weights","Does the lowest score improve at the cost of the mean?")
    late = [t for t in d.ticks if t>=24000]
    times = late or [6000]
    text(28,106,"Seven checks from 24k to 48k. A decline over two points in mean paddle accuracy counts as a tradeoff." if late else
         "Only the 6k screen is available. This check cannot establish stability later.",15,NOTE)
    xs = (355,521,659,814)
    for x,label in zip(xs,("Min paddle","Mean paddle","Floors met","Ball hits"),strict=True):
        text(x,148,label,15,NOTE,True,"mm")
    summary = {}
    for i,(r,m) in enumerate((r,m) for r in d.runs for m in MODES):
        y = 183+32*i
        if i>=2:
            p.box(20,y-15,940,y+15,PALE)
        low,avg,passed,hits = metrics([r.scores[t,m] for t in times])
        summary[r.name,m] = avg
        text(28,y,r.name+(" permanent" if m else " live"),15,INK,True)
        for x,s in zip(xs,(f"{low:.2f}%",f"{avg:.2f}%",f"{passed}/{len(times)}",f"{hits}/{1005*len(times):,}"),strict=True):
            text(x,y,s,15,INK,True,"mm")
    if late:
        a,b = [summary["Quarter",m]-summary["Original",m] for m in MODES]
        text(28,319,f"Quarter minus Original    ·    mean live paddle {a:+.2f} points     ·     mean permanent paddle {b:+.2f} points",16,INK,True)
    text(28,359,"All six floors    ·    A + D and D + F ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball totals pool repeated checks.",14,NOTE)
    text(28,403,"Matched update schedule",17,INK,True)
    r = d.runs[1]
    warm = int(((r.writes<4)&~d.slow).sum())
    text(28,443,f"{r.cold.sum():,} cold starts     ·     {d.slow.sum():,} cold-run steps     ·     {warm:,} warm-run steps     ·     {(r.evicted<4).sum():,} optimizer evictions",15,INK,True)
    kept = r.status==B.KEPT
    ok = kept&~r.mixed&~r.wrong
    line = "     ·     ".join(f"{w} {(ok&(r.writes==k)).sum():,}" for k,w in enumerate(R.SLOTS))
    text(28,488,"Correct confirmed steps    ·    "+line,15,NOTE)
    text(28,539,f"Both runs confirmed {(r.mixed&kept).sum():,} mixed updates and {(r.wrong&kept).sum():,} incorrect single-world updates.",15,INK,True)
    text(28,576,"A and Discs use the fixed base. The two policies make the same routing and optimizer replacement decisions.",14,NOTE)
    return p


def accuracy(d):
    p = Page()
    text = p.text
    end = d.ticks[-1]
    title(p,d,"FINAL READING",f"Tick {end:,}   ·   percent","How did the two learning rates compare at the end?")
    text(28,108,"Live includes provisional learning. Permanent uses confirmed weights only. Both use identical visual choices.",14,NOTE)
    for j,labels in enumerate((("A","D","E","F","A + D","D + F"),("Food","Poison","Paddle","Ball","D conflict","F conflict"))):
        xs = np.linspace(283,885,6)
        for x,s in zip(xs,labels,strict=True):
            text(x,153+206*j,s,14,NOTE,True,"mm")
        for i,(r,k) in enumerate((r,k) for r in d.runs for k in MODES):
            y = 191+34*i+206*j
            if r.name=="Quarter":
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,r.name+"  "+("permanent" if k else "live"),15,INK,True)
            row = r.scores[end,k]
            v = row["pct"]
            vals = ((v["A"],v["D"],v["E"],v["F"],v["joint"],v["DF"]) if j==0 else
                    (v["Discs"],v["poison"],rate(row,"paddle"),rate(row),v["D_conflict"],v["F_conflict"]))
            for x,n in zip(xs,vals,strict=True):
                text(x,y,f"{n:.2f}",15,INK,True,"mm")
    text(28,537,"D and F conflict scores cover 2,688 changed cells. D and F overall include the 11,648 unchanged cells.",14,NOTE)
    text(28,574,"Both policies make the same number of updates. Only the rate during a cold run differs.",15,NOTE)
    return p


def scenes(d):
    r = d.runs[1]
    for v in visits(d):
        start = v*R.PERIOD
        stop = min(start+R.PERIOD,len(d.slow))
        times = set(range(start,min(start+168,stop),7))
        for mask in (r.cold,r.evicted<4):
            times.update(start+int(i) for i in np.flatnonzero(mask[start:stop])[:1])
        times.add(stop-1)
        for i in sorted(times):
            yield event(d,i),8 if r.cold[i] or r.evicted[i]<4 or i==stop-1 else 1
    for h in range(1,9):
        yield forecast(d,h),3*FPS if h==8 else FPS//2
    yield trend(d),9*FPS
    yield outcome(d),10*FPS
    yield accuracy(d),9*FPS


def render(out,repack,resident,discs,arms=("Replace",),ticks=None):
    d = read(out,repack,resident,discs,arms,ticks)
    save(out,(trend(d),outcome(d),accuracy(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","repack","resident","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Replace"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
