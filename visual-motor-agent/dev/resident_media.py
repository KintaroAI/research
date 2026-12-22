"""Task 00356. Compare fixed optimizer ownership to replacement on confirmation."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
import nearby_inputs
import nearby_media as N
from ongoing_media import tick
from repack_media import DEST, HUES
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import passes, save
from trace_train import original
from veto_media import REFUSED, title


ARMS = ("Parked","Replace")
WORLDS = (*R.WORLDS,COURT,"F")
SLOTS = ("Breakout","D","E","F")
TARGET = np.array([4,4,1,2,0,3])
PERIOD = 800


def record(writes,prefix,cold,evicted,residents,labels):
    """Check the first promotion against the actual ordering of retained histories."""
    n = len(labels)
    if (not labels.shape==writes.shape==cold.shape==evicted.shape or residents.shape!=(n,2)
            or (residents>=4).any() or (residents[:,0]==residents[:,1]).any() or (evicted>4).any()):
        raise ValueError("Bad resident log")
    before = np.vstack(([1,3],residents[:-1]))
    outside = (writes<4)&(writes[:,None]!=before).all(1)
    starts = writes!=np.r_[prefix[-1],writes[:-1]]
    np.testing.assert_array_equal(cold,outside&starts)
    book = B.ledger(np.r_[prefix,writes],4)
    status = B.state(book,len(book.writes),len(prefix))
    promote = (book.run[len(prefix):]==64)&outside
    np.testing.assert_array_equal(evicted,np.where(promote,before[:,0],4))
    np.testing.assert_array_equal(residents[promote],np.c_[before[promote,1],writes[promote]])
    np.testing.assert_array_equal(residents[outside&~promote],before[outside&~promote])
    mixed = np.arange(n)%PERIOD<31
    wrong = ~mixed&(writes<4)&(writes!=TARGET[labels])
    return SimpleNamespace(writes=writes,cold=cold,evicted=evicted,residents=residents,
                           status=status,wrong=wrong,mixed=mixed)


def arm(out,arm,ticks,prefix,base,labels):
    folder = out/arm
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        keys,writes = f["chosen"],f["writes"]
        routes = {w:f[w+"_route"] for w in WORLDS}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"],writes)
    with np.load(folder/"events.npz") as f:
        run = record(writes,prefix,f["cold"],f["evicted"],f["residents"],labels)
    run.keys,run.name,run.samples,run.scores = keys,arm,{},{}
    for j,t in enumerate(ticks):
        with np.load(folder/f"slow_{t}.npz") as f:
            np.testing.assert_array_equal(f["resident"],[1,3] if t==0 else run.residents[t-1])
        for mode,stem in zip(N.MODES,("","slow_"),strict=True):
            row = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            run.scores[t,mode] = row
            for w,q in routes.items():
                np.testing.assert_array_equal(np.bincount(q[j],minlength=5),row["choice"][w])
            if t not in (0,6000,ticks[-1]):
                continue
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = [*f["values"],base]
            for w in (*N.RULES,COURT):
                index,sample,h = (0,0,7) if w==COURT else (384,1,6)
                slot = int(routes[w][j,index])
                with np.load(out/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                    run.samples[t,mode,w] = slot,f[w+"_sample"][sample,h]
    return run,routes


def read(out,repack,discs,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Parked and Replace")
    with np.load(out/arms[0]/"selection.npz") as f:
        if ticks is None:
            ticks = f["ticks"].tolist()
        if tuple(ticks) not in (C.SAVES,C.SHORT):
            raise ValueError("Missing readings")
    with np.load(out/"stream.npz") as f:
        labels = f["labels"][:ticks[-1]]
        np.testing.assert_array_equal(labels,np.repeat(f["order"],PERIOD)[:len(labels)])
    frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[:31],np.load(repack/"frames.npy",mmap_mode="r")[-31:])
    with np.load(repack/"Cede"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(out/"Replace"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    runs,routes = zip(*(arm(out,name,ticks,prefix,base,labels) for name in arms),strict=True)
    np.testing.assert_array_equal(runs[0].keys,runs[1].keys)
    for w in WORLDS:
        np.testing.assert_array_equal(routes[0][w],routes[1][w])
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.runs,d.frames,d.labels,d.ticks = 341,runs,frames,labels,ticks
    history,future = first_case()
    d.pages[COURT,3] = history[-8],history[-1],future[-1]
    return d


def picks(d):
    """First eviction into each specialist, plus the opening and the first unconfirmed cold start."""
    r = d.runs[1]
    visits = {0}
    for slot in range(4):
        times = np.flatnonzero((r.evicted<4)&(r.writes==slot))
        if len(times):
            visits.add(int(times[0])//PERIOD)
    failed = np.flatnonzero(r.cold&(r.status==B.LOST))
    if len(failed):
        visits.add(int(failed[0])//PERIOD)
    return sorted(visits)


def event(d,i):
    p = Page()
    text = p.text
    b = int(d.labels[i])
    start = i-i%PERIOD
    a = int(d.labels[start-1]) if start else 5
    title(p,d,"WHO CAN LEARN?",f"Tick {i+1:,}   ·   visit {start//PERIOD+1}",f"{WORLDS[a]} → {WORLDS[b]}     ·     {i-start+1} ticks since the switch")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        old = i+delta<start
        panel(p,x,96,70,d.frames[31+i+delta],NOTE if old else GOOD)
        text(x,188,WORLDS[a if old else b],14,NOTE if old else GOOD,True,"mm")
    key = int(d.runs[0].keys[i])
    choice = "Refused" if key==REFUSED else "Fixed base" if not key else SLOTS[DEST[key]]
    text(28,227,"6 of 24 observed frames    ·    first and last target at right",14,NOTE)
    text(932,227,"Proposed destination    "+choice,15,INK,True,"rm")
    for x,label in ((263,"Updating slot"),(552,"Stored moments"),(818,"This tick")):
        text(x,271,label,15,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 319+j*66
        text(28,y,r.name,16,INK,True)
        for x,slots in ((263,(r.writes[i],)),(552,r.residents[i])):
            for k in range(4):
                u = x+(k-1.5)*52
                p.box(u-21,y-17,u+21,y+17,HUES[k] if k in slots else R.NEUTRAL)
                text(u,y,("Court","D","E","F")[k],13,"white" if k in slots else NOTE,True,"mm")
        msg = "Zero moments" if r.cold[i] else "—"
        if r.evicted[i]<4:
            msg = "Evict "+SLOTS[r.evicted[i]]
        text(818,y,msg,16,GOOD if msg!="—" else NOTE,True,"mm")
    text(28,451,"Court denotes Breakout. A cold start zeroes the working optimizer. Both saved histories stay in place.",15,INK,True)
    text(28,498,"At update 64 the first 32 become permanent. A new writer then replaces the least recently committed history.",14,NOTE)
    text(28,551,"Examples    ·    opening and first eviction into each slot, plus the first interrupted cold start if one occurs.",14,NOTE)
    return p


def access(d):
    p = Page()
    text = p.text
    title(p,d,"LEARNING ACCESS",f"Through tick {d.ticks[-1]:,}","Who can still make permanent changes?")
    xs = np.linspace(263,867,6)
    for x,label in ((xs[0]+60,"Parked"),(xs[2]+60,"Replace"),(xs[4]+60,"Replace starts")):
        text(x,112,label,16,INK,True,"mm")
    for x,label in zip(xs,("Writes","Kept","Writes","Kept","Zero moments","Evictions"),strict=True):
        text(x,146,label,14,NOTE,True,"mm")
    r = d.runs[1]
    for k,w in enumerate(SLOTS):
        y = 179+29*k
        if k%2:
            p.box(20,y-13,940,y+13,PALE)
        text(28,y,w,15,INK,True)
        vals = []
        for run in d.runs:
            correct = (run.writes==k)&~run.mixed&~run.wrong
            vals.extend((int(correct.sum()),int((correct&(run.status==B.KEPT)).sum())))
        vals.extend([((r.writes==k)&r.cold).sum(),((r.writes==k)&(r.evicted<4)).sum()])
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,303,"Writes and kept count correct single-world updates. Evictions count histories replaced to admit each new writer.",14,NOTE)
    text(28,343,"Replace    ·    optimizer histories at each visit end or cutoff",16,INK,True)
    ends = np.minimum(np.arange(1,(len(r.writes)+PERIOD-1)//PERIOD+1)*PERIOD,len(r.writes))-1
    width = 762/len(ends)
    for k,w in enumerate(SLOTS):
        y = 379+k*25
        text(28,y,w,14,INK,True)
        for j,i in enumerate(ends):
            x = 166+j*width
            p.box(x,y-9,x+width-1.5,y+9,HUES[k] if k in r.residents[i] else R.NEUTRAL)
    text(166,479,"1",13,NOTE,True)
    text(928,479,f"Visit {len(ends)}",13,NOTE,True,"rm")
    text(28,515,"Parked keeps D and F throughout. A and Discs use the frozen base. The number of saved histories stays at two.",14,NOTE)
    line = []
    for run in d.runs:
        kept = run.status==B.KEPT
        line.append(f"{run.name}    {(run.mixed&kept).sum()} mixed    /    {(run.wrong&kept).sum()} wrong")
    text(28,562,"Confirmed updates     ·     "+"       ·       ".join(line),15,INK,True)
    return p


def meets(row):
    return passes(row["pct"]) and row["pct"]["DF"]>=60 and rate(row,"paddle")>=70


def trend(d):
    p = Page()
    text = p.text
    title(p,d,"VISUAL READER","Open histories    ·    percent","How do the conflicting letters and paddle hold up?")
    text(28,106,"Paired D + F requires two correct answers on a conflicting cell. Paddle hits must be within two pixels at +8.",14,NOTE)
    xs = np.linspace(173,897,8)
    for x,label in ((xs[0]+52,"D + F live"),(xs[2]+52,"D + F permanent"),
                    (xs[4]+52,"Paddle live"),(xs[6]+52,"Paddle permanent")):
        text(x,146,label,16,INK,True,"mm")
    text(28,177,"Tick",14,NOTE,True)
    for x,name in zip(xs,ARMS*4,strict=True):
        text(x,177,name,14,NOTE,True,"mm")
    late = [t for t in d.ticks if t>=24000]
    for j,t in enumerate(d.ticks):
        y = 205+j*(25 if late else 51)
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        rows = [r.scores[t,m] for m in N.MODES for r in d.runs]
        vals = [a["pct"]["DF"] for a in rows]+[rate(a,"paddle") for a in rows]
        for i,(x,v) in enumerate(zip(xs,vals,strict=True)):
            low = t in late and v<(60 if i<4 else 70)
            text(x,y,f"{v:.2f}",15,BAD if low else INK,low,"mm")
    if late:
        for j,r in enumerate(d.runs):
            live,permanent = (sum(meets(r.scores[t,m]) for t in late) for m in N.MODES)
            text(28,514+j*28,f"{r.name}    ·    all six late floors     {live}/7 live     ·     {permanent}/7 permanent",15,INK,True)
    else:
        text(28,498,"These are the opening checks through 6k. The late test begins at 24k.",15,INK,True)
    text(28,577,"Late floors    ·    D + F and A + D ≥60%, D and E ≥80%, food ≥45% and paddle ≥70%. Red marks misses above.",14,NOTE)
    return p


def accuracy(d):
    p = Page()
    text = p.text
    end = d.ticks[-1]
    title(p,d,"FINAL READING",f"Tick {end:,}   ·   percent","Does the extra access improve the forecasts?")
    text(28,108,"Live includes provisional learning. Permanent uses confirmed weights only. Both use identical visual choices.",14,NOTE)
    for j,labels in enumerate((("A","D","E","F","A + D","D + F"),("Food","Poison","Paddle","Ball","D conflict","F conflict"))):
        xs = np.linspace(283,885,6)
        for x,s in zip(xs,labels,strict=True):
            text(x,153+206*j,s,14,NOTE,True,"mm")
        for i,(r,k) in enumerate((r,k) for r in d.runs for k in N.MODES):
            y = 191+34*i+206*j
            if r.name=="Replace":
                p.box(20,y-16,940,y+16,PALE)
            text(28,y,r.name+"  "+("permanent" if k else "live"),15,INK,True)
            row = r.scores[end,k]
            v = row["pct"]
            vals = ((v["A"],v["D"],v["E"],v["F"],v["joint"],v["DF"]) if j==0 else
                    (v["Discs"],v["poison"],rate(row,"paddle"),rate(row),v["D_conflict"],v["F_conflict"]))
            for x,n in zip(xs,vals,strict=True):
                text(x,y,f"{n:.2f}",15,INK,True,"mm")
    text(28,537,"D and F conflict scores cover 2,688 changed cells. D and F overall include the 11,648 unchanged cells.",14,NOTE)
    text(28,574,"Both policies have four private predictors. More confirmed updates alone do not demonstrate a gain.",15,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"FORECASTS",f"Tick {t:,}","Do the same examples yield different predictions?")
    text(28,105,"First paired board at age 3 and first open court history. Gold marks conflicting cells. The last column is observed.",14,NOTE)
    xs = np.linspace(172,885,6)
    for x,label in zip(xs,("Input","Parked","Replace","Parked","Replace","Target"),strict=True):
        text(x,166,label,14,INK,True,"mm")
    text((xs[1]+xs[2])/2,134,"Live",15,NOTE,True,"mm")
    text((xs[3]+xs[4])/2,134,"Permanent",15,NOTE,True,"mm")
    for i,w in enumerate((*N.RULES,COURT)):
        y = 191+i*133
        text(28,y+35,w,16,INK,True)
        text(28,y+58,"+8" if w==COURT else "+7",14,NOTE)
        _,last,target = d.pages[w,3]
        middle = [r.samples[t,k,w] for k in N.MODES for r in d.runs]
        for x,(slot,img) in zip(xs,[(None,last),*middle,(None,target)],strict=True):
            panel(p,x,y,96,img)
            if w!=COURT:
                for n in d.cells:
                    u,v = round(2*x)-96+48*int(n%4),2*y+48*int(n//4)
                    p.draw.rectangle((u,v,u+47,v+47),outline=N.AMBER,width=3)
            if slot is not None:
                text(x,y+111,"Base" if slot==4 else f"Slot {slot+1}",14,HUES[slot],True,"mm")
    return p


def scenes(d):
    yield forecast(d,0),3*FPS
    r = d.runs[1]
    for v in picks(d):
        start = v*PERIOD
        stop = min(start+PERIOD,len(d.labels))
        show = set(range(start,min(stop,start+136),6))
        for mask in (r.cold,r.evicted<4,r.cold&(r.status==B.LOST)):
            show.update(start+int(i) for i in np.flatnonzero(mask[start:stop])[:1])
        for i in sorted(show):
            yield event(d,i),8 if r.evicted[i]<4 or r.cold[i] else 1
    yield access(d),8*FPS
    yield forecast(d,d.ticks[-1]),5*FPS
    yield trend(d),9*FPS
    yield accuracy(d),8*FPS


def render(out,repack,discs,arms=ARMS,ticks=None):
    d = read(out,repack,discs,arms,ticks)
    save(out,(trend(d),access(d),accuracy(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","repack","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
