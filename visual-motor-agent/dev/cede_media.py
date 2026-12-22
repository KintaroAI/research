"""Task 00351. Follow a three-slot bank as a private familiar slot returns to the base."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_inputs import SAVES
from fourth_media import COURT, first_case, rate
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import passes, save
from trace_train import original
from veto_media import COLORS, title


ARMS = ("Full","Cede")
HUES = (NOTE,"#6744a0")
WORLDS = (*R.WORLDS,COURT)
SHORT = tuple(t for t in SAVES if t<=6000)


def transfer(cede,requests,held,keys,writes):
    """The training sentinel 3 is never a base-model update."""
    if (np.any(held&~requests) or np.any(held&(writes!=3)) or cede.sum()>1
            or not np.isin(writes,(0,1,2,3)).all()):
        raise ValueError("Inconsistent admission history")
    if not cede.any():
        return None
    i = int(np.flatnonzero(cede)[0])
    if (i<31 or not requests[i-31:i+1].all() or not held[i-31:i].all() or held[i]
            or keys[i]!=1 or writes[i]!=0):
        raise ValueError("Slot 1 was not released on request 32")
    return i+1


def counts(prefix,writes):
    """Attribute confirmations only to new writes while preserving the inherited streak."""
    book = B.ledger(np.r_[prefix,writes],3)
    status = B.state(book,len(book.writes),len(prefix))
    kept = status==B.KEPT
    return SimpleNamespace(applied=int((writes<3).sum()),kept=int(kept.sum()),
                           mixed=int(kept[:31].sum()),lost=int((status==B.LOST).sum()))


def arm(out,name,ticks,base,prefix):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        keys,requests,held,cede,writes = (f[k] for k in ("chosen","requests","held","cede","writes"))
        routes = {w:f[w+"_route"] for w in WORLDS}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"],writes)
    when = transfer(cede,requests,held,keys,writes)
    n = np.arange(1,len(requests)+1)
    streak = n-np.maximum.accumulate(np.where(requests,0,n))
    scores,clips,forced = {},{},{}
    for j,t in enumerate(ticks):
        row = scores[t] = json.loads((folder/f"score_{t}.json").read_text())
        changed = when is not None and t>=when
        if ("Fourth" in row)!=changed:
            raise ValueError("Frozen option available at incorrect time")
        with np.load(folder/f"{t}.npz") as f:
            values = [*f["values"]]
        if changed:
            values.append(base)
        with np.load(out/"forecasts"/f"{fingerprint(values[0])}.npz") as f:
            for w,h in ((COURT,0),("Discs",0),("A",1)):
                forced[t,w] = f[w+"_sample"][h]
        for w,series in routes.items():
            selected = series[j]
            np.testing.assert_array_equal(np.bincount(selected,minlength=len(values)),row["Key"]["choice"][w])
            index,h = (0,0) if w in (COURT,"Discs") else (384,1)
            k = int(selected[index])
            with np.load(out/"forecasts"/f"{fingerprint(values[k])}.npz") as f:
                clips[t,w] = k,f[w+"_sample"][h]
    return SimpleNamespace(name=name,keys=keys,writes=writes,when=when,streak=streak,held=held,
                           scores=scores,clips=clips,forced=forced,stats=counts(prefix,writes))


def read(out,fresh,discs,previous,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Full and Cede")
    if ticks is None:
        with np.load(out/"Cede"/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(ticks) not in (SAVES,SHORT):
        raise ValueError("Missing checkpoint")
    frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(frames[:31],np.load(previous/"frames.npy",mmap_mode="r")[-31:])
    with np.load(fresh/"Empty"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(fresh/"Empty"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
        np.testing.assert_array_equal(base,f["values"][0])
    runs = [arm(out,k,ticks,base,prefix) for k in arms]
    history,future = first_case()
    return SimpleNamespace(number=336,runs=runs,ticks=ticks,frames=frames,history=history,
                           future=future,cases=R.examples())


def location(k):
    return "Base" if k==3 else f"Slot {k+1}"


def event(data,t):
    p = Page()
    text = p.text
    title(p,data,"WRITER ASSIGNMENT",f"Breakout tick {t:,}","Can the bank make room while it is full?")
    i = t-1
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        pos = i+offset
        panel(p,x,98,76,data.frames[pos+31],COLORS[2] if pos<0 else GOOD)
        text(x,197,"E" if pos<0 else "Court",14,NOTE,True,"mm")
    text(28,230,"24 observed frames   ·   every fourth frame shown",15,INK,True)
    text(932,230,"8 training targets",15,INK,True,"rm")
    for x,label in ((210,"Chosen key"),(441,"Writing slot"),(661,"Familiar"),(846,"Requests")):
        text(x,272,label,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 320+65*j
        text(28,y,run.name,17,HUES[j],True)
        for x,n,chosen in ((210,4,run.keys[i]),(441,3,run.writes[i])):
            for k in range(n):
                u = x+(k-(n-1)/2)*42
                p.box(u-16,y-16,u+16,y+16,COLORS[k] if chosen==k else R.NEUTRAL)
                text(u,y,str(k+1),15,"white" if chosen==k else NOTE,True,"mm")
        slot = 3 if run.when is not None and run.when<=t else 0
        text(661,y,location(slot),16,COLORS[slot],True,"mm")
        state = "Released" if run.when==t else f"{run.streak[i]} / 32" if run.held[i] else "—"
        text(846,y,state,16,INK,True,"mm")
    when = data.runs[1].when
    if when is not None and t>=when:
        line = f"At tick {when:,}, Cede merged the two familiar keys. Key 2 now trains a reset copy in slot 1."
    else:
        line = "Keys 1 and 2 share slot 1. Cede needs 32 consecutive high-error requests to release it."
    text(28,455,line,16,INK,True)
    text(28,509,"Both banks have three trainable private slots. The base is a fixed reference and never receives an update.",15,NOTE)
    text(28,557,"Gray means inactive. The familiar destination describes the key mapping. Individual reads can still differ.",15,NOTE)
    return p


def forecast(data,t,h=8):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"Tick {t:,}","How does the handoff affect the court and old skills?")
    text(28,105,"First open Breakout and Discs histories and the first A board at age 3. Colored borders mark the selected reader.",14,NOTE)
    xs = (174,345,517,688,859)
    for x,s in zip(xs,("Last input","Full","Cede","Force Cede 1","Observed"),strict=True):
        text(x,140,s,15,INK,True,"mm")
    for i,w in enumerate((COURT,"A","Discs")):
        y = (161,321,459)[i]
        size = 109 if i==0 else 86
        horizon = h if i==0 else 7 if i==1 else 8
        text(28,y+33,w,16,INK,True)
        text(28,y+60,f"+{horizon}",15,NOTE,True)
        last,right = (data.history[-1],data.future[h-1]) if i==0 else data.cases[w][1:]
        panel(p,xs[0],y,size,last)
        panel(p,xs[-1],y,size,right)
        panel(p,xs[3],y,size,data.runs[1].forced[t,w][horizon-1],COLORS[0])
        text(xs[3],y+size+24,"Slot 1",15,COLORS[0],True,"mm")
        for x,run in zip(xs[1:3],data.runs,strict=True):
            slot,future = run.clips[t,w]
            panel(p,x,y,size,future[horizon-1],COLORS[slot])
            text(x,y+size+24,location(slot),15,COLORS[slot],True,"mm")
    return p


def ball_gain(key,start,copy):
    return rate(key)>=max(rate(start),rate(copy))+2


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"VISUAL READOUT","Open accuracy (%)","Does the new slot learn both paddle and ball?")
    text(28,105,"Court hits require localization within two pixels at +8. Letter rules use +7. Scores come from all open histories.",15,NOTE)
    xs = np.linspace(136,899,10)
    for x,s in ((xs[0]+42,"Full"),(xs[5]+42,"Cede")):
        text(x,139,s,16,INK,True,"mm")
    text(28,173,"Tick",14,NOTE,True)
    for x,k in zip(xs,("Ball","Paddle","Ball","Paddle","A","D","E","A + D","Food","Poison"),strict=True):
        text(x,173,k,14,NOTE,True,"mm")
    full,cede = data.runs
    late = [t for t in data.ticks if t>=24000]
    for i,t in enumerate(data.ticks):
        y = 204+i*(25 if late else 54)
        if i%2:
            p.box(20,y-11,940,y+11,PALE)
        text(28,y,tick(t),14,INK,True)
        vals = [rate(r.scores[t]["Key"],k) for r in data.runs for k in ("ball","paddle")]
        vals.extend(cede.scores[t]["Key"]["pct"][k] for k in ("A","D","E","joint","Discs","poison"))
        for j,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:.2f}",15,HUES[j//2] if j<4 else INK,j in (2,3),"mm")
    control = cede.scores[0]["Copy"]
    if late:
        retained = sum(passes(cede.scores[t]["Key"]["pct"]) and rate(cede.scores[t]["Key"],"paddle")>=70 for t in late)
        gains = sum(ball_gain(cede.scores[t]["Key"],cede.scores[0]["Key"],control) for t in late)
        text(28,519,f"Cede from 24k    ·    Retention and paddle ≥70%    {retained}/7    ·    Ball ≥2 points above opening and copy    {gains}/7",15,INK,True)
    else:
        s = cede.stats
        text(28,433,f"Cede updates    {s.applied:,} applied    ·    {s.kept:,} confirmed    ·    {s.lost:,} discarded    ·    {s.mixed:,} mixed confirmed",15,NOTE,True)
        ok = cede.when and passes(cede.scores[6000]["Key"]["pct"]) and rate(cede.scores[6000]["Key"],"paddle")>=40
        verdict = "Passed" if ok else "Missed"
        text(28,491,f"{verdict} the 6k screen. It requires recruitment, at least 40% paddle and all four retention floors.",15,INK,True)
    text(28,553,f"Last-frame copy    ·    Ball {rate(control):.2f}%    ·    Paddle {rate(control,'paddle'):.2f}%.    Retention needs A + D ≥60%, D and E ≥80%, food ≥45%.",14,NOTE)
    text(28,582,"The paired score requires both letters on conflicting targets. Each reader can decline a weak specialist match.",14,NOTE)
    return p


def comparison(data):
    p = Page()
    text = p.text
    end = data.ticks[-1]
    full,cede = data.runs
    title(p,data,"RETAINED SKILLS",f"Tick {end:,}    ·    percent","What does the bank give up for Breakout?")
    if cede.when:
        line = f"At tick {cede.when:,}, the familiar readers moved to the base. The previous slot 1 weights and optimizer were reset."
    else:
        line = "No slot was released. Only the existing three private predictors are available."
    text(28,106,line,15,NOTE)
    xs = np.linspace(248,896,8)
    for x,s in zip(xs,("Ball","Paddle","A","D","E","A + D","Food","Poison"),strict=True):
        text(x,147,s,14,NOTE,True,"mm")
    rows = [("Full","Key",full),("Cede","Key",cede),("Cede Auto","Auto",cede),
            ("Force slot 1","First",cede),("Force slot 2","Second",cede),("Force slot 3","Third",cede)]
    if cede.when:
        rows.append(("Force base","Fourth",cede))
    rows.append(("Copy last frame","Copy",cede))
    for j,(label,method,run) in enumerate(rows):
        y = 179+29*j
        if j==1:
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,label,15,HUES[1] if j==1 else INK,True)
        row = run.scores[end][method]
        vals = [rate(row),rate(row,"paddle")]
        if method!="Copy":
            vals.extend(row["pct"][w] for w in ("A","D","E","joint","Discs","poison"))
        for x,v in zip(xs,vals):
            text(x,y,f"{v:.2f}",15,INK,j==1,"mm")
    text(28,425,"Auto compares suffix errors. The forced controls use one predictor for every example, regardless of the key.",14,NOTE)
    if cede.when:
        counts = cede.scores[end]["Key"]["choice"]
        text(28,465,f"Cede visual selections    ·    Slot 1 on {counts[COURT][0]}/1,024 court histories    ·    Base on {counts['A'][3]}/896 A and {counts['Discs'][3]}/1,024 Discs",15,INK,True)
    text(28,519,"Only three private vectors can change. The existing frozen predictor becomes a fourth read option after release.",14,NOTE)
    text(28,555,"The extra frozen vector has 15,808 float32 values (63,232 bytes) when the underlying matrices are shared.",14,NOTE)
    return p


def summary(data):
    p = Page()
    text = p.text
    title(p,data,"CAPACITY",f"Breakout    ·    {data.ticks[-1]:,} ticks","How much of the new training becomes permanent?")
    text(28,108,"The first 31 windows mix E and Breakout. Both runs continue the same optimizer and pending block from E.",15,NOTE)
    xs = (231,395,565,734,869)
    for x,label in zip(xs,("Applied","Confirmed","Discarded","Still live","Mixed kept"),strict=True):
        text(x,171,label,15,NOTE,True,"mm")
    for i,run in enumerate(data.runs):
        y = 220+i*55
        text(28,y,run.name,17,HUES[i],True)
        s = run.stats
        for x,k in zip(xs,(s.applied,s.kept,s.lost,s.applied-s.kept-s.lost,s.mixed),strict=True):
            text(x,y,f"{k:,}",17,INK,True,"mm")
    text(28,344,"Only updates from the new stream count here. The inherited streak determines when a block can be confirmed.",14,NOTE)
    text(28,405,"Destination of familiar inputs",18,INK,True)
    for i,run in enumerate(data.runs):
        y = 453+48*i
        text(28,y,run.name,16,HUES[i],True)
        dest = f"Base from tick {run.when:,}    ·    slot 1 becomes available for Breakout" if run.when else "Slot 1    ·    no additional key allocated"
        text(165,y,dest,16,INK,True)
    text(28,568,"Cede needs 32 consecutive unmatched high-error requests. An interrupted streak releases nothing.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),4*FPS
    when = data.runs[1].when
    times = set(range(1,97))
    if when:
        times.update(range(max(1,when-34),min(when+48,data.ticks[-1])+1))
    for t in sorted(times):
        yield event(data,t),13 if t==when else 1
    yield summary(data),6*FPS
    yield forecast(data,500),3*FPS
    yield forecast(data,6000),4*FPS
    if data.ticks[-1]>6000:
        for h in range(1,9):
            yield forecast(data,data.ticks[-1],h),FPS//2
    yield trajectory(data),9*FPS
    yield comparison(data),10*FPS


def render(out,fresh,discs,previous,arms=ARMS,ticks=None):
    data = read(out,fresh,discs,previous,arms,ticks)
    save(out,(trajectory(data),comparison(data),forecast(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","fresh","discs","previous"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
