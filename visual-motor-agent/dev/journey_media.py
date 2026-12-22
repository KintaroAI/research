"""Task 00366. One writer schedule from the first refusals through the returns."""
import argparse
import json
from pathlib import Path

import numpy as np

import buffer_media as B
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from journey_inputs import JOIN, LENGTH, PREFIX, TICKS, WORLDS
import nearby_inputs
import nearby_media as N
import repack_media as P
from resident_media import SLOTS, meets
from return_media import NEUTRAL
from shuffles_media import allocations
from suffix_media import panel
from temper_media import slow_runs
from trace_train import original
from synapse_eval import fingerprint
from synapse_media import save
from veto_media import title


TARGET = np.array([4,4,1,2,0,3,4])
SHORT = TICKS[:6]


def mixed(labels):
    """First 31 completed windows after each switch include the preceding world."""
    if labels.ndim!=1 or not len(labels) or labels.max()>=len(WORLDS):
        raise ValueError("Expected the recorded world labels")
    starts = np.r_[labels[0]!=4,labels[1:]!=labels[:-1]]
    last = np.maximum.accumulate(np.where(starts,np.arange(len(labels)),-32))
    return np.arange(len(labels))-last<31


def classify(r,labels):
    """Attribute temporary and retained changes to source windows, never to confirmation time."""
    before = np.ones(len(labels),bool)
    if r.when is not None:
        before[r.when-1:] = False
    junction = mixed(labels)
    target = TARGET[labels]
    wrong = (r.writes<4)&(r.writes!=target)&~junction
    bad_key = (r.keys!=np.where(target==4,0,target+1))&~junction
    kept = r.status==B.KEPT
    return dict(before=before,junction=junction,wrong=wrong,kept=kept,
                correct=kept&~(junction|wrong),wrong_keys=r.included&bad_key,
                mixed_keys=r.included&junction)


def trace(folder,relative,ticks,labels):
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],ticks)
        r = allocations(f)
        r.writes,r.keys = f["writes"],f["chosen"]
        r.included,r.promoted = f["incorporated"],f["promoted"]
        r.routes = {w:f[w+"_route"] for w in (*N.RULES,COURT)}
    with np.load(relative/"Cede"/"training.npz") as f:
        prefix = np.where(f["chosen"]==3,4,f["chosen"])
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"],r.writes)
    with np.load(folder/"events.npz") as f:
        r.cold,r.evicted,r.residents = f["cold"],f["evicted"],f["residents"]
    r.slow = np.load(folder/"cold_rate.npy")
    np.testing.assert_array_equal(slow_runs(r.writes,r.cold),r.slow,strict=True)
    book = B.ledger(np.r_[prefix,r.writes],4)
    r.status = B.state(book,len(book.writes),len(prefix))
    r.stats = classify(r,labels)
    return r


def readings(out,name,r,ticks,discs):
    folder = out/name
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    r.scores,r.samples = {},{}
    for i,t in enumerate(ticks):
        n = 3+int(r.when is not None and t>=r.when)
        for m,stem in zip(N.MODES,("","slow_"),strict=True):
            row = json.loads((folder/f"{m}score_{t}.json").read_text())["Key"]
            r.scores[t,m] = row
            for w,q in r.routes.items():
                np.testing.assert_array_equal(np.bincount(q[i],minlength=n+1),row["choice"][w])
            if t not in (0,JOIN,6000,ticks[-1]):
                continue
            with np.load(folder/f"{stem}{t}.npz") as f:
                bank = [*f["values"],base]
            if len(bank)!=n+1:
                raise ValueError("Wrong number of private predictors")
            for w,q in r.routes.items():
                index = int(q[i,0 if w==COURT else 384])
                with np.load(out/"forecasts"/f"{fingerprint(bank[index])}.npz") as f:
                    image = f[w+"_sample"][0,7] if w==COURT else f[w+"_sample"][1,6]
                r.samples[t,m,w] = P.display(index,n),image


def read(out,relative,discs,shuffles,uneven,ticks=TICKS,*,arm="Journey",source=None,number=351):
    if tuple(ticks) not in (SHORT,TICKS):
        raise ValueError("Unexpected score schedule")
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.ticks = number,ticks
    source = source or out
    with np.load(source/"stream.npz") as f:
        d.labels = f["labels"][:ticks[-1]]
        np.testing.assert_array_equal(f["labels"],np.repeat(f["order"],f["lengths"]))
    d.frames = np.load(source/"frames.npy",mmap_mode="r")[:31+ticks[-1]]
    np.testing.assert_array_equal(d.frames[:31+JOIN],np.load(shuffles/"frames.npy",mmap_mode="r")[:31+JOIN])
    np.testing.assert_array_equal(d.frames[31+JOIN:],np.load(uneven/"frames.npy",mmap_mode="r")[31:31+ticks[-1]-JOIN])
    d.r = trace(out/arm,relative,ticks,d.labels)
    readings(out,arm,d.r,ticks,discs)
    d.history,d.future = first_case()
    with np.load(shuffles/"Agreement"/"selection.npz") as f:
        d.prior = allocations(f)
    d.prior.pair = [json.loads((shuffles/"Agreement"/f"{m}score_{JOIN}.json").read_text())["Key"]["pct"]["DF"]
                    for m in N.MODES]
    return d


def pair(r,t):
    return tuple(r.scores[t,m]["pct"]["DF"] for m in N.MODES)


def acquisition(d):
    p = Page()
    text = p.text
    r = d.r
    title(p,d,"ARRIVAL","One uninterrupted sequence","How much can the new predictor learn in 500 F frames?")
    text(28,108,"The stream begins with 4,096 shuffled frames and 500 of F. Unequal visits to six worlds start at tick 4,597.",15,NOTE)
    for i,(name,run,values) in enumerate((("Agreement   ·   vm-00350",d.prior,d.prior.pair),
                                          ("Continuous run",r,pair(r,JOIN)))):
        y = 190+36*i
        if i:
            p.box(20,y-16,940,y+16,PALE)
        text(28,y,name,15,INK,True)
        result = (f"{run.when:,}" if run.when else "—",str(sum(not z[2] for z in run.checks.values())),
                  f"Slot {run.parent+1}" if run.when else "—",*(f"{v:.2f}%" for v in values))
        for x,label,s in zip((350,485,609,744,878),("Opens","Rejected","Parent","Live pair","Kept pair"),result,strict=True):
            if i==0:
                text(x,151,label,14,NOTE,True,"mm")
            text(x,y,s,15,INK,True,"mm")
    text(28,274,"Rejected counts full blocks of 32 refused observations. Both paired scores above use the first 500 F frames.",14,NOTE)
    text(28,317,"Paired D + F requires both answers correct on each changed letter",16,INK,True)
    xs = (202,327,458,585,711,859)
    text(28,361,"Tick",14,NOTE,True)
    for x,s in zip(xs,("D conflict","F conflict","Live pair","Kept pair","F → 4","D → 2"),strict=True):
        text(x,361,s,14,NOTE,True,"mm")
    for j,t in enumerate(sorted({0,PREFIX,JOIN,6000,d.ticks[-1]})):
        y = 394+30*j
        if t==JOIN:
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,f"{t:,}",14,INK,True)
        row = r.scores[t,""]
        c = row["choice"]
        vals = (row["pct"]["D_conflict"],row["pct"]["F_conflict"],*pair(r,t))
        labels = (*(f"{v:.2f}%" for v in vals),str(c["F"][3]) if len(c["F"])==5 else "—",str(c["D"][1]))
        for x,s in zip(xs,labels,strict=True):
            text(x,y,s,15,INK,t==JOIN,"mm")
    text(28,565,"Conflict scores cover 2,688 cells at +7. Arrows count visual choices out of 896 open histories per rule.",14,NOTE)
    return p


def access(d):
    p = Page()
    text = p.text
    r = d.r
    stats = r.stats
    kept = stats["kept"]
    title(p,d,"MEMORY",f"Through tick {d.ticks[-1]:,}","What survives the switches?")
    text(28,106,"Two optimizer histories remain after recruitment. A writer without one starts at a quarter rate until a pause or switch.",14,NOTE)
    xs = np.linspace(253,884,6)
    for x,label in zip(xs,("Updates","Discarded","Temporary","Kept","Correct kept","Key inputs"),strict=True):
        text(x,154,label,14,NOTE,True,"mm")
    for k,name in enumerate(SLOTS):
        y = 190+34*k
        if k%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,name,15,INK,True)
        w = r.writes==k
        masks = (w,w&(r.status==B.LOST),w&np.isin(r.status,(B.LIVE,B.PENDING)),w&kept,
                 w&stats["correct"],r.included&(r.keys==k+1))
        for x,mask in zip(xs,masks,strict=True):
            text(x,y,f"{mask.sum():,}",15,INK,True,"mm")
    text(28,334,f"Cold starts {r.cold.sum():,}     ·     quarter-rate updates {r.slow.sum():,}     ·     optimizer evictions {(r.evicted<4).sum():,}",16,INK,True)
    text(28,378,"Mixed windows straddle a switch. Wrong means an update to another specialist on a single-world window.",14,NOTE)
    xs = (384,534,700,867)
    for x,label in zip(xs,("Mixed kept","Wrong kept","Mixed key","Wrong key"),strict=True):
        text(x,418,label,14,NOTE,True,"mm")
    for i,(label,region) in enumerate((("Before recruitment",stats["before"]),
                                       ("From recruitment",~stats["before"]))):
        y = 455+i*34
        text(28,y,label,15,INK,True)
        for x,mask in zip(xs,(kept&stats["junction"],kept&stats["wrong"],stats["mixed_keys"],stats["wrong_keys"]),strict=True):
            n = int((region&mask).sum())
            text(x,y,f"{n:,}",15,BAD if n else INK,True,"mm")
    text(28,535,"Key inputs count signatures ultimately incorporated, by source time. Kept counts confirmed weight updates.",14,NOTE)
    text(28,574,"The tables exclude inherited changes from earlier streams. The fixed base handles A and Discs.",14,NOTE)
    return p


def trend(d):
    p = Page()
    text = p.text
    r = d.r
    title(p,d,"SCORES","Visual reader    ·    percent","Which predictions hold up as the worlds return?")
    text(28,104,"Live includes provisional steps. Kept uses permanent weights only. Paddle and ball use a two-pixel tolerance at +8.",14,NOTE)
    xs = np.linspace(152,897,9)
    text(28,141,"Tick",14,NOTE,True)
    for x,s in zip(xs,("A + D","D","E","Food","D + F","Kept pair","Paddle","Kept pad.","Ball hits"),strict=True):
        text(x,141,s,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 169+i*(22 if len(d.ticks)>6 else 46)
        if i%2 or t==JOIN:
            p.box(20,y-10,940,y+10,"#d6eee9" if t==JOIN else PALE)
        text(28,y,f"{t:,}",14,INK,True)
        live,slow = (r.scores[t,m] for m in N.MODES)
        vals = (*(live["pct"][k] for k in ("joint","D","E","Discs")),*pair(r,t),rate(live,"paddle"),rate(slow,"paddle"))
        for x,v,goal in zip(xs[:8],vals,(60,80,80,45,60,60,70,70),strict=True):
            fail = t>=24000 and v<goal
            text(x,y,f"{v:.2f}",14,BAD if fail else INK,t==JOIN or fail,"mm")
        text(xs[-1],y,str(live["ball"]["hits"]),14,INK,True,"mm")
    text(28,537,"Unmarked columns use live weights. Kept pair scores D + F. Ball counts use 1,005 visible targets per reading.",14,NOTE)
    text(28,575,"From 24k    ·    both pairs ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball has no floor.",15,INK,True)
    return p


def outcome(d):
    p = Page()
    text = p.text
    r = d.r
    late = [t for t in d.ticks if t>=24000]
    title(p,d,"RETENTION","Open histories only","How reliable is each skill across the measured visits?")
    text(28,109,"Minimum score across all late readings. A single miss fails the corresponding floor." if late else
         "These scores at tick 6,000 use the stricter late criteria. They cannot establish late retention.",15,NOTE)
    times = late or [6000]
    xs = np.linspace(190,880,7)
    for x,s in zip(xs,("A + D","D + F","D","E","Food","Paddle","All floors"),strict=True):
        text(x,162,s,14,NOTE,True,"mm")
    for i,m in enumerate(N.MODES):
        y = 201+37*i
        rows = [r.scores[t,m] for t in times]
        text(28,y,"Kept" if i else "Live",15,INK,True)
        vals = (*(min(q["pct"][k] for q in rows) for k in ("joint","DF","D","E","Discs")),
                min(rate(q,"paddle") for q in rows))
        for x,v in zip(xs[:6],vals,strict=True):
            text(x,y,f"{v:.2f}%",15,INK,True,"mm")
        text(xs[-1],y,f"{sum(meets(q) for q in rows)}/{len(rows)}",15,INK,True,"mm")
    text(28,296,"Final reading    ·    percent except ball hits",16,INK,True)
    for x,s in zip(xs,("A","F","Food","Poison","Paddle","Ball hits","Ball rate"),strict=True):
        text(x,345,s,14,NOTE,True,"mm")
    for i,m in enumerate(N.MODES):
        y = 384+37*i
        q = r.scores[d.ticks[-1],m]
        text(28,y,"Kept" if i else "Live",15,INK,True)
        vals = (*(f"{q['pct'][k]:.2f}" for k in ("A","F","Discs","poison")),f"{rate(q,'paddle'):.2f}",
                f"{q['ball']['hits']}/{q['ball']['n']:,}",f"{rate(q):.2f}%")
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,INK,True,"mm")
    text(28,492,"The ball and paddle use separate targets. Accurate paddle forecasts alone cannot establish ball tracking.",14,NOTE)
    text(28,539,"One continuous run on previously used streams. Scores are sampled at checkpoints only.",15,INK,True)
    return p


def event(d,t):
    p = Page()
    text = p.text
    r = d.r
    i = t-1
    title(p,d,"CONTINUOUS STREAM",f"Tick {t:,}   ·   {WORLDS[d.labels[i]]}","Which specialist gets the next update?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        w = d.labels[i+delta] if i+delta>=0 else 4
        color = GOOD if w==d.labels[i] else NOTE
        panel(p,x,94,78,d.frames[31+i+delta],color)
        text(x,194,WORLDS[w],14,color,True,"mm")
    text(28,228,"6 of 24 observed frames",15,INK,True)
    text(932,228,"First and last of 8 targets",15,INK,True,"rm")
    for j,(label,ids) in enumerate((("Proposal",(int(r.keys[i])-1 if r.keys[i] else 4,)),
                                    ("Updating",(r.writes[i],)),("Saved histories",r.residents[i]))):
        y = 279+54*j
        text(28,y,label,16,INK,True)
        for k,s in enumerate(("Breakout","D","E","F","Base")):
            if j and k==4:
                continue
            x = 276+k*129
            active = k in ids
            p.box(x-57,y-18,x+57,y+18,P.HUES[k] if active else NEUTRAL)
            text(x,y,s,14,"white" if active else NOTE,True,"mm")
    if t in r.checks:
        v,q,ok = r.checks[t]
        message = f"Agreement {v:.5f}   ·   parent {q:.5f}   ·   "+("recruit slot 4 for a new skill" if ok else "keep waiting")
    elif r.evicted[i]<4:
        message = f"The new optimizer history replaces {SLOTS[r.evicted[i]]}’s history. Its model weights stay available."
    elif r.promoted[i]:
        message = "The earlier block of signatures now updates the selected key."
    elif r.slow[i]:
        message = "The run began without a saved optimizer. Quarter-rate learning continues until a pause or switch."
    elif r.writes[i]<4:
        message = "The writer is active at the ordinary rate."
    else:
        message = "No training step on this window."
    text(28,454,message,16,INK,True)
    text(28,510,"The four slots are named by their observed roles. Base is fixed. Only colored squares are active in that row.",14,NOTE)
    text(28,566,"Selected times    ·    recruitment decisions, the switch to the return stream and first optimizer replacement.",14,NOTE)
    return p


def boards(d,t):
    p = Page()
    text = p.text
    title(p,d,"LETTER PREDICTIONS",f"Tick {t:,}    ·    +7","What do D and F predict for the same ending?")
    text(28,107,"First open board at age 3. Gold outlines the three cells that change differently. Kept uses permanent weights.",14,NOTE)
    xs = (151,322,500,677,862)
    for x,s in zip(xs,("−7","Last input","Live","Kept","Answer +7"),strict=True):
        text(x,145,s,15,INK,True,"mm")
    for j,w in enumerate(N.RULES):
        y = 169+179*j
        text(28,y+62,w,24,INK,True)
        earlier,last,target = d.pages[w,3]
        panel(p,xs[0],y,128,earlier)
        N.highlight(p,xs[1],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        for x,m in zip(xs[2:4],N.MODES,strict=True):
            slot,img = d.r.samples[t,m,w]
            N.highlight(p,x,y,img,d.cells)
            text(x,y+146,"Base" if slot==4 else f"Slot {slot+1}",15,P.HUES[slot],True,"mm")
    text(28,545,"Last input → D or F",16,INK,True)
    for x,change in zip((369,591,814),d.changes,strict=True):
        text(x,545,change,17,INK,True,"mm")
    a,b = pair(d.r,t)
    text(28,579,f"All 2,688 conflict cells    ·    live pair {a:.2f}%    ·    kept pair {b:.2f}%",14,NOTE)
    return p


def court(d):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT","Open histories    ·    +8","The paddle and ball are separate prediction tests")
    text(28,107,"First open history. Counts cover all paddle targets and all visible balls at +8 within two pixels.",15,NOTE)
    xs = (233,434,635,836)
    for x,s in zip(xs,("Last input","Live","Kept","Answer +8"),strict=True):
        text(x,146,s,15,INK,True,"mm")
    for i,t in enumerate((JOIN,d.ticks[-1])):
        y = 175+197*i
        text(28,y+61,f"Tick {t:,}",15,INK,True)
        for x,img in zip(xs,(d.history[-1],*(d.r.samples[t,m,COURT][1] for m in N.MODES),d.future[-1]),strict=True):
            panel(p,x,y,128,img)
        scores = [d.r.scores[t,m] for m in N.MODES]
        for x,m in zip((35,488),("Live","Kept"),strict=True):
            q = scores[int(m=="Kept")]
            text(x,y+152,f"{m}    ·    paddle {q['paddle']['hits']:,}/1,024    ·    ball {q['ball']['hits']:,}/1,005",15,INK,True)
    return p


def scene_ticks(d):
    r = d.r
    focus = {JOIN,JOIN+1}
    for mask in (r.cold,r.evicted<4,r.promoted):
        onset = np.flatnonzero(mask)
        if len(onset):
            focus.add(int(onset[0])+1)
    if r.when is not None:
        focus.add(r.when)
    times = set(range(1,64,8))|set(range(PREFIX-7,PREFIX+99,7))|set(range(JOIN-7,JOIN+104,6))
    checked = list(r.checks)
    times.update(checked[:3]+checked[-4:])
    for center in focus:
        times.update(range(max(1,center-21),min(d.ticks[-1]+1,center+24),7))
    for t in sorted(times|focus):
        yield t,FPS if t in focus else 1


def scenes(d):
    yield boards(d,0),2*FPS
    for t,hold in scene_ticks(d):
        yield event(d,t),hold
    for t in sorted({JOIN,6000,d.ticks[-1]}):
        yield boards(d,t),2*FPS
    yield court(d),5*FPS
    for page in (acquisition,access,trend,outcome):
        yield page(d),7*FPS


def render(out,relative,discs,shuffles,uneven,ticks=TICKS):
    d = read(out,relative,discs,shuffles,uneven,ticks)
    save(out,(acquisition(d),access(d),trend(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs","shuffles","uneven"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--ticks",nargs="+",type=int,default=TICKS)
    render(**vars(parser.parse_args()))
