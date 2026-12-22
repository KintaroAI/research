"""Task 00369. Show which short visits retain the first eight updates."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cede_media as C
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import COURT, first_case, rate
from nearby_media import MODES
from repack_media import HUES
import resident_media as R
from return_media import NEUTRAL
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
import temper_media as T
from trace_train import original
from uneven_media import boundaries
from veto_media import title


def retained(run,early):
    """Unique permanent source updates at this uninterrupted run length."""
    if run<0:
        raise ValueError("Invalid run length")
    if early and 32<=run<64:
        return 8
    return max(0,run//32-1)*32


def confirmed(prefix,writes,early):
    """The inherited writer follows its old rule until the first switch."""
    whole = np.r_[prefix,writes]
    breaks = np.r_[0,np.flatnonzero(np.diff(whole))+1,len(whole)]
    keep = np.zeros(len(whole),bool)
    for a,b in zip(breaks[:-1],breaks[1:],strict=True):
        if whole[a]<4:
            keep[a:a+retained(b-a,early and a>=len(prefix))] = True
    return keep[len(prefix):]


def visits(d):
    """Credit a step only to the visit in which its own 32-frame window ends."""
    for i,(a,b) in enumerate(zip(d.edges[:-1],d.edges[1:],strict=True)):
        slot = R.TARGET[d.order[i]]
        if b>len(d.labels) or slot==4:
            continue
        index = np.flatnonzero((d.writes[a:b]==slot)&~d.mixed[a:b])+a
        old,new = [int(r.kept[index].sum()) for r in d.runs]
        yield SimpleNamespace(start=int(a),stop=int(b),length=int(b-a),slot=int(slot),index=index,old=old,new=new)


def arm(root,name,early,prefix,ticks,base):
    folder = root/"Quarter"
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"][:len(ticks)],ticks)
        routes = {w:f[w+"_route"][:len(ticks)] for w in R.WORLDS}
        writes = f["writes"][:ticks[-1]]
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"][:len(writes)],writes)
    with np.load(folder/"events.npz") as f:
        cold,evicted,residents = (f[k][:len(writes)] for k in ("cold","evicted","residents"))
    slow = np.load(folder/"cold_rate.npy")[:len(writes)]
    np.testing.assert_array_equal(slow,T.slow_runs(writes,cold))
    r = SimpleNamespace(name=name,writes=writes,kept=confirmed(prefix,writes,early),routes=routes,early=early,
                        slow=slow,cold=cold,evicted=evicted,residents=residents,scores={},samples={})
    for i,t in enumerate(ticks):
        for m,stem in zip(MODES,("","slow_"),strict=True):
            row = json.loads((folder/f"{m}score_{t}.json").read_text())["Key"]
            r.scores[t,m] = row
            for w,q in routes.items():
                np.testing.assert_array_equal(np.bincount(q[i],minlength=5),row["choice"][w])
            if t not in (6000,24000,28000,ticks[-1]):
                continue
            slot = int(routes[COURT][i,0])
            with np.load(folder/f"{stem}{t}.npz") as f:
                vector = f["values"][slot] if slot<4 else base
            with np.load(root/"forecasts"/f"{fingerprint(vector)}.npz") as f:
                r.samples[t,m] = f["Breakout_sample"][0,7]
    return r


def read(out,repack,uneven,discs,arms=("Quarter",),ticks=None):
    if ticks is None:
        with np.load(out/"Quarter"/"selection.npz") as f:
            ticks = f["ticks"].tolist()
    if tuple(arms)!=("Quarter",) or tuple(ticks) not in (C.SHORT,C.SAVES):
        raise ValueError("Expected Quarter with a complete score schedule")
    with np.load(uneven/"stream.npz") as f:
        order,labels = f["order"],f["labels"][:ticks[-1]]
        edges,_,mixed = boundaries(order,f["lengths"],labels)
    with np.load(repack/"Cede"/"training.npz") as f:
        prefix = f["chosen"]
    state,_ = original(discs,960000)
    with np.load(out/"Quarter"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    runs = (arm(uneven,"Original",False,prefix,ticks,base),arm(out,"Early",True,prefix,ticks,base))
    np.testing.assert_array_equal(runs[0].writes,runs[1].writes)
    for w in R.WORLDS:
        np.testing.assert_array_equal(runs[0].routes[w],runs[1].routes[w])
    d = SimpleNamespace(number=354,ticks=ticks,order=order,labels=labels,edges=edges,mixed=mixed,
                        runs=runs,writes=runs[0].writes,frames=np.load(uneven/"frames.npy",mmap_mode="r"))
    d.history,d.future = first_case()
    d.short = [v for v in visits(d) if v.length==96]
    return d


def access(d):
    p = Page()
    text = p.text
    title(p,d,"SHORT VISITS",f"Through tick {d.ticks[-1]:,}","Can 96 ticks leave a permanent change?")
    text(28,105,"Both writers wait for 32 proposals. Early saves a snapshot at update 8 and confirms it at 32 on a new run.",15,NOTE)
    xs = (223,402,574,737,874)
    for x,s in zip(xs,("Visit begins","First pure step","Pure steps","Original kept","Early kept"),strict=True):
        text(x,153,s,14,NOTE,True,"mm")
    for i,v in enumerate(d.short):
        y = 191+33*i
        if i%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,R.SLOTS[v.slot],15,INK,True)
        vals = (f"{v.start+1:,}",f"{v.index[0]+1:,}" if len(v.index) else "—",str(len(v.index)),str(v.old),str(v.new))
        for x,s in zip(xs,vals,strict=True):
            text(x,y,s,15,GOOD if x==xs[-1] and v.new>v.old else INK,True,"mm")
    if not d.short:
        text(28,206,"This prefix ends before the first 96-tick visit to a trainable specialist.",16,NOTE)
    text(28,337,"Counts cover correct updates to trainable specialists on single-world windows. The fixed base is excluded.",14,NOTE)
    text(28,381,"Unique permanent steps by visit duration",16,INK,True)
    rows = list(visits(d))
    for i,(label,v) in enumerate((("64 ticks",[v for v in rows if v.length==64]),
                                  ("96 ticks",d.short),("128 ticks or longer",[v for v in rows if v.length>=128]))):
        y = 423+i*34
        text(28,y,label,15,INK,True)
        text(311,y,f"Visits {len(v)}",15,NOTE,True)
        text(481,y,f"Original {sum(s.old for s in v):,}",15,NOTE,True)
        text(710,y,f"Early {sum(s.new for s in v):,}",15,GOOD,True)
    text(28,555,"At update 64 both have kept 32 steps. Early adds 24 to its first eight, avoiding any double count.",15,INK,True)
    return p


def event(d,v,i):
    p = Page()
    text = p.text
    a = int(v.index[0])
    run = max(0,i+1-a)
    if run and not (d.writes[a:i+1]==v.slot).all():
        run = 0
    w = R.SLOTS[v.slot]
    title(p,d,"WRITER HISTORY",f"Tick {i+1:,}    ·    frame {i-v.start+1} of {v.length}",f"{w}    ·    can this visit confirm its first updates?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        k = i+delta
        label = R.WORLDS[d.labels[k]] if k>=0 else "F"
        panel(p,x,99,76,d.frames[31+k],GOOD if label==w else NOTE)
        text(x,194,label,14,NOTE,True,"mm")
    text(28,229,"6 of 24 observed frames",15,INK,True)
    text(932,229,"First and last of 8 targets",15,INK,True,"rm")
    for x,s in ((265,"Writer"),(526,"Saved optimizer histories"),(748,"Run length"),(874,"Kept")):
        text(x,278,s,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 323+62*j
        text(28,y,r.name,15,INK,True)
        for x,slots in ((265,(r.writes[i],)),(526,r.residents[i])):
            for k,s in enumerate(("Court","D","E","F")):
                u = x+(k-1.5)*52
                p.box(u-23,y-16,u+23,y+16,HUES[k] if k in slots else NEUTRAL)
                text(u,y,s,13,"white" if k in slots else NOTE,True,"mm")
        text(748,y,str(run),16,INK,True,"mm")
        text(874,y,str(retained(run,r.early)),16,INK,True,"mm")
    if run>=32:
        line = "Early confirms the first eight. Original is still waiting for a second block of 32 updates."
    elif run>=8:
        line = "Early holds the update-8 snapshot temporarily. It can still be discarded."
    else:
        line = "Both policies have identical writer assignments. Neither can commit a new step yet."
    text(28,451,line,16,INK,True)
    text(28,504,"Run length and kept count only this visit’s writer. Earlier updates can continue briefly during a switch.",14,NOTE)
    text(28,560,"Court is Breakout. This is the first 96-tick visit to a trainable specialist.",14,NOTE)
    return p


def trend(d):
    p = Page()
    text = p.text
    title(p,d,"LIVE AND PERMANENT","Open histories    ·    percent","Does earlier confirmation affect retention?")
    text(28,104,"A D + F pair needs both answers right on a changed cell. Paddle forecasts at +8 allow two pixels of error.",15,NOTE)
    xs = np.linspace(165,892,8)
    for i,s in enumerate(("D + F live","D + F kept","Paddle live","Paddle kept")):
        text((xs[2*i]+xs[2*i+1])/2,146,s,16,INK,True,"mm")
    text(28,178,"Tick",14,NOTE,True)
    for x,r in zip(xs,d.runs*4,strict=True):
        text(x,178,r.name,14,NOTE,True,"mm")
    for i,t in enumerate(d.ticks):
        y = 210+i*(25 if len(d.ticks)>4 else 47)
        if i%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,f"{t:,}",14,INK,True)
        rows = [r.scores[t,m] for m in MODES for r in d.runs]
        values = [row["pct"]["DF"] for row in rows]+[rate(row,"paddle") for row in rows]
        for k,(x,v) in enumerate(zip(xs,values,strict=True)):
            miss = t>=24000 and v<(60 if k<4 else 70)
            text(x,y,f"{v:.2f}",15,BAD if miss else INK,t in (24000,28000),"mm")
    text(28,531,"Kept uses permanent weights only. Live also uses temporary updates. Original is vm-00349 Quarter.",15,INK,True)
    text(28,575,"The first 96-tick visit to a trainable specialist falls between the 24k and 28k readings.",14,NOTE)
    return p


def balance(d):
    p = Page()
    text = p.text
    title(p,d,"TRADEOFFS","Open histories","Do earlier promotions change the optimizer schedule?")
    xs = np.linspace(238,871,6)
    for x,s in zip(xs,("Cold starts","Evictions","Slow steps","Kept","Mixed kept","Wrong kept"),strict=True):
        text(x,122,s,14,NOTE,True,"mm")
    for j,r in enumerate(d.runs):
        y = 157+j*34
        text(28,y,r.name,15,INK,True)
        wrong = (r.writes!=R.TARGET[d.labels])&~d.mixed
        vals = (r.cold.sum(),(r.evicted<4).sum(),r.slow.sum(),r.kept.sum(),(r.kept&d.mixed).sum(),(r.kept&wrong).sum())
        for x,v in zip(xs,vals,strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,239,"Slow steps use the quarter rate for a run begun without saved history. Kept counts current steps only.",14,NOTE)
    late = [t for t in d.ticks if t>=24000]
    times = late or [6000]
    text(28,285,"Seven late readings from 24k through 48k" if late else "Early 6k reading under the late floors",16,INK,True)
    xs = (312,476,641,836)
    for x,s in zip(xs,("Min paddle","Mean paddle","All floors","Ball hits"),strict=True):
        text(x,323,s,14,NOTE,True,"mm")
    averages = []
    for i,(r,m) in enumerate((r,m) for r in d.runs for m in MODES):
        y = 358+i*33
        if i>=2:
            p.box(20,y-15,940,y+15,PALE)
        low,avg,passed,hits = T.metrics([r.scores[t,m] for t in times])
        averages.append(avg)
        text(28,y,r.name+(" permanent" if m else " live"),15,INK,True)
        for x,s in zip(xs,(f"{low:.2f}%",f"{avg:.2f}%",f"{passed}/{len(times)}",f"{hits}/{1005*len(times):,}"),strict=True):
            text(x,y,s,15,INK,True,"mm")
    if late:
        a,b = np.subtract(averages[2:],averages[:2])
        text(28,511,f"Early minus Original    ·    mean paddle change    ·    live {a:+.2f} points    ·    permanent {b:+.2f} points",15,INK,True)
    text(28,564,"Both pairs ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Repeated ball readings share the same test cases.",14,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"BREAKOUT",f"Tick {t:,}   ·   forecast +8","How does the visual reader locate the paddle?")
    text(28,107,"First open history. Aggregate scores use 1,024 paddles and 1,005 visible balls.",15,NOTE)
    xs = (220,427,634,841)
    for x,s in zip(xs,("Last input","Original","Early","Observed"),strict=True):
        text(x,161,s,16,INK,True,"mm")
    for i,m in enumerate(MODES):
        y = 193+164*i
        text(28,y+63,"Kept" if m else "Live",15,INK,True)
        for x,img in zip(xs,(d.history[-1],*(r.samples[t,m] for r in d.runs),d.future[-1]),strict=True):
            panel(p,x,y,128,img)
    for x,r in zip((28,488),d.runs,strict=True):
        q = r.scores[t,""]
        text(x,551,f"{r.name} live    ·    paddle {rate(q,'paddle'):.2f}%    ·    ball hits {q['ball']['hits']}",15,INK,True)
    return p


def final(d):
    p = Page()
    text = p.text
    end = d.ticks[-1]
    title(p,d,"VISUAL READER",f"Tick {end:,}    ·    percent","Which skills survived the change?")
    text(28,106,"Both policies keep the same visual choices. Early confirmation can alter which optimizer histories survive.",15,NOTE)
    xs = np.linspace(255,874,6)
    for j,labels in enumerate((("A","D","E","F","A + D","D + F"),
                               ("Food","Poison","Paddle","Ball hits","D conflict","F conflict"))):
        top = 153+199*j
        for x,s in zip(xs,labels,strict=True):
            text(x,top,s,14,NOTE,True,"mm")
        for i,(r,m) in enumerate((r,m) for r in d.runs for m in MODES):
            y = top+34+34*i
            if i>=2:
                p.box(20,y-15,940,y+15,PALE)
            text(28,y,r.name+(" kept" if m else " live"),15,INK,True)
            q = r.scores[end,m]
            v = q["pct"]
            values = ([f"{v[k]:.2f}" for k in ("A","D","E","F","joint","DF")] if j==0 else
                      [f"{v['Discs']:.2f}",f"{v['poison']:.2f}",f"{rate(q,'paddle'):.2f}",str(q["ball"]["hits"]),
                       f"{v['D_conflict']:.2f}",f"{v['F_conflict']:.2f}"])
            for x,s in zip(xs,values,strict=True):
                text(x,y,s,15,INK,True,"mm")
    text(28,550,"Ball hits count visible targets out of 1,005. All four trainable specialists had prior experience.",14,NOTE)
    return p


def scenes(d):
    if d.short:
        v = d.short[0]
        a = int(v.index[0])
        if a==v.start or not (d.writes[a:v.stop]==v.slot).all() or d.writes[a-1]==v.slot:
            raise ValueError("Expected a single fresh writer streak")
        for i in range(v.start,v.stop):
            yield event(d,v,i),2*FPS if i in (a+7,a+31,v.stop-1) else 1
    yield access(d),8*FPS
    for t in sorted(d.runs[0].scores):
        if t[1]=="" and t[0] in (24000,28000,d.ticks[-1]):
            yield forecast(d,t[0]),3*FPS
    for fn in (trend,balance,final):
        yield fn(d),8*FPS


def render(out,repack,uneven,discs,arms=("Quarter",),ticks=None):
    d = read(out,repack,uneven,discs,arms,ticks)
    save(out,(access(d),trend(d),balance(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","repack","uneven","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Quarter"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
