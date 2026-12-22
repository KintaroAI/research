"""Task 00355. Trade optimizer histories for a new private predictor on the F arrival."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fourth_media import rate
import nearby_inputs
import nearby_media as N
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from vectors_train import PRIVATE
from veto_media import COLORS, REFUSED, title


# Display IDs remain stable when the base shifts from index 3 to index 4.
HUES = (*COLORS[:3],GOOD,COLORS[3])
DEST = (4,0,1,2,3)
WIDTH = 4096


def budget(n):
    """Model values, both moments, key sums and total, all in float32 elements."""
    if n not in (3,4):
        raise ValueError("Expected three or four private predictors")
    values,moments,keys = n*PRIVATE,(6 if n==3 else 4)*PRIVATE,(n+1)*WIDTH
    return values,moments,keys,values+moments+keys


def display(k,n):
    if n not in (3,4) or not 0<=k<=n:
        raise ValueError("Missing forecast slot")
    return 4 if k==n else int(k)


def trace(keys,writes,prefix,split,parent):
    """Keep the inherited provisional streak without treating prior skips as slot 4."""
    if (not keys.shape==writes.shape==split.shape or keys.ndim!=1 or split.sum()!=1 or
            not ((keys<5)|(keys==REFUSED)).all() or not (writes<=4).all() or not 0<=parent<3):
        raise ValueError("Unexpected recruitment log")
    i = int(np.flatnonzero(split)[0])
    if (i<31 or keys[i]!=4 or writes[i]!=3 or (keys[:i]==4).any() or
            (writes[:i]==3).any() or not (writes[i-31:i]==4).all()):
        raise ValueError("Unexpected first update")
    active = writes<4
    if not (keys[active]==writes[active]+1).all():
        raise ValueError("Update disagrees with proposed key")
    book = B.ledger(np.r_[np.where(prefix==3,4,prefix),writes],4)
    return SimpleNamespace(keys=keys,writes=writes,when=i+1,parent=parent,
                           status=B.state(book,len(book.writes),len(prefix)))


def read(out,relative,discs,nearby,arms=("Cede",),ticks=None):
    if tuple(arms)!=("Cede",):
        raise ValueError("One Cede bank is required")
    folder = out/"Cede"
    with np.load(folder/"selection.npz") as f, np.load(relative/"Cede"/"training.npz") as prior:
        if ticks is None:
            ticks = f["ticks"].tolist()
        if tuple(ticks) not in (C.SHORT,C.SAVES):
            raise ValueError("Unexpected clock")
        np.testing.assert_array_equal(ticks,f["ticks"])
        tr = trace(f["chosen"],f["writes"],prior["chosen"],f["split"],int(f["parent"]))
        if f["sums"].shape!=(len(ticks),5,WIDTH) or f["sums"].dtype!=np.float32:
            raise ValueError("Unexpected key storage")
        routes = {w:f[w+"_route"] for w in N.RULES}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(tr.writes,f["chosen"])
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.trace,d.ticks = 340,tr,ticks
    d.frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(d.frames[:6031],np.load(nearby/"frames.npy",mmap_mode="r")[:6031])
    with np.load(nearby/"Cede"/"selection.npz") as f:
        d.old = f["chosen"]
    d.prior = json.loads((nearby/"Cede"/"score_6000.json").read_text())["Key"]
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.scores,d.samples = {},{}
    for j,t in enumerate(ticks):
        n = 3+int(t>=tr.when)
        for mode,stem in zip(N.MODES,("","slow_"),strict=True):
            row = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            d.scores[t,mode] = row
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = [*f["values"],base]
            if len(values)!=n+1:
                raise ValueError("Unexpected number of specialists")
            for w,route in routes.items():
                np.testing.assert_array_equal(np.bincount(route[j],minlength=n+1),row["choice"][w])
                for sample,a in enumerate(N.AGES):
                    index = int(route[j,a*128])
                    with np.load(out/"forecasts"/f"{fingerprint(values[index])}.npz") as f:
                        image = f[w+"_sample"][sample,6]
                    guesses,_ = decode(image[None,None],d.cells[None,None])
                    hits = int((guesses[0,0]==d.answers[w,a][d.cells]).sum())
                    d.samples[t,mode,w,a] = display(index,n),image,hits
    return d


def board(d,t,age=3):
    p = Page()
    text = p.text
    title(p,d,"MATCHED BOARDS",f"Tick {t:,} of F","Does the copy give different answers from the parent?")
    text(28,104,f"First open board at age {age}. Gold marks the three cells with different targets. Only these count under each forecast.",14,NOTE)
    xs = (151,322,500,677,862)
    for x,label in zip(xs,("−7","Last input","Live +7","Permanent +7","Answer +7"),strict=True):
        text(x,140,label,15,INK,True,"mm")
    for j,w in enumerate(N.RULES):
        y = 166+181*j
        text(28,y+62,w,24,INK,True)
        earlier,last,target = d.pages[w,age]
        panel(p,xs[0],y,128,earlier)
        N.highlight(p,xs[1],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        for x,mode in zip(xs[2:4],N.MODES,strict=True):
            slot,img,hits = d.samples[t,mode,w,age]
            N.highlight(p,x,y,img,d.cells)
            name = "Base" if slot==4 else f"Slot {slot+1}"
            text(x,y+148,f"{name}    ·    {hits}/3",15,HUES[slot],True,"mm")
    text(28,547,"Last input → D or F",16,INK,True)
    for x,change in zip((369,591,814),d.changes,strict=True):
        text(x,547,change,17,INK,True,"mm")
    text(28,579,"Both readers use the same visual lookup. Permanent predictions exclude provisional learning.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    i = t-1
    tr = d.trace
    title(p,d,"A NEW WRITER",f"Tick {t:,} of F","When can a refused example open another slot?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        old = i+delta<0
        panel(p,x,99,78,d.frames[i+delta+31],NOTE if old else GOOD)
        text(x,199,"Breakout" if old else "F",14,NOTE,True,"mm")
    text(28,235,"6 snapshots of 24 observed frames",15,INK,True)
    text(932,235,"First and last of 8 targets",15,INK,True,"rm")
    text(510,272,"Most recent 64 decisions",14,NOTE,True)
    for j,(label,n,series) in enumerate((("Prior key",4,d.old),("New key",5,tr.keys),("Writer",4,tr.writes))):
        y = 309+j*52
        text(28,y,label,16,INK,True)
        for k in range(n):
            x = 157+k*45
            color = HUES[k if j==2 else DEST[k]]
            p.box(x-16,y-16,x+16,y+16,color if series[i]==k else R.NEUTRAL)
            text(x,y,str(k+1),15,"white" if series[i]==k else NOTE,True,"mm")
        for pos in range(max(0,t-64),t):
            x = 926-(i-pos)*8
            k = int(series[pos])
            color = R.NEUTRAL if k>=n else HUES[k if j==2 else DEST[k]]
            p.box(x,y-14,x+6,y+14,color)
    if t<tr.when:
        line = "Recruitment needs 32 consecutive rejected high-error requests and an idle writer."
    else:
        line = f"At tick {tr.when}, key 5 opened slot 4 with the committed values and optimizer of slot {tr.parent+1}."
    text(28,485,line,16,INK,True)
    text(28,531,"Key 1 selects the fixed base. Keys 2–5 select slots 1–4. Gray means no assignment or update.",15,NOTE)
    text(28,570,"Prior key shows the previous run on the same recording without recruitment. Labels are for display only.",14,NOTE)
    return p


def storage(d):
    p = Page()
    text = p.text
    title(p,d,"ALLOCATION",f"Tick {d.trace.when:,} of F","What did a fourth predictor cost?")
    text(28,110,"The new slot copies the closest high-error parent. Its key starts with just the current history.",15,NOTE)
    xs = (321,513,706,878)
    for x,s in zip(xs,("Private values","AdamW moments","Key sums","Total"),strict=True):
        text(x,164,s,15,NOTE,True,"mm")
    for j,n in enumerate((3,4)):
        y = 207+49*j
        if j:
            p.box(20,y-19,940,y+19,PALE)
        text(28,y,f"{n} private slots",16,INK,True)
        for x,v in zip(xs,budget(n),strict=True):
            text(x,y,f"{v:,}",16,INK,True,"mm")
    saved = (budget(3)[-1]-budget(4)[-1])*4
    text(28,315,f"Footprint of these float32 arrays    ·    {saved:,} fewer bytes after recruitment",18,GOOD,True)
    text(28,363,"Each predictor adds 15,808 private values. Each adjustable slot also needs two moment vectors of that length.",14,NOTE)
    text(28,409,"Before    ·    Breakout, D and E can train. The base handles A and Discs.",16,INK,True)
    text(28,452,"After       ·    D and its copy can train. Breakout and E keep their predictions but lose both moments.",15,INK,True)
    text(28,521,"Each key sum contains 4,096 floats. Totals exclude the shared network, fixed base, live and pending copies,",14,NOTE)
    text(28,550,"clocks, counters, metadata, temporary allocations and experimental records.",14,NOTE)
    return p


def report(d):
    p = Page()
    text = p.text
    t = d.ticks[-1]
    tr = d.trace
    title(p,d,"RESULTS",f"Through tick {t:,}","Does the new slot help without displacing D?")
    xs = np.linspace(271,898,7)
    for x,s in zip(xs,("D","F","Both","D → 2","D → 4","F → 2","F → 4"),strict=True):
        text(x,116,s,14,NOTE,True,"mm")
    rows = [("Prior 6k",d.prior),("New 6k",d.scores[6000,""])]
    if t>6000:
        rows.append(("Final live",d.scores[t,""]))
    rows.append(("Final permanent",d.scores[t,"permanent_"]))
    for i,(label,row) in enumerate(rows):
        y = 151+32*i
        if i==1:
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,label,15,INK,True)
        values = [f"{row['pct'][w]:.2f}%" for w in ("D_conflict","F_conflict","DF")]
        for w in N.RULES:
            a = row["choice"][w]
            values.extend((str(a[1]),str(a[3]) if len(a)==5 else "—"))
        for x,v in zip(xs,values,strict=True):
            text(x,y,v,15,INK,True,"mm")
    text(28,286,"Percentages use conflicts only. Arrows count selections of the parent (2) or copy (4) out of 896 histories per rule.",14,NOTE)
    text(28,325,"Other skills    ·    live opening and final scores (%)",16,INK,True)
    xs = np.linspace(226,903,8)
    for x,s in zip(xs,("A","D","E","A + D","Food","Poison","Paddle","Ball"),strict=True):
        text(x,361,s,14,NOTE,True,"mm")
    for i,(name,k,mode) in enumerate((("Opening",0,""),("Final live",t,""),("Permanent",t,"permanent_"))):
        row = d.scores[k,mode]
        y = 393+31*i
        text(28,y,name,15,INK,True)
        vals = [row["pct"][w] for w in ("A","D","E","joint","Discs","poison")]
        for x,v in zip(xs,(*vals,rate(row,"paddle"),rate(row)),strict=True):
            text(x,y,f"{v:.2f}",15,INK,True,"mm")
    writes = tr.writes[31:]
    kept = int(((tr.status[31:]==B.KEPT)&(writes==3)).sum())
    text(28,507,f"Pure F windows    ·    {int((writes==1).sum()):,} D updates     ·     {int((writes==3).sum()):,} copy updates, {kept:,} confirmed",15,INK,True)
    text(28,558,"The copy took the space of two discarded optimizer histories. Only the parent and the copy can still learn.",15,NOTE)
    return p


def scenes(d):
    yield board(d,0),4*FPS
    for t in range(1,97):
        yield event(d,t),FPS if t==d.trace.when else 1
    yield storage(d),7*FPS
    for t in d.ticks[1:]:
        yield board(d,t),3*FPS if t==6000 else FPS
    yield board(d,d.ticks[-1],0),3*FPS
    yield N.trajectory(d),9*FPS
    yield report(d),10*FPS


def render(out,relative,discs,nearby,arms=("Cede",),ticks=None):
    d = read(out,relative,discs,nearby,arms,ticks)
    save(out,(N.trajectory(d),board(d,d.ticks[-1]),report(d),storage(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs","nearby"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
