"""Task 00362. Follow the last available specialist through a shuffled prelude."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cross_data
from decoy_inputs import LENGTH, PREFIX, TICKS
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from fourth_media import rate
import nearby_inputs
import nearby_media as N
import repack_media as P
from return_media import NEUTRAL
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import title


PHASES = (("Court → shuffle",0,31),("Shuffle only",31,PREFIX),
          ("Shuffle → F",PREFIX,PREFIX+31),("F only",PREFIX+31,LENGTH))


def exposures(t):
    if not 0<=t<=LENGTH:
        raise ValueError("Outside the scored movie")
    return max(0,t-PREFIX)


def counts(trace,a,b):
    """Distinguish consultations from steps and retrospective retention by source."""
    k,w,s = trace.keys[a:b],trace.writes[a:b],trace.status[a:b]
    return tuple(int(mask.sum()) for mask in (k==2,k==4,w==1,w==3,(w==3)&(s==B.KEPT),
                                                (w<3)&(s==B.KEPT)))


def status(trace):
    if trace.when is None:
        return "No new predictor opened."
    phase = "before F arrived" if trace.when<=PREFIX else f"after {exposures(trace.when):,} F frames"
    return f"Slot 4 opened at tick {trace.when:,}, {phase}, by copying slot {trace.parent+1}."


def trace(folder,relative):
    with np.load(folder/"selection.npz") as f, np.load(relative/"Cede"/"training.npz") as prior:
        np.testing.assert_array_equal(f["ticks"],TICKS)
        keys,writes,split,owner = f["chosen"],f["writes"],f["split"],int(f["parent"])
        prefix = prior["chosen"]
        if split.any():
            tr = P.trace(keys,writes,prefix,split,owner)
        else:
            if owner!=-1 or (keys==4).any() or (writes==3).any():
                raise ValueError("Use of unallocated specialist")
            book = B.ledger(np.r_[np.where(prefix==3,4,prefix),writes],4)
            tr = SimpleNamespace(keys=keys,writes=writes,when=None,parent=owner,
                                 status=B.state(book,len(book.writes),len(prefix)))
        tr.routes = {w:f[w+"_route"] for w in N.RULES}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(tr.writes,f["chosen"])
    if len(tr.writes)!=LENGTH:
        raise ValueError("Expected the unpadded recording")
    return tr


def score(root,t,mode):
    return json.loads((root/"Cede"/f"{mode}score_{t}.json").read_text())


def sample(root,weights,w):
    with np.load(root/"forecasts"/f"{fingerprint(weights)}.npz") as f:
        return f[w+"_sample"][1,6]


def read(out,relative,discs,nearby,repack,arms=("Cede",),ticks=TICKS,*,source=None,number=347,label="Shuffle"):
    if tuple(arms)!=("Cede",) or tuple(ticks)!=TICKS:
        raise ValueError("Expected one bank and all seven readings")
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.label,d.ticks = number,label,TICKS
    d.frames = np.load((source or out)/"frames.npy",mmap_mode="r")[:LENGTH+31]
    np.testing.assert_array_equal(d.frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    np.testing.assert_array_equal(d.frames[PREFIX+31:],np.load(nearby/"frames.npy",mmap_mode="r")[31:6031])
    folder = out/"Cede"
    d.tr = trace(folder,relative)
    d.scores = {(t,m):score(out,t,m) for t in TICKS for m in N.MODES}
    d.controls = {"Clean":{(t,m):score(repack,t,m) for t in (500,6000) for m in N.MODES}}
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.samples = {}
    for j,t in enumerate(TICKS):
        private = 3+int(d.tr.when is not None and t>=d.tr.when)
        with np.load(folder/f"{t}.npz") as f:
            vectors = [*f["values"],base]
        if len(vectors)!=private+1:
            raise ValueError("Reader bank disagrees with allocation")
        for w,route in d.tr.routes.items():
            for m in N.MODES:
                np.testing.assert_array_equal(np.bincount(route[j],minlength=private+1),
                                              d.scores[t,m]["Key"]["choice"][w])
            index = int(route[j,384])
            d.samples[t,w] = P.display(index,private),sample(out,vectors[index],w)
            if private==4:
                d.samples[t,w,3] = sample(out,vectors[3],w)
    return d


def event(d,t,detail=None):
    p = Page()
    text = p.text
    tr = d.tr
    title(p,d,"TRAINING",f"Tick {t:,}   ·   {exposures(t):,} F frames","Which examples reach the last slot?")
    for j,offset in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+111*j+(20 if j>=6 else 0)
        k = t+offset
        label,color = ("Court",NOTE) if k<1 else ("Shuffle",BAD) if k<=PREFIX else ("F",GOOD)
        panel(p,x,99,78,d.frames[k+30],color)
        text(x,200,label,14,color,True,"mm")
    text(28,236,"6 of 24 observed frames",15,INK,True)
    text(932,236,"First and last of 8 targets",15,INK,True,"rm")
    text(510,278,"Last 64 decisions    ·    newest on right",14,NOTE,True)
    for j,(label,n,series) in enumerate((("Key",5,tr.keys),("Writer",4,tr.writes))):
        y = 323+j*58
        text(28,y,label,16,INK,True)
        for k in range(n):
            x = 151+k*49
            color = P.HUES[k if j else P.DEST[k]]
            p.box(x-18,y-18,x+18,y+18,color if series[t-1]==k else NEUTRAL)
            text(x,y,str(k+1),15,"white" if series[t-1]==k else NOTE,True,"mm")
        for pos in range(max(0,t-64),t):
            x = 926-(t-1-pos)*8
            k = int(series[pos])
            color = NEUTRAL if k>=n else P.HUES[k if j else P.DEST[k]]
            p.box(x,y-14,x+6,y+14,color)
    opened = tr.when is not None and t>=tr.when
    text(28,443,status(tr) if opened else "Slot 4 is still available.",17,BAD if opened and tr.when<=PREFIX else INK,True)
    text(28,493,detail or "32 successive high-error refusals can open one new slot. The router never sees the labels.",15,NOTE)
    text(28,541,"Key 1 selects the base. Keys 2–5 select slots 1–4. Gray means no proposal or update.",15,INK,True)
    text(28,577,"Court means Breakout. Each shuffled page is independent. Rule F begins on tick 257.",14,NOTE)
    return p


def allocation(d):
    p = Page()
    text = p.text
    tr = d.tr
    title(p,d,"ALLOCATION","256 shuffled frames    ·    6,000 F frames","Does the only open slot survive the shuffle?")
    text(28,107,status(tr),16,BAD if tr.when is not None and tr.when<=PREFIX else INK,True)
    for x,label in ((170,"1"),(384,"Shuffle"),(553,"257"),(716,"F"),(922,"512")):
        text(x,151,label,14,NOTE,True,"mm")
    for j,(name,v) in enumerate((("Proposal",tr.keys),("Update",tr.writes))):
        y = 186+37*j
        text(28,y,name,15,INK,True)
        for i,k in enumerate(v[:512]):
            u = 160+i*1.5
            color = NEUTRAL if k>=(4 if j else 5) else P.HUES[k if j else P.DEST[k]]
            p.box(u,y-12,u+1.5,y+12,color)
    p.box(543,166,545,239,INK)
    text(28,268,"First 512 ticks",14,NOTE,True)
    for j,s in enumerate(("Court","D","E","Slot 4","Base","None")):
        x = 213+122*j
        p.box(x,260,x+16,276,NEUTRAL if j==5 else P.HUES[j])
        text(x+23,268,s,14,NOTE,True)
    xs = np.linspace(290,879,6)
    for x,s in zip(xs,("Propose D","Propose 4","Write D","Write 4","Keep 4","Keep old"),strict=True):
        text(x,323,s,14,NOTE,True,"mm")
    for i,(s,a,b) in enumerate(PHASES):
        y = 360+i*35
        if i%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,s,15,INK,True)
        for x,v in zip(xs,counts(tr,a,b),strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,517,"Keep counts permanent steps by source window. Old covers all three earlier slots. D uses slot 2.",15,INK,True)
    text(28,562,"Each arrow covers 31 windows that straddle a switch. The two single-source rows cover 225 and 5,969 windows.",14,NOTE)
    return p


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"OPEN TEST",f"Tick {t:,}    ·    {exposures(t):,} F frames","Can slot 4 predict the changed letters?")
    text(28,104,"First open board at age 3. Gold marks the three letters with different targets. Both predictions use live weights.",14,NOTE)
    xs = (151,322,500,677,862)
    for x,label in zip(xs,("−7","Last input","Reader +7","Force 4 +7","Answer +7"),strict=True):
        text(x,142,label,15,INK,True,"mm")
    for j,w in enumerate(N.RULES):
        y = 166+180*j
        text(28,y+62,w,24,INK,True)
        earlier,last,target = d.pages[w,3]
        panel(p,xs[0],y,128,earlier)
        N.highlight(p,xs[1],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        slot,img = d.samples[t,w]
        N.highlight(p,xs[2],y,img,d.cells)
        text(xs[2],y+146,"Base" if slot==4 else f"Slot {slot+1}",15,P.HUES[slot],True,"mm")
        if (t,w,3) in d.samples:
            N.highlight(p,xs[3],y,d.samples[t,w,3],d.cells)
        else:
            text(xs[3],y+62,"Unavailable",15,NOTE,True,"mm")
    text(28,543,"Last input → D or F",16,INK,True)
    for x,change in zip((369,591,814),d.changes,strict=True):
        text(x,543,change,17,INK,True,"mm")
    text(28,578,"Force 4 bypasses the visual reader. It is a diagnostic only. The actual reader chooses independently for D and F.",14,NOTE)
    return p


def comparisons(d):
    p = Page()
    text = p.text
    title(p,d,"EQUAL F EXPOSURE","Open predictions at +7    ·    percent","Does the prelude change the ability to learn F?")
    text(28,107,"Clean starts with F. All other runs begin with 256 shuffled frames. Scores compare equal numbers of F frames.",14,NOTE)
    xs = np.linspace(277,887,7)
    for x,label in zip(xs,("D live","F live","Pair live","Pair kept","F force 4","F → D","F → 4"),strict=True):
        text(x,157,label,14,NOTE,True,"mm")
    for i,n in enumerate((500,6000)):
        top = 193+130*i
        text(28,top,f"{n:,} F",15,INK,True)
        for j,(label,table) in enumerate((*d.controls.items(),(d.label,d.scores))):
            y = top+j*35
            if label==d.label:
                p.box(100,y-15,940,y+15,PALE)
            text(108,y,label,15,INK,True)
            t = n if label=="Clean" else n+PREFIX
            row = table[t,""]
            pct = row["Key"]["pct"]
            choice = row["Key"]["choice"]["F"]
            vals = [f"{pct[k]:.2f}" for k in ("D_conflict","F_conflict","DF")]
            vals.append(f"{table[t,'permanent_']['Key']['pct']['DF']:.2f}")
            vals.extend((f"{row['Fourth']['pct']['F_conflict']:.2f}" if len(choice)==5 else "—",
                         str(choice[1]),str(choice[3]) if len(choice)==5 else "—"))
            for x,v in zip(xs,vals,strict=True):
                text(x,y,v,15,INK,x in xs[2:4],"mm")
    text(28,450,"Only the 2,688 conflict cells count. A pair needs both answers right. Kept uses permanent weights only.",14,NOTE)
    text(28,496,"F force 4 scores F alone using slot 4. Arrows count visual selections out of 896 F histories.",15,INK,True)
    text(28,550,"D is the old rule in slot 2. A dash means slot 4 has yet to open at that reading.",14,NOTE)
    return p


def result(d):
    p = Page()
    text = p.text
    title(p,d,"READOUT","Visual selection    ·    percent","How do the scores change through the stream?")
    xs = np.linspace(171,893,8)
    text(28,123,"Tick",14,NOTE,True)
    for x,s in zip(xs,("F frames","D → 2","F → 4","D all","F all","D + F live","D + F kept","F force 4"),strict=True):
        text(x,123,s,14,NOTE,True,"mm")
    for i,t in enumerate(TICKS):
        y = 155+28*i
        if i%2:
            p.box(20,y-13,940,y+13,PALE)
        row = d.scores[t,""]
        c = row["Key"]["choice"]
        pct = row["Key"]["pct"]
        vals = (f"{exposures(t):,}",str(c["D"][1]),str(c["F"][3]) if len(c["F"])==5 else "—",
                *(f"{pct[k]:.2f}" for k in ("D","F","DF")),f"{d.scores[t,'permanent_']['Key']['pct']['DF']:.2f}",
                f"{row['Fourth']['pct']['F']:.2f}" if len(c["F"])==5 else "—")
        text(28,y,f"{t:,}",14,INK,True)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,15,INK,t==LENGTH,"mm")
    text(28,363,"D all, F all and F force 4 cover all cells. D + F uses conflicts only. Arrows count histories out of 896.",14,NOTE)
    for x,s in zip(xs,("A","A + D","D","E","Food","Poison","Paddle","Ball"),strict=True):
        text(x,408,s,14,NOTE,True,"mm")
    for i,(label,t,m) in enumerate((("Opening",0,""),("Final live",LENGTH,""),("Final kept",LENGTH,"permanent_"))):
        row = d.scores[t,m]["Key"]
        vals = (*(row["pct"][k] for k in ("A","joint","D","E","Discs","poison")),rate(row,"paddle"),rate(row))
        text(28,442+31*i,label,14,INK,True)
        for x,v in zip(xs,vals,strict=True):
            text(x,442+31*i,f"{v:.2f}",15,INK,True,"mm")
    text(28,562,"Floors    ·    D + F and A + D ≥60%, D and E ≥80%, food ≥45%, paddle ≥70%. Ball has no floor.",15,INK,True)
    return p


def scenes(d):
    times = sorted({*range(1,67),*range(67,257,4),*range(257,353,2),256,352,LENGTH})
    for t in times:
        yield event(d,t),FPS if t in (d.tr.when,256,288,352,LENGTH) else 1
    yield allocation(d),8*FPS
    for t in (0,256,756,LENGTH):
        yield forecast(d,t),3*FPS
    yield comparisons(d),9*FPS
    yield result(d),8*FPS


def render(out,relative,discs,nearby,repack,arms=("Cede",),ticks=TICKS):
    d = read(out,relative,discs,nearby,repack,arms,ticks)
    save(out,(allocation(d),comparisons(d),result(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs","nearby","repack"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int,default=TICKS)
    render(**vars(parser.parse_args()))
