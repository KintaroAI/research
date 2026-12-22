"""Task 00357. Compare three starting states for the fourth specialist."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fourth_media import rate
from inherit_eval import ARMS, SAVES
import nearby_inputs
import nearby_media as N
from ongoing_media import tick
import repack_media as P
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import title


def crossing(scores,ticks,mode):
    """First observed 60% crossing, without interpolation or a persistence assumption."""
    return next((t for t in ticks if scores[t,mode]["Key"]["pct"]["DF"]>=60),None)


def effects(runs):
    values = [run.scores[250,"permanent_"]["Key"]["pct"]["DF"] for run in runs]
    return values[0]-values[1],values[1]-values[2]


def confirmed(writes):
    """Slot 4 first opens on tick 44 and has no inherited provisional updates of its own."""
    if len(writes)!=6000 or np.any(writes[:43]==3) or writes[43]!=3:
        raise ValueError("Unexpected split clock")
    book = B.ledger(writes,4)
    return {t:int(((B.state(book,t)==B.KEPT)&(writes[:t]==3)).sum()) for t in SAVES}


def arm(out,name,base):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],SAVES)
        np.testing.assert_array_equal(np.flatnonzero(f["split"]),[43])
        routes = {w:f[w+"_route"] for w in N.RULES}
        keys,writes = f["chosen"],f["writes"]
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(writes,f["chosen"])
    scores,samples = {},{}
    for j,t in enumerate(SAVES):
        n = 3 if t==0 else 4
        for mode,stem in zip(N.MODES,("","slow_"),strict=True):
            rows = json.loads((folder/f"{mode}score_{t}.json").read_text())
            scores[t,mode] = rows
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = [*f["values"],base]
            if len(values)!=n+1 or (("ForcedF" in rows)!=(t>=44)):
                raise ValueError("Prediction slots disagree with the split")
            for w,route in routes.items():
                np.testing.assert_array_equal(np.bincount(route[j],minlength=n+1),rows["Key"]["choice"][w])
            index = int(routes["F"][j,384])
            with np.load(out/"forecasts"/f"{fingerprint(values[index])}.npz") as f:
                image = f["F_sample"][1,6]
            samples[t,mode] = P.display(index,n),image
    return SimpleNamespace(name=name,writes=writes,keys=keys,routes=routes,scores=scores,samples=samples)


def read(out,relative,nearby,discs,arms=ARMS,ticks=SAVES):
    if tuple(arms)!=ARMS or tuple(ticks)!=SAVES:
        raise ValueError("Expected all three arms and all ten readings")
    d = N.paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.ticks = 342,SAVES
    d.frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(d.frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    np.testing.assert_array_equal(d.frames[:6031],np.load(nearby/"frames.npy",mmap_mode="r")[:6031])
    state,_ = original(discs,960000)
    with np.load(out/"Full"/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.runs = [arm(out,name,base) for name in arms]
    first = d.runs[0]
    d.kept = confirmed(first.writes)
    for r in d.runs[1:]:
        for field in ("keys","writes"):
            np.testing.assert_array_equal(getattr(r,field),getattr(first,field))
        for w in N.RULES:
            np.testing.assert_array_equal(r.routes[w],first.routes[w])
    return d


def forecast(d,t):
    p = Page()
    text = p.text
    title(p,d,"F AT +7",f"Tick {t:,}    ·    {d.kept[t]:,} F updates confirmed","Does the starting state change the answer?")
    text(28,107,"First open F board at age 3. Gold outlines the three letters with different targets under D and F.",15,NOTE)
    xs = (199,363,527,691,855)
    for x,label in zip(xs,("Last input",*ARMS,"Answer +7"),strict=True):
        text(x,151,label,15,INK,True,"mm")
    _,last,target = d.pages["F",3]
    for i,mode in enumerate(N.MODES):
        y = 174+i*179
        text(23,y+59,"Permanent" if i else "Live",15,INK,True)
        N.highlight(p,xs[0],y,last,d.cells)
        N.highlight(p,xs[-1],y,target,d.cells)
        for x,r in zip(xs[1:-1],d.runs,strict=True):
            slot,image = r.samples[t,mode]
            N.highlight(p,x,y,image,d.cells)
            guess,_ = decode(image[None,None],d.cells[None,None])
            hits = int((guess[0,0]==d.answers["F",3][d.cells]).sum())
            name = "Fixed base" if slot==4 else f"Slot {slot+1}"
            text(x,y+148,f"{name}    ·    {hits}/3",14,P.HUES[slot],True,"mm")
    text(28,548,"Full inherits D’s values and optimizer. Values inherits only D’s values. Base starts at the reference values.",15,INK,True)
    text(28,580,"All three use identical routing. Live includes provisional learning. Permanent uses confirmed updates only.",14,NOTE)
    return p


def trajectory(d):
    p = Page()
    text = p.text
    title(p,d,"LEARNING SPEED","Paired D + F    ·    percent","How quickly can a new specialist separate D from F?")
    text(28,104,"Both predictions must be right on the same conflicting cell. The denominator is 2,688 across 896 paired histories.",14,NOTE)
    xs = np.linspace(139,899,8)
    for x,label in ((xs[1],"Live"),(xs[4],"Permanent"),((xs[6]+xs[7])/2,"Shared schedule")):
        text(x,144,label,16,INK,True,"mm")
    text(28,177,"Tick",14,NOTE,True)
    for x,label in zip(xs,(*ARMS,*ARMS,"Kept","F → 4"),strict=True):
        text(x,177,label,14,NOTE,True,"mm")
    for j,t in enumerate(d.ticks):
        y = 209+28*j
        if j%2 or t==250:
            p.box(20,y-13,940,y+13,"#d6eee9" if t==250 else PALE)
        text(28,y,tick(t),14,INK,True)
        for x,v in zip(xs[:6],(r.scores[t,m]["Key"]["pct"]["DF"] for m in N.MODES for r in d.runs),strict=True):
            text(x,y,f"{v:.2f}",15,GOOD if v>=60 else INK,t==250,"mm")
        text(xs[6],y,f"{d.kept[t]:,}",15,INK,True,"mm")
        text(xs[7],y,str((d.runs[0].routes["F"][j]==3).sum()) if t else "—",15,INK,True,"mm")
    text(28,503,"First ≥60%",14,NOTE,True)
    for x,v in zip(xs[:6],(crossing(r.scores,d.ticks,m) for m in N.MODES for r in d.runs),strict=True):
        text(x,503,"—" if v is None else tick(v),15,INK,True,"mm")
    text(28,542,"Kept counts confirmed F updates. F → 4 counts visual reads of slot 4 out of 896. Tick 44 includes the first update.",14,NOTE)
    text(28,576,"Green numbers meet the target. The crossing row reports the first measured tick. The shaded row tests early effects.",14,NOTE)
    return p


def contrasts(d):
    p = Page()
    text = p.text
    title(p,d,"STARTING STATE","Permanent weights   ·   percent","Which part of D helps on the new rule?")
    text(28,106,"Full copies D and its AdamW history. Values copies D and resets AdamW. Base resets AdamW on reference values.",14,NOTE)
    xs = np.linspace(263,882,5)
    text(28,149,"Tick",14,NOTE,True)
    text(106,149,"Arm",14,NOTE,True)
    for x,s in zip(xs,("F common","F conflict","D + F","Force 4 pair","F → 4"),strict=True):
        text(x,149,s,14,NOTE,True,"mm")
    for j,t in enumerate((44,100,150,250)):
        top = 178+j*76
        if j%2:
            p.box(20,top-11,940,top+60,PALE)
        text(28,top+24,str(t),14,INK,True)
        for i,r in enumerate(d.runs):
            y = top+i*24
            text(106,y,r.name,14,INK,True)
            rows = r.scores[t,"permanent_"]
            pct = rows["Key"]["pct"]
            vals = (pct["F_common"],pct["F_conflict"],pct["DF"],rows["ForcedF"]["pct"]["DF"])
            for x,v in zip(xs[:4],vals,strict=True):
                text(x,y,f"{v:.2f}",15,INK,x==xs[2],"mm")
            text(xs[-1],y,f"{rows['Key']['choice']['F'][3]}/896",14,NOTE,True,"mm")
    opt,values = effects(d.runs)
    text(28,489,f"Paired differences at tick 250    ·    Full − Values   {opt:+.2f} points     ·     Values − Base   {values:+.2f} points",15,INK,True)
    text(28,529,"A gap of at least five points in either direction counts as material. History includes both moments and the clock.",14,NOTE)
    text(28,568,"Force 4 sends every F query to the new slot while keeping D’s normal reader. F → 4 counts actual slot 4 reads.",14,NOTE)
    return p


def outcome(d):
    p = Page()
    text = p.text
    title(p,d,"FINAL TEST","Tick 6,000   ·   percent","Are the early differences still visible?")
    text(28,106,"D conflict and F conflict cover three changed successors per board. F common covers the other 13.",15,NOTE)
    xs = np.linspace(246,902,6)
    for j,labels in enumerate((("D conflict","F conflict","F common","D + F","F all","D all"),
                               ("A + D","E","Food","Poison","Paddle","Ball"))):
        y0 = 143+j*217
        for x,s in zip(xs,labels,strict=True):
            text(x,y0,s,14,NOTE,True,"mm")
        for i,r in enumerate(d.runs):
            for k,m in enumerate(N.MODES):
                y = y0+30+58*i+26*k
                if i==1:
                    p.box(20,y-14,940,y+14,PALE)
                text(28,y,r.name+(" permanent" if m else " live"),14,INK,True)
                row = r.scores[6000,m]["Key"]
                pct = row["pct"]
                vals = ((pct["D_conflict"],pct["F_conflict"],pct["F_common"],pct["DF"],pct["F"],pct["D"])
                        if j==0 else (pct["joint"],pct["E"],pct["Discs"],pct["poison"],rate(row,"paddle"),rate(row)))
                for x,v in zip(xs,vals,strict=True):
                    text(x,y,f"{v:.2f}",15,INK,False,"mm")
    text(28,566,"Retention needs A + D ≥60%, D and E ≥80%, food ≥45%, paddle ≥70% and at most two points lost on D conflicts.",14,NOTE)
    return p


def opening(d):
    p = Page()
    text = p.text
    title(p,d,"RECRUITMENT","Tick 44 of F","What should slot 4 inherit from slot 2?")
    for j,i in enumerate((43,48,52,57,61,66,67,74)):
        panel(p,78+111*j+(20 if j>=6 else 0),109,78,d.frames[i],NOTE if j<6 else GOOD)
    text(28,220,"6 of 24 observed frames",15,NOTE,True)
    text(932,220,"First and last of 8 targets",15,NOTE,True,"rm")
    for x,label in zip((440,677,859),("Starting values","Moments","Clock"),strict=True):
        text(x,280,label,15,NOTE,True,"mm")
    for i,name in enumerate(ARMS):
        y = 325+i*51
        if i==1:
            p.box(20,y-20,940,y+20,PALE)
        text(28,y,name,17,INK,True)
        text(440,y,"D specialist" if i<2 else "Frozen reference",16,INK,True,"mm")
        for x in (677,859):
            text(x,y,"D specialist" if i==0 else "Zero",16,INK,True,"mm")
    text(28,498,"All three runs start on the same completed example after 32 rejected requests. D stays in slot 2.",16,INK,True)
    text(28,550,"The first 32 updates become permanent only after 32 more. The reader can use live values immediately.",15,NOTE)
    return p


def scenes(d):
    yield forecast(d,0),2*FPS
    yield opening(d),6*FPS
    for t in d.ticks[1:]:
        yield forecast(d,t),2*FPS
    yield trajectory(d),9*FPS
    yield contrasts(d),10*FPS
    yield outcome(d),8*FPS


def render(out,relative,nearby,discs,arms=ARMS,ticks=SAVES):
    d = read(out,relative,nearby,discs,arms,ticks)
    save(out,(trajectory(d),contrasts(d),outcome(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","nearby","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int,default=SAVES)
    render(**vars(parser.parse_args()))
