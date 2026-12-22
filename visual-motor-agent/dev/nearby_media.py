"""Task 00354. Show the three successors that distinguish F from D."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
import cede_media as C
from circuit_media import SLOT
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fourth_media import rate
import nearby_inputs
from ongoing_media import tick
import return_media as R
from shift_data import LETTERS
from shift_scores import GLYPHS
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from veto_media import COLORS, REFUSED, title


RULES = ("D","F")
MODES = ("","permanent_")
AGES = (0,3)
AMBER = "#ffc04e"


def paired(old,new):
    """Verify the common ending and score mask before drawing the first matched board."""
    last = old["history"][:,:,-1]
    np.testing.assert_array_equal(new["history"][:,:,-1],last)
    conflict = old["future"][:,:,6]!=new["future"][:,:,6]
    if conflict.shape!=(7,128,16) or not (conflict.sum(2)==3).all():
        raise ValueError("Expected three disagreements on every board")
    pages,answers = {},{}
    for w,example in zip(RULES,(old,new),strict=True):
        for a in AGES:
            right = example["future"][a,0,6]
            pages[w,a] = cross_data.render(np.vstack((example["history"][a,0,[-8,-1]],right)))
            answers[w,a] = GLYPHS[right]
    cells = np.flatnonzero(conflict[0,0])
    changes = []
    for i in cells:
        letters = [LETTERS[x] for x in (last[0,0,i],old["future"][0,0,6,i],new["future"][0,0,6,i])]
        changes.append(f"{letters[0]} → {letters[1]} or {letters[2]}")
    return SimpleNamespace(pages=pages,answers=answers,cells=cells,changes=changes)


def accounting(chosen,writes,prefix,sums):
    """Switching between two boards of F does not change the underlying world."""
    if (writes.shape!=chosen.shape or writes.ndim!=1 or len(writes)<=31 or
            not ((chosen<4)|(chosen==REFUSED)).all() or
            not ((writes==3)|(writes==np.r_[SLOT,3][np.minimum(chosen,4)])).all()):
        raise ValueError("Unexpected update sequence")
    key = sums[:,2].astype(np.float64)
    norm = np.linalg.norm(key,axis=1)
    if not (norm>0).all():
        raise ValueError("Missing D key")
    cosine = (key@key[0])/(norm*norm[0])
    book = B.ledger(np.r_[prefix,writes],3)
    status = B.state(book,len(book.writes))
    inherited = int(((status[:len(prefix)]==B.KEPT)&(book.kept[:len(prefix)]>len(prefix))).sum())
    return SimpleNamespace(keys=chosen,writes=writes,cosine=cosine,
                           status=status[len(prefix):],inherited=inherited)


def read(out,relative,discs,arms=("Cede",),ticks=None):
    if tuple(arms)!=("Cede",):
        raise ValueError("One Cede bank is required")
    folder = out/"Cede"
    with np.load(folder/"selection.npz") as f, np.load(relative/"Cede"/"training.npz") as prior:
        if ticks is None:
            ticks = f["ticks"].tolist()
        if tuple(ticks) not in (C.SHORT,C.SAVES) or f["cede"].any() or not (f["mapping"]==SLOT).all():
            raise ValueError("Unexpected checkpoints or key mapping")
        np.testing.assert_array_equal(ticks,f["ticks"])
        trace = accounting(f["chosen"],f["writes"],prior["chosen"],f["sums"])
        routes = {w:f[w+"_route"] for w in RULES}
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(trace.writes,f["chosen"])
    d = paired(cross_data.exam("D"),nearby_inputs.exam())
    d.number,d.trace,d.ticks = 339,trace,ticks
    d.frames = np.load(out/"frames.npy",mmap_mode="r")
    np.testing.assert_array_equal(d.frames[:31],np.load(relative/"frames.npy",mmap_mode="r")[-31:])
    state,_ = original(discs,960000)
    with np.load(folder/"0.npz") as f:
        base = state["weights"].numpy()[f["indices"]]
    d.scores,d.samples = {},{}
    for j,t in enumerate(ticks):
        for mode,stem in zip(MODES,("","slow_"),strict=True):
            row = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            d.scores[t,mode] = row
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = [*f["values"],base]
            for world,route in routes.items():
                np.testing.assert_array_equal(np.bincount(route[j],minlength=4),row["choice"][world])
                for sample,a in enumerate(AGES):
                    slot = int(route[j,a*128])
                    path = out/"forecasts"/f"{fingerprint(values[slot])}.npz"
                    with np.load(path) as f:
                        image = f[world+"_sample"][sample,6]
                    guess,_ = decode(image[None,None],d.cells[None,None])
                    hits = int((guess[0,0]==d.answers[world,a][d.cells]).sum())
                    d.samples[t,mode,world,a] = slot,image,hits
    return d


def highlight(p,x,y,image,cells):
    size = 128
    panel(p,x,y,size,image)
    for i in cells:
        col,row = int(i%4),int(i//4)
        u,v = 2*(x-size//2+32*col),2*(y+32*row)
        p.draw.rectangle((u,v,u+63,v+63),outline=AMBER,width=4)


def board(d,t,age=3):
    p = Page()
    text = p.text
    title(p,d,"MATCHED BOARDS",f"Tick {t:,} of F","Can the same reader answer both histories?")
    text(28,104,f"First open board at age {age}. Gold marks the three conflicting cells. Scores under the predictions count these cells only.",14,NOTE)
    xs = (151,322,500,677,862)
    for x,label in zip(xs,("−7","Last input","Live +7","Permanent +7","Answer +7"),strict=True):
        text(x,140,label,15,INK,True,"mm")
    for j,w in enumerate(RULES):
        y = 166+181*j
        text(28,y+62,w,24,INK,True)
        earlier,last,target = d.pages[w,age]
        panel(p,xs[0],y,128,earlier)
        highlight(p,xs[1],y,last,d.cells)
        highlight(p,xs[-1],y,target,d.cells)
        for x,mode in zip(xs[2:4],MODES,strict=True):
            slot,img,hits = d.samples[t,mode,w,age]
            highlight(p,x,y,img,d.cells)
            text(x,y+148,f"{C.location(slot)}    ·    {hits}/3",15,COLORS[slot],True,"mm")
    text(28,549,"Last input → D or F",16,INK,True)
    for x,change in zip((369,591,814),d.changes,strict=True):
        text(x,549,change,17,INK,True,"mm")
    text(28,580,"The other 13 targets agree. Permanent predictions use the same visual lookup with only the confirmed weights.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    i = t-1
    title(p,d,"UPDATE DECISIONS",f"Tick {t:,} of F","Does F get into a specialist trained on another rule?")
    for j,delta in enumerate((-31,-26,-22,-17,-13,-8,-7,0)):
        x = 78+j*111+(20 if j>=6 else 0)
        prior = i+delta<0
        panel(p,x,99,78,d.frames[i+delta+31],NOTE if prior else GOOD)
        text(x,199,"Breakout" if prior else "F",14,NOTE if prior else GOOD,True,"mm")
    text(28,235,"6 snapshots of 24 observed frames",15,INK,True)
    text(932,235,"First and last of 8 targets",15,INK,True,"rm")
    text(500,285,"Most recent 64 decisions",15,NOTE,True)
    for y,label,n,series in ((334,"Key",4,d.trace.keys),(390,"Update",3,d.trace.writes)):
        text(28,y,label,17,INK,True)
        for k in range(n):
            x = 159+k*44
            color = COLORS[SLOT[k] if n==4 else k]
            p.box(x-16,y-16,x+16,y+16,color if k==series[i] else R.NEUTRAL)
            text(x,y,str(k+1),15,"white" if k==series[i] else NOTE,True,"mm")
        for j in range(max(0,t-64),t):
            x = 927-(i-j)*8
            k = series[j]
            active = k<n
            color = COLORS[SLOT[k] if n==4 else k] if active else R.NEUTRAL
            p.box(x,y-15,x+6,y+15,color)
    text(28,464,"Key 1 selects the fixed base. Keys 2, 3 and 4 correspond to Breakout, D and E in slots 1, 2 and 3.",15,NOTE)
    count = int((d.trace.writes[31:t]==1).sum())
    text(28,517,f"Pure F updates in D’s slot so far    {count:,}",17,INK,True)
    text(28,568,"Gray means no selection or no update. A private writer needs 32 consecutive proposals. Labels are for display only.",14,NOTE)
    return p


def trajectory(d):
    p = Page()
    text = p.text
    title(p,d,"CONFLICT CELLS","Open histories   ·   percent","Are D and F both right exactly where they disagree?")
    text(28,105,"Three of 16 successors differ. Both requires two correct predictions on the same cell under the two histories.",15,NOTE)
    xs = np.linspace(135,897,9)
    for x,s in ((xs[1],"Live    ·    2,688 conflicts"),(xs[4],"Permanent    ·    2,688 conflicts"),(xs[7],"Live    ·    wider scores")):
        text(x,143,s,14,NOTE,True,"mm")
    text(28,178,"Tick",14,NOTE,True)
    for x,label in zip(xs,("D","F","Both","D","F","Both","D same","D all","F all"),strict=True):
        text(x,178,label,14,NOTE,True,"mm")
    for j,t in enumerate(d.ticks):
        y = 208+j*(25 if len(d.ticks)>4 else 55)
        if j%2:
            p.box(20,y-12,940,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        vals = [d.scores[t,m]["pct"][w] for m in MODES for w in ("D_conflict","F_conflict","DF")]
        vals.extend(d.scores[t,""]["pct"][w] for w in ("D_common","D","F"))
        for i,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:.2f}",15,COLORS[1] if i in (2,5) else INK,i in (2,5),"mm")
    t = d.ticks[-1]
    hits = [d.scores[t,m]["DF"] for m in MODES]
    text(28,525,f"Both right at {t:,} ticks    ·    live {hits[0]:,} of 2,688     ·    permanent {hits[1]:,} of 2,688     ·    late target ≥60%",15,INK,True)
    text(28,573,"D same covers 11,648 common cells. D all and F all cover 14,336 each. All predictions use the visual reader.",14,NOTE)
    return p


def report(d):
    p = Page()
    text = p.text
    t = d.ticks[-1]
    tr = d.trace
    title(p,d,"ROUTING AND RETENTION",f"Through tick {t:,}","Which slot learns F and which one reads it?")
    text(28,107,"Assignments from tick 32 onward. These windows contain only F, including changes between F boards.",15,NOTE)
    slots = ("Breakout slot 1","D slot 2","E slot 3","Fixed base","Refused")
    for x,label in zip((302,452,591,736,879),("Proposed","Writes","Kept","Reads D","Reads F"),strict=True):
        text(x,145,label,14,NOTE,True,"mm")
    last = d.scores[t,""]
    for k,label in enumerate(slots):
        y = 177+k*30
        if k==1:
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,label,15,INK,True)
        proposed = np.flatnonzero(SLOT==k)[0] if k<4 else REFUSED
        write = tr.writes[31:]==k
        vals = [(tr.keys[31:]==proposed).sum(),write.sum() if k<3 else None,
                (write&(tr.status[31:]==B.KEPT)).sum() if k<3 else None]
        vals.extend(last["choice"][w][k] if k<4 else None for w in RULES)
        for x,v in zip((302,452,591,736,879),vals,strict=True):
            text(x,y,"—" if v is None else f"{v:,}",15,INK,True,"mm")
    text(28,338,f"Reads use all 896 open histories per rule. Final D key cosine against its starting direction    {tr.cosine[-1]:.8f}",15,NOTE)
    xs = np.linspace(226,903,8)
    for x,label in zip(xs,("A","D","E","A + D","Food","Poison","Paddle","Ball"),strict=True):
        text(x,396,label,14,NOTE,True,"mm")
    for j,(name,row) in enumerate((("Opening live",d.scores[0,""]),("Final live",last),("Permanent",d.scores[t,"permanent_"]))):
        y = 427+32*j
        text(28,y,name,15,INK,True)
        vals = [row["pct"][w] for w in ("A","D","E","joint","Discs","poison")]
        for x,v in zip(xs,(*vals,rate(row,"paddle"),rate(row)),strict=True):
            text(x,y,f"{v:.2f}",15,INK,True,"mm")
    within = np.arange(t)%500>=31
    kept = int(((tr.status==B.KEPT)&within).sum())
    mixed = int((tr.writes[:31]<3).sum())
    mixed_kept = int((tr.status[:31]==B.KEPT).sum())
    text(28,541,f"Confirmed updates    ·    within a single F board {kept:,}    ·    from earlier Breakout examples {tr.inherited:,}",15,NOTE)
    text(28,575,f"The first 31 windows mix Breakout and F. Their {mixed} updates contributed {mixed_kept} new permanent examples.",14,NOTE)
    return p


def moments(d):
    times = set(range(1,97))
    for mask in (d.trace.keys==2,d.trace.writes<3,d.trace.status==B.KEPT):
        indices = np.flatnonzero(mask[31:])
        if len(indices):
            t = int(indices[0])+32
            times.update(range(max(1,t-8),min(d.ticks[-1],t+8)+1))
    return sorted(times)


def scenes(d):
    yield board(d,0),5*FPS
    accepted = np.flatnonzero(d.trace.keys[31:]==2)
    first = int(accepted[0])+32 if len(accepted) else None
    for t in moments(d):
        yield event(d,t),FPS if t==first else 1
    for t in d.ticks[1:]:
        yield board(d,t),FPS if t!=6000 else 3*FPS
    yield board(d,d.ticks[-1],0),4*FPS
    yield trajectory(d),10*FPS
    yield report(d),9*FPS


def render(out,relative,discs,arms=("Cede",),ticks=None):
    d = read(out,relative,discs,arms,ticks)
    save(out,(trajectory(d),board(d,d.ticks[-1]),report(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","relative","discs"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=["Cede"])
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
