"""Task 00378. Compare learning G and retaining D/F on matched visual histories."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from folio_eval import decode
from fourth_media import rate
import nearby_inputs
import seventh_inputs as G
from shift_scores import GLYPHS
from suffix_media import panel
from synapse_eval import fingerprint
from synapse_media import save
from trace_train import original
from vectors_train import PRIVATE
from veto_media import title

RULES = ("D","F","G")
MODES = ("","permanent_")
AGES = (0,3)
COLORS = ("#415e9a","#007363")
OLD,NEW = "#ffc04e","#54e6da"
NAMES = ("Court","D","E","F","G","Base")


def matched(examples):
    """Locate two disjoint three-cell changes before reading any predictions."""
    end = examples["D"]["history"][:,:,-1]
    truth = {}
    for w in RULES:
        np.testing.assert_array_equal(examples[w]["history"][:,:,-1],end)
        truth[w] = examples[w]["future"][:,:,6]
    old,new = (truth[w]!=truth["D"] for w in ("F","G"))
    if old.shape!=(7,128,16) or (old&new).any() or any((m.sum(-1)!=3).any() for m in (old,new)):
        raise ValueError("Expected disjoint changes to three successors each")
    pages,cells,answers = {},{},{}
    for age in AGES:
        cells[age] = tuple(np.flatnonzero(m[age,0]) for m in (old,new))
        for w in RULES:
            x = examples[w]["history"][age,0]
            pages[w,age] = cross_data.render(np.stack((x[-8],x[-1],truth[w][age,0])))
            answers[w,age] = GLYPHS[truth[w][age,0]]
    return SimpleNamespace(pages=pages,cells=cells,answers=answers)


def route_indices(raw,n):
    """The archive always uses 5 for base, even before the fifth specialist exists."""
    if n not in (4,5) or not np.isin(raw,[*range(n),5]).all():
        raise ValueError("A query selected a missing private vector")
    return np.where(raw==5,n,raw)


def first_confirmed(writes,slot=4):
    """Count only runs for a new writer with no inherited partial block."""
    t = np.arange(1,len(writes)+1)
    streak = t-np.maximum.accumulate(np.where(writes==slot,0,t))
    hit = t[streak==64]
    return int(hit[0]) if len(hit) else None


def arm(out,name,base,d):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["ticks"],G.TICKS)
        events = np.flatnonzero(f["split"])
        parent = int(f["parent"])
        keys,writes = f["chosen"],f["writes"]
        reads = {w:f[w+"_route"] for w in RULES}
    when = int(events[0])+1 if len(events) else None
    if len(events)>1 or len(writes)!=G.LENGTH or (when and parent not in range(4)):
        raise ValueError("Unexpected recruitment trace")
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(writes,f["chosen"])
    rows,samples = {},{}
    for j,t in enumerate(G.TICKS):
        n = 4+int(when is not None and t>=when)
        for mode,stem in zip(MODES,("","slow_"),strict=True):
            q = rows[t,mode] = json.loads((folder/f"{mode}score_{t}.json").read_text())["Key"]
            with np.load(folder/f"{stem}{t}.npz") as f:
                values = f["values"]
                if values.shape!=(n,PRIVATE):
                    raise ValueError("Unexpected number of private values")
                names = [fingerprint(v) for v in (*values,base[f["indices"]])]
            for w in RULES:
                ids = route_indices(reads[w][j],n)
                np.testing.assert_array_equal(np.bincount(ids,minlength=n+1),q["choice"][w])
                for i,age in enumerate(AGES):
                    k = int(ids[age*128])
                    with np.load(out/"forecasts"/f"{names[k]}.npz") as f:
                        image = f[w+"_sample"][i,6]
                    cells = np.concatenate(d.cells[age])
                    guesses = decode(image[None,None],cells[None,None])[0]
                    hits = int((guesses[0,0]==d.answers[w,age][cells]).sum())
                    samples[t,mode,w,age] = NAMES[int(reads[w][j,age*128])],image,hits
    return SimpleNamespace(name=name,when=when,parent=parent,keys=keys,writes=writes,rows=rows,
                           samples=samples,confirmed=first_confirmed(writes))


def read(out,discs,vision):
    info = json.loads((vision/"vision.json").read_text())
    if (info["model"]["size"],info["cell"])!=(64,16):
        raise ValueError("Board overlay expects a 4 by 4 grid of 16-pixel cells")
    d = matched(dict(D=cross_data.exam("D"),F=nearby_inputs.exam(),G=G.exam()))
    state,_ = original(discs,960000)
    d.runs = [arm(out,name,state["weights"].numpy(),d) for name in G.ARMS]
    d.frames = np.load(out/"frames.npy",mmap_mode="r")[:31+G.LENGTH]
    d.number = 363
    return d


def marked(p,x,y,img,cells):
    panel(p,x,y,112,img)
    for positions,color in zip(cells,(OLD,NEW),strict=True):
        for k in positions:
            u,v = 2*(x-56+28*int(k%4)),2*(y+28*int(k//4))
            p.draw.rectangle((u+1,v+1,u+54,v+54),outline=color,width=4)


def board(d,t,mode="",age=3):
    p = Page()
    text = p.text
    kind = "Committed" if mode else "Live"
    title(p,d,"MATCHED BOARDS",f"{kind}    ·    tick {t:,}","Can the same last board lead to three different forecasts?")
    text(28,105,f"First open board, age {age}. Gold marks where F differs from D. Turquoise marks where G differs from D.",14,NOTE)
    xs = (143,322,499,675,854)
    for x,h in zip(xs,("7 ticks earlier","Last input","Full +7","Trade +7","Answer +7"),strict=True):
        text(x,140,h,15,NOTE,True,"mm")
    for i,w in enumerate(RULES):
        y = 161+i*137
        text(29,y+53,w,22,INK,True)
        prior,last,target = d.pages[w,age]
        panel(p,xs[0],y,112,prior)
        panel(p,xs[1],y,112,last)
        marked(p,xs[-1],y,target,d.cells[age])
        for j,r in enumerate(d.runs):
            slot,img,hits = r.samples[t,mode,w,age]
            x = xs[j+2]
            marked(p,x,y,img,d.cells[age])
            text(x,y+125,f"{slot}    ·    {hits} / 6",13,COLORS[j],True,"mm")
    text(28,586,"Labels name the selected predictor and correct marked cells for this example. Pair scores require both answers.",13,NOTE)
    return p


def trajectory(d):
    p = Page()
    text = p.text
    a,b = d.runs
    title(p,d,"SEVENTH WORLD","One stream    ·    seed 378","Can a fifth private vector keep the letter rules separate?")
    text(28,108,"Full keeps four vectors. Trade may exchange a saved optimizer history for one more vector. Both see only G.",14,NOTE)
    pairs = (("DG","D + G    ·    new"),("FG","F + G    ·    new"),("DF","D + F    ·    old"))
    xs = np.linspace(172,889,6)
    for i,(_,s) in enumerate(pairs):
        text((xs[2*i]+xs[2*i+1])/2,157,s,16,INK,True,"mm")
    text(28,190,"Tick",14,NOTE,True)
    for j,x in enumerate(xs):
        text(x,190,G.ARMS[j%2],14,COLORS[j%2],True,"mm")
    for i,t in enumerate(G.TICKS):
        y = 225+33*i
        if i%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,f"{t:,}",15,INK,True)
        for j,x in enumerate(xs):
            v = d.runs[j%2].rows[t,""]["pct"][pairs[j//2][0]]
            text(x,y,f"{v:.2f}",15,COLORS[j%2],True,"mm")
    delta = [b.rows[G.LENGTH,m]["pct"]["DG"]-a.rows[G.LENGTH,m]["pct"]["DG"] for m in MODES]
    text(28,468,f"Final D + G change    ·    live {delta[0]:+.2f} points    ·    committed {delta[1]:+.2f} points    ·    target +10",16,INK,True)
    text(28,518,"Table shows live percentages. A pair scores only when both rules are correct on the same disputed cell.",14,NOTE)
    text(28,560,"D differs from G on 2,688 cells and from F on another 2,688. F and G differ on the union of 5,376 cells.",14,NOTE)
    return p


def retention(d):
    p = Page()
    text = p.text
    title(p,d,"RETENTION","Open tests    ·    percent except hits","Which skills survive when the old worlds are absent?")
    text(28,106,"Each minimum covers ticks 3k, 4k, 5k and 6k. Live includes provisional updates. Kept uses confirmed weights.",14,NOTE)
    columns = ("DG","FG","DF","joint","G","D","E","Discs","paddle")
    limits = (60,60,60,60,80,80,80,45,70)
    xs = np.linspace(241,894,9)
    text(28,151,"Late minimum",15,INK,True)
    for x,label in zip(xs,("D+G","F+G","D+F","A+D","G","D","E","Food","Paddle"),strict=True):
        text(x,151,label,14,NOTE,True,"mm")
    for x,limit in zip(xs,limits,strict=True):
        text(x,183,f"≥{limit}",13,NOTE,False,"mm")
    final = []
    for i,r in enumerate(d.runs):
        for j,m in enumerate(MODES):
            y = 219+34*(2*i+j)
            label = r.name+(" kept" if m else " live")
            text(28,y,label,15,COLORS[i],True)
            qs = [r.rows[t,m] for t in G.TICKS if t>=3000]
            for x,k,limit in zip(xs,columns,limits,strict=True):
                v = min(rate(q,k) if k=="paddle" else q["pct"][k] for q in qs)
                text(x,y,f"{v:.2f}",14,BAD if v<limit else INK,v<limit,"mm")
            q = qs[-1]
            final.append((label,q))
    text(28,375,"At 6,000",15,INK,True)
    ys = np.linspace(235,880,7)
    for x,h in zip(ys,("G","D+G","F+G","All three","Poison","Paddle","Ball hits"),strict=True):
        text(x,375,h,14,NOTE,True,"mm")
    for j,(label,q) in enumerate(final):
        y = 411+34*j
        text(28,y,label,15,COLORS[j//2],True)
        vals = [q["pct"][k] for k in ("G","DG","FG","DFG","poison")]+[rate(q,"paddle")]
        for x,v in zip(ys[:-1],vals,strict=True):
            text(x,y,f"{v:.2f}",14,INK,True,"mm")
        text(ys[-1],y,str(q["ball"]["hits"]),14,INK,True,"mm")
    text(28,566,"All three requires correct D, F and G answers on the 5,376 contested cells. Ball counts hits out of 1,005.",14,NOTE)
    return p


def event(d,t):
    p = Page()
    text = p.text
    title(p,d,"TRAINING","Tick "+f"{t:,}","Which private vector receives the update?")
    text(28,107,"Eight samples from the latest completed 32-frame window. The reader can still forecast when no writer is active.",14,NOTE)
    for j,k in enumerate((0,4,9,13,18,23,24,31)):
        x = 80+114*j
        i = t-1+k
        panel(p,x,145,82,d.frames[i],NOTE if i<31 else GOOD)
        text(x,254,"F" if i<31 else "G",14,NOTE,True,"mm")
    for x,label in ((236,"Selected key"),(491,"Active writer"),(728,"G steps"),(874,"Refused")):
        text(x,303,label,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 352+62*i
        text(28,y,r.name,16,COLORS[i],True)
        k = int(r.keys[t-1])
        text(236,y,"None" if k==255 else NAMES[k-1],15,INK,True,"mm")
        for a in range(5):
            u = 491+(a-2)*47
            on = r.writes[t-1]==a
            p.box(u-20,y-19,u+20,y+19,COLORS[i] if on else PALE)
            s = "—" if a==4 and (not r.when or t<r.when) else ("B","D","E","F","G")[a]
            text(u,y,s,15,"white" if on else NOTE,True,"mm")
        text(728,y,f"{(r.writes[:t]==4).sum():,}",15,INK,True,"mm")
        text(874,y,f"{(r.keys[:t]==255).sum():,}",15,INK,True,"mm")
    r = d.runs[1]
    message = "Trade can copy a confirmed specialist after 32 matching requests. A dash marks the unavailable fifth slot."
    if r.when and t>=r.when:
        message = f"Trade copied {NAMES[r.parent]} at tick {r.when:,} and reduced the saved optimizer histories from two to one."
    if r.confirmed and t>=r.confirmed:
        message = f"Trade first confirmed a block of 32 G updates at tick {r.confirmed:,}."
    text(28,491,message,15,INK,True)
    text(28,554,"B means Breakout. Gray squares are idle. Counts in the G column track steps in the new slot.",14,NOTE)
    return p


def capacity(n):
    """Bytes for private values, saved moments, routing keys and two guard sums."""
    if n not in (4,5):
        raise ValueError("Unsupported slot count")
    return 4*((n+2*(6-n))*PRIVATE+(n+3)*4096)


def activity(d):
    p = Page()
    text = p.text
    title(p,d,"CAPACITY","6,000 ticks    ·    12 boards","What fits after one optimizer history is removed?")
    text(28,105,"Each row spans the whole run. Dark bars are actual G updates. Lighter bars show selections waiting to write.",14,NOTE)
    for i,r in enumerate(d.runs):
        y = 162+68*i
        text(28,y,r.name,16,COLORS[i],True)
        # Draw contiguous intervals, so thinning for display never creates artificial switches.
        active = np.where(r.writes==4,2,np.where(r.keys==5,1,0))
        edges = np.r_[0,np.flatnonzero(np.diff(active))+1,G.LENGTH]
        for a,b in zip(edges[:-1],edges[1:],strict=True):
            color = (PALE,"#98c6cb",COLORS[i])[active[a]]
            p.box(134+.132*a,y-15,134+.132*b,y+15,color)
        text(134,y+32,"Tick 1",13,NOTE)
        text(926,y+32,f"{(r.writes==4).sum():,} G updates",13,NOTE,True,"rm")
    text(28,300,"Gray means no G selection. Other writers are omitted. Each board lasts 500 ticks.",14,NOTE)
    xs = (292,493,696,863)
    for x,label in zip(xs,("Private vectors","Saved histories","Keys","Bytes"),strict=True):
        text(x,349,label,14,NOTE,True,"mm")
    for i,r in enumerate(d.runs):
        y = 391+i*38
        text(28,y,r.name+" at 6k",15,COLORS[i],True)
        n = 4+int(bool(r.when))
        for x,v in zip(xs,(n,6-n,n+1,capacity(n)),strict=True):
            text(x,y,f"{v:,}",16,INK,True,"mm")
    text(28,489,"The 634,624-byte limit covers private values, AdamW moments, keys and two temporary signature sums.",14,NOTE)
    text(28,541,"Shared parameters, active and pending weight copies, counters and logs are outside this count.",14,NOTE)
    return p


def scenes(d):
    r = d.runs[1]
    times = set(range(1,101))
    holds = {1,32}
    for mark in (r.when,r.confirmed):
        if mark:
            times.update(range(max(1,mark-12),mark+1))
            holds.add(mark)
    for t in sorted(times):
        yield event(d,t),FPS if t in holds else 1
    yield activity(d),7*FPS
    for t in (0,500,1000,3000,G.LENGTH):
        yield board(d,t),(3 if t in (0,500,G.LENGTH) else 2)*FPS
    yield board(d,G.LENGTH,"permanent_"),4*FPS
    yield trajectory(d),8*FPS
    yield retention(d),10*FPS


def render(out,discs,vision):
    d = read(out,discs,vision)
    save(out,(trajectory(d),retention(d),board(d,G.LENGTH)),scenes(d))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","discs","vision"):
        p.add_argument("--"+name,type=Path,required=True)
    render(**vars(p.parse_args()))
