"""Task 00345. Show which private coordinates each familiar center can change."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint, selection
from synapse_media import passes, save
import twokeys_media as T
from veto_media import COLORS, REFUSED, title


ARMS = ("Ranked","Reverse")
ORDER = (7,1,2,3,4,5,6,8)
LAYERS = ("Input","B1","B2","B3","B4","B5","B6","Output")
SHARED = "#56667e"


def summarize(groups,writable):
    """Collapse each assignment only after confirming a uniform mask per group."""
    if (groups.ndim!=1 or writable.dtype!=bool or writable.shape!=(4,len(groups))
            or set(groups)!=set(ORDER)):
        raise ValueError("Invalid coordinate groups")
    result = []
    for g in ORDER:
        a = writable[:,groups==g]
        if not np.all(a==a[:,:1]):
            raise ValueError("Partial block cannot be represented")
        result.append(a[:,0])
    overview = np.stack(result,axis=1)
    if (not overview[[1,3]].all() or overview[::2,::7].any()
            or not np.all(overview[0,1:7]^overview[2,1:7])
            or not (overview[::2].sum(1)==3).all()):
        raise ValueError("Unexpected block assignment")
    return overview


def candidate(root,name,base,ticks):
    folder = root/name
    with np.load(folder/"selection.npz") as f:
        np.testing.assert_array_equal(f["chosen"][:ticks[-1]],base.raw)
        np.testing.assert_array_equal(f["mapping"],base.mapping)
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"][:ticks[-1]],base.book.writes)
    B.check(folder,base.book,ticks)
    with np.load(folder/"mask.npz") as f:
        mask = summarize(f["groups"],f["writable"])
        ratio = f["ratio"]
        np.testing.assert_array_equal(f["writable"].sum(1),[7488,15808,7488,15808])
    scores,clips = {},{}
    choices = selection(root,root,name)
    for t in ticks:
        scores[t] = json.loads((folder/f"score_{t}.json").read_text())
        with np.load(folder/f"{t}.npz") as f:
            values = f["values"]
        for w in ("A","Discs"):
            route = choices[t][w]
            np.testing.assert_array_equal(np.bincount(route,minlength=3),scores[t]["Key"]["choice"][w])
            ix,j,h = (0,0,8) if w=="Discs" else (384,1,7)
            slot = int(route[ix])
            with np.load(root/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                clips[t,w] = slot,f[w+"_sample"][j,h-1]
    return SimpleNamespace(name=name,mask=mask,ratio=ratio,scores=scores,clips=clips)


def read(out,previous,split,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Expected Ranked and Reverse")
    if ticks is None:
        with np.load(out/"Ranked"/"training.npz") as f:
            ticks = [t for t in R.SAVES if t<=len(f["chosen"])]
    if tuple(ticks) not in (R.SEEN,R.SAVES):
        raise ValueError("Incomplete schedule")
    with np.load(previous/"stream.npz") as f:
        labels = f["labels"][:ticks[-1]]
    base = T.policy(split,"Split",ticks,labels)
    base.mask = np.ones((4,8),bool)
    ranked,reverse = [candidate(out,k,base,ticks) for k in arms]
    np.testing.assert_array_equal(ranked.ratio,reverse.ratio)
    np.testing.assert_array_equal(ranked.mask[[0,2]],reverse.mask[[2,0]])
    return SimpleNamespace(number=330,labels=labels,ticks=ticks,runs=(base,ranked,reverse),cases=R.examples(),
                           frames=np.load(previous/"frames.npy",mmap_mode="r"))


def active(mask,key,writer):
    """An admitted center during a pause cannot update even its own blocks."""
    if writer==3:
        return np.zeros(8,bool)
    if key==REFUSED or writer!=(2,1,2,0)[key]:
        raise ValueError("Writer does not match the chosen center")
    return mask[key]


def blocks(p,run,y,key=None,writer=None):
    allowed = None if key is None else active(run.mask,key,writer)
    for j,label in enumerate(LAYERS):
        x = 192+99*j
        if allowed is None:
            owners = np.flatnonzero(run.mask[::2,j])
            if len(owners)==2:
                color,word = SHARED,"Both"
            elif len(owners):
                owner = int(owners[0])*2
                color,word = COLORS[owner],f"Key {owner+1}"
            else:
                color,word = R.NEUTRAL,"Fixed"
        else:
            color,word = (COLORS[key] if allowed[j] else R.NEUTRAL),label
        p.box(x-45,y-17,x+45,y+17,color)
        p.text(x,y,word,14,INK if color==R.NEUTRAL else "white",True,"mm")


def event(data,t):
    p = Page()
    text = p.text
    i = t-1
    title(p,data,"CURRENT UPDATE",f"Tick {t:,}   ·   {R.WORLDS[data.labels[i]]}","Which layers can learn on this tick?")
    for j,offset in enumerate(range(-28,1,4)):
        pos = i+offset
        x = 80+111*j+(20 if j>=6 else 0)
        code = data.labels[pos] if pos>=0 else 3
        panel(p,x,96,74,data.frames[pos+31],GOOD if code==data.labels[i] else NOTE)
        text(x,190,R.WORLDS[code],14,INK,True,"mm")
    text(28,223,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,223,"8 observed targets",15,INK,True,"rm")
    base = data.runs[0]
    key,writer = base.raw[i],base.book.writes[i]
    for x,s,n,k in ((28,"Center",4,key),(351,"Slot learning",3,writer)):
        text(x,273,s,15,NOTE,True)
        for a in range(n):
            u = x+(91 if n==4 else 133)+a*39
            p.box(u-16,257,u+16,289,COLORS[a] if k==a else R.NEUTRAL)
            text(u,273,str(a+1),15,"white" if k==a else NOTE,True,"mm")
    state = "Refused" if key==REFUSED else "Waiting" if writer==3 else "Updating"
    text(932,273,state,17,INK,True,"rm")
    for j,run in enumerate(data.runs):
        y = 332+58*j
        text(28,y,run.name,16,T.HUES[j],True)
        blocks(p,run,y,key,writer)
    text(28,509,"Colored blocks can update their private vectors. Gray blocks cannot. Every forecast uses all six blocks.",15,INK,True)
    text(28,548,"Centers 1 and 3 train the same slot. A 32-proposal wait restarts when the center changes.",15,NOTE)
    text(28,578,"Updates can still roll back. World labels appear for the viewer only.",14,NOTE)
    return p


def means(run,ticks):
    """Report late means separately from the largest loss over measured checkpoints."""
    rows = [run.scores[t]["Key"]["pct"] for t in ticks]
    late = [row for t,row in zip(ticks,rows,strict=True) if t>=24000]
    worst = rows[0]["Discs"]-min(row["Discs"] for row in rows)
    if not late:
        return None,worst
    return {k:float(np.mean([r[k] for r in late])) for k in ("Discs","A","poison")},worst


def wins(rows):
    """The same one-point comparisons apply separately against both controls."""
    baseline,ranked,reverse = rows
    return all(ranked["Discs"]>=other["Discs"]+1 and
               all(ranked[k]>=other[k]-1 for k in ("A","poison")) for other in (baseline,reverse))


def ownership(data):
    p = Page()
    text = p.text
    title(p,data,"PRIVATE VECTORS","A and Discs   ·   shared slot 3","Who can update each Transformer block?")
    text(28,103,"Ratio compares the share of Adam second moments in each block for key 1 (A) versus key 3 (Discs).",15,NOTE)
    text(28,133,"Ranked gives key 1 the three highest ratios. Reverse swaps every block. Split lets both keys train all vectors.",15,NOTE)
    for j,label in enumerate(LAYERS):
        x = 192+99*j
        text(x,174,label,15,INK,True,"mm")
        if 1<=j<=6:
            text(x,205,f"{data.runs[1].ratio[j-1]:.3f}",15,NOTE,True,"mm")
    text(28,205,"Ratio",14,NOTE,True)
    for j,run in enumerate(data.runs):
        y = 246+j*49
        text(28,y,run.name,16,T.HUES[j],True)
        blocks(p,run,y)
    text(28,397,"Writable private coordinates per A or Discs update",17,INK,True)
    for j,run in enumerate(data.runs):
        x = 28+j*306
        p.box(x,425,x+286,486,PALE)
        text(x+16,456,run.name,16,T.HUES[j],True)
        text(x+270,456,"15,808" if j==0 else "7,488",19,INK,True,"rm")
    text(28,528,"Both masked policies fix the input and output vectors on slot 3. D and E keep unrestricted private updates.",15,NOTE)
    text(28,566,"All layers contribute to prediction. The ratios estimate gradient demand before sharing began.",15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"RETURN STREAM",f"Visual accuracy (%)   ·   {data.ticks[-1]:,} ticks","Does separating writes protect A and motion?")
    text(28,105,"The first A visit ends at 1k and the first Discs visit at 2k. The seven late checks follow E.",15,NOTE)
    xs = np.linspace(134,902,9)
    for j,label in enumerate(("Food","A","Poison")):
        text(xs[1+3*j],139,label,16,INK,True,"mm")
        for k,run in enumerate(data.runs):
            text(xs[k+3*j],170,run.name,14,T.HUES[k],True,"mm")
    text(28,170,"Tick",14,NOTE,True)
    late = [t for t in data.ticks if t>=24000]
    step = 22 if late else 42
    for i,t in enumerate(data.ticks):
        y = 196+step*i
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        text(28,y,tick(t),14,INK,True)
        vals = [run.scores[t]["Key"]["pct"][k] for k in ("Discs","A","poison") for run in data.runs]
        for j,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,y,f"{v:.2f}",15,T.HUES[j%3],j%3==1,"mm")
    if late:
        text(28,513,"Mean",14,INK,True)
        rows = [means(run,data.ticks)[0] for run in data.runs]
        vals = [row[k] for k in ("Discs","A","poison") for row in rows]
        for j,(x,v) in enumerate(zip(xs,vals,strict=True)):
            text(x,513,f"{v:.2f}",15,INK,True,"mm")
        label = "meets" if wins(rows) else "misses"
        text(28,550,f"Ranked {label} the mean-score test across 24k to 48k. It needs ≥1 point more food than both controls",15,NOTE)
        text(28,579,"and may lose at most 1 point on A or poison versus either. Scores use unrounded values for this test.",15,NOTE)
    else:
        text(28,511,"Only the first 6k ticks are shown. The ranking comparison needs seven readings from 24k to 48k.",15,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"After {t:,} ticks","Can the same weights still predict both worlds?")
    text(28,104,"First A board at age 3 and first Discs history. Slot numbers show the reader’s choice on the example.",15,NOTE)
    xs = (160,336,511,686,862)
    for x,label in zip(xs,("Last input","Split","Ranked","Reverse","Observed"),strict=True):
        text(x,142,label,15,INK,True,"mm")
    for j,w in enumerate(("A","Discs")):
        y = 165+127*j
        text(28,y+30,w,18,INK,True)
        text(28,y+58,"+7" if j==0 else "+8",15,NOTE,True)
        _,last,right = data.cases[w]
        panel(p,xs[0],y,87,last)
        panel(p,xs[-1],y,87,right,GOOD)
        for x,run in zip(xs[1:-1],data.runs,strict=True):
            slot,frame = run.clips[t,w]
            panel(p,x,y,87,frame)
            text(x,y+107,f"Slot {slot+1}",14,COLORS[slot],True,"mm")
    p.box(28,424,932,425,P.GRID)
    xs = (213,309,405,501,601,702,853)
    for x,label in zip(xs,("A","D","E","A + D","Food","Poison","Joint targets"),strict=True):
        text(x,450,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 480+31*j
        text(28,y,run.name,15,T.HUES[j],True)
        pct = run.scores[t]["Key"]["pct"]
        for x,k in zip(xs[:-1],("A","D","E","joint","Discs","poison"),strict=True):
            text(x,y,f"{pct[k]:.2f}",15,INK,True,"mm")
        ok = passes(pct)
        text(xs[-1],y,"All met" if ok else "Missed",15,GOOD if ok else BAD,True,"mm")
    text(28,579,"All open examples (%)    Targets are A + D ≥60%, D and E ≥80%, food ≥45%. A + D needs both letters right.",14,NOTE)
    return p


def outcome(data):
    p = Page()
    text = p.text
    title(p,data,"LATE CHECKS","One return stream","How large was the cost to motion?")
    text(28,111,"Food loss uses the lowest measured accuracy compared with the opening. Means use only the late readings.",15,NOTE)
    xs = (229,387,547,700,856)
    for x,label in zip(xs,("Mean food","Mean A","Mean poison","Worst loss","All targets"),strict=True):
        text(x,172,label,15,NOTE,True,"mm")
    late = [t for t in data.ticks if t>=24000]
    for j,run in enumerate(data.runs):
        y = 230+70*j
        if j==1:
            p.box(20,y-28,940,y+28,PALE)
        text(28,y,run.name,17,T.HUES[j],True)
        row,worst = means(run,data.ticks)
        passed = sum(passes(run.scores[t]["Key"]["pct"]) for t in late)
        vals = ["—" if row is None else f"{row[k]:.2f}%" for k in ("Discs","A","poison")]
        vals += [f"{worst:.2f} pts",f"{passed}/{len(late)}" if late else "—"]
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,17,INK,True,"mm")
    text(28,451,"All targets counts readings with A + D ≥60%, D and E ≥80% and food ≥45%.",16,INK,True)
    text(28,506,"Food and poison are measured at +8. Letter scores use +7. Late checks occur after E, never mid-visit.",15,NOTE)
    text(28,552,"Single order and one existing bank. These checks cannot resolve changes between readings.",15,NOTE)
    return p


def scenes(data):
    yield ownership(data),8*FPS
    for t in range(1,65):
        yield event(data,t),1
    yield forecast(data,1000),4*FPS
    for t in range(979,1091):
        yield event(data,t),1
    yield forecast(data,2000),4*FPS
    yield forecast(data,data.ticks[-1]),6*FPS
    yield trajectory(data),11*FPS
    yield outcome(data),8*FPS


def render(out,previous,split,arms=ARMS,ticks=None):
    data = read(out,previous,split,arms,ticks)
    save(out,(trajectory(data),ownership(data),forecast(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","previous","split"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
