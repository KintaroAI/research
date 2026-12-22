"""Task 00347. Track allocation from an empty routing table and test each predictor."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import buffer_media as B
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import return_media as R
from suffix_media import panel
from synapse_eval import fingerprint, selection
from synapse_media import passes, save
from veto_media import COLORS, REFUSED, title


ARMS = ("Loaded","Empty")
HUES = (NOTE,"#64489c")
SUBTITLE = "All three slots start with the same weights. Only Loaded inherits four visual keys."
FORCED = ("First","Second","Third")


def recording(previous,end):
    """The archive can include warm-up frames. Neither learner sees that prefix."""
    with np.load(previous/"stream.npz") as f:
        labels = f["labels"]
    frames = np.load(previous/"frames.npy",mmap_mode="r")
    prefix = len(frames)-len(labels)
    if prefix<0 or end>len(labels):
        raise ValueError("Incomplete recording")
    return frames[prefix:prefix+end],labels[:end]


def allocations(keys,writes,requests,held,mapping,ticks):
    """Return the first tick at which each key is committed. Zero denotes preloading."""
    if (mapping.shape!=(len(ticks),4) or any(x.shape!=(ticks[-1],) for x in (keys,writes,requests,held))
            or not np.isin(mapping,(0,1,2,REFUSED)).all() or not np.isin(keys,(0,1,2,3,REFUSED)).all()):
        raise ValueError("Unexpected allocation layout")
    if ((held&~requests).any() or (keys[held]!=REFUSED).any() or (keys[:31]!=REFUSED).any()
            or requests[:31].any() or (writes[:31]!=3).any()):
        raise ValueError("Key in use before it is available")
    first = np.where(mapping[0]==REFUSED,-1,0)
    for i in np.flatnonzero(requests&~held):
        k = int(keys[i])
        if (k>=4 or first[k]!=-1 or i<31 or not held[i-31:i].all() or writes[i]>=3):
            raise ValueError("Invalid allocation event")
        first[k] = i+1
    final = mapping[-1]
    expected = np.where((first>=0)&(first<=np.asarray(ticks)[:,None]),final,REFUSED)
    if not np.array_equal(mapping,expected):
        raise ValueError("Snapshot mapping differs from allocation history")
    if ((first<0)!=(final==REFUSED)).any():
        raise ValueError("Missing destination")
    slots = np.full_like(keys,REFUSED)
    ok = keys!=REFUSED
    when = first[keys[ok]]
    if np.any((when<0)|(when>np.flatnonzero(ok)+1)):
        raise ValueError("Uncommitted center was selected")
    slots[ok] = final[keys[ok]]
    if not ((writes==3)|((writes<3)&(writes==slots))).all():
        raise ValueError("Learning slot does not match destination")
    return first,slots


def coverage(labels,book):
    """The first 31 ticks have no completed windows, including on a single-world stream."""
    if (book.writes[:31]!=book.n).any():
        raise ValueError("Early learning")
    windows = np.lib.stride_tricks.sliding_window_view(labels,32)
    grouped = np.where((windows==windows[:,-1:]).all(1),windows[:,-1],4)
    status = B.state(book,len(labels))[31:]
    return np.stack([np.bincount(grouped[mask],minlength=5) for mask in
                     (status!=B.SKIP,status==B.KEPT,status==B.LOST)])


def policy(out,name,labels,ticks):
    folder = out/name
    with np.load(folder/"selection.npz") as f:
        keys,requests,held = (f[k][:len(labels)] for k in ("chosen","requests","held"))
        mapping = f["mapping"][:len(ticks)]
        np.testing.assert_array_equal(f["ticks"][:len(ticks)],ticks)
    with np.load(folder/"training.npz") as f:
        writes = f["chosen"][:len(labels)]
    first,slots = allocations(keys,writes,requests,held,mapping,ticks)
    # run_data expects proposals to be slot IDs. The recorded proposals here are key IDs.
    book = B.ledger(writes,3)
    B.check(folder,book,ticks)
    scores,clips = readings(out,name,ticks)
    return SimpleNamespace(name=name,first=first,slots=slots,keys=keys,held=held,requests=requests,
                           final=mapping[-1],book=book,stats=coverage(labels,book),scores=scores,clips=clips)


def readings(out,name,ticks):
    routes = selection(out,out,name)
    scores,clips = {},{}
    for t in ticks:
        root = out/name
        row = scores[t] = json.loads((root/f"score_{t}.json").read_text())
        with np.load(root/f"{t}.npz") as f:
            values = f["values"]
        for world in R.WORLDS:
            selected = routes[t][world]
            np.testing.assert_array_equal(np.bincount(selected,minlength=3),row["Key"]["choice"][world])
            ix,j,h = (0,0,8) if world=="Discs" else (384,1,7)
            slot = int(selected[ix])
            with np.load(out/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                clips[t,world] = slot,f[world+"_sample"][j,h-1]
    return scores,clips


def read(out,previous,arms=ARMS,ticks=None,number=332,subtitle=SUBTITLE):
    if len(arms)!=2:
        raise ValueError("Expected two routing policies")
    if ticks is None:
        with np.load(out/arms[0]/"training.npz") as f:
            ticks = [t for t in R.SAVES if t<=len(f["chosen"])]
    if tuple(ticks) not in (R.SEEN,R.SAVES):
        raise ValueError("Incomplete schedule")
    frames,labels = recording(previous,ticks[-1])
    runs = [policy(out,name,labels,ticks) for name in arms]
    return SimpleNamespace(number=number,subtitle=subtitle,runs=runs,ticks=ticks,
                           frames=frames,labels=labels,cases=R.examples())


def status(run,t):
    if t<32:
        return "Collecting"
    i = t-1
    if run.held[i]:
        return "Request held"
    if run.requests[i]:
        return "New key"
    if run.keys[i]==REFUSED:
        return "Refused"
    return "Waiting" if run.book.writes[i]==3 else "Updating"


def event(data,t):
    p = Page()
    text = p.text
    title(p,data,"ALLOCATION",f"Tick {t:,}   ·   {R.WORLDS[data.labels[t-1]]}","Which key is active, and which slot learns?")
    for j,offset in enumerate(range(-28,1,4)):
        i = t-1+offset
        x = 80+j*111+(20 if j>=6 else 0)
        if i<0:
            p.box(x-37,97,x+37,171,R.NEUTRAL)
            continue
        panel(p,x,97,74,data.frames[i],GOOD if j>=6 else None)
        text(x,193,R.WORLDS[data.labels[i]],14,NOTE,True,"mm")
    text(28,227,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,227,"8 observed targets",15,INK,True,"rm")
    for x,s in ((226,"Active key"),(430,"Destination"),(615,"Learning"),(835,"Status")):
        text(x,276,s,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 323+j*68
        text(28,y,run.name,17,HUES[j],True)
        for x,n,selected in ((226,4,run.keys[t-1]),(430,3,run.slots[t-1]),(615,3,run.book.writes[t-1])):
            for k in range(n):
                u = x+(k-(n-1)/2)*40
                exists = x!=226 or 0<=run.first[k]<=t
                color = COLORS[k] if selected==k else R.NEUTRAL if exists else PALE
                p.box(u-16,y-16,u+16,y+16,color)
                text(u,y,str(k+1) if exists else "–",15,"white" if selected==k else NOTE,True,"mm")
        text(835,y,status(run,t),16,GOOD if run.requests[t-1] and not run.held[t-1] else INK,True,"mm")
    text(28,464,"A dash marks an unallocated key. Color marks the chosen key, its destination and any actual update.",15,INK,True)
    text(28,511,"A new key needs 32 consecutive compatible requests. It begins training on the last of those requests.",15,NOTE)
    text(28,551,"An existing key needs 32 consecutive proposals. Updates can still roll back. Labels appear for the viewer only.",15,NOTE)
    return p


def opening(data):
    p = Page()
    text = p.text
    title(p,data,"FIRST ACTIVATIONS",f"{data.ticks[-1]:,} ticks","How do four keys find three private predictors?")
    text(28,104,data.subtitle,15,NOTE)
    for j,run in enumerate(data.runs):
        x = 28+j*461
        text(x,145,run.name,17,HUES[j],True)
        xs = (x+31,x+135,x+247,x+365)
        for u,label in zip(xs,("Key","Created","Slot","First write"),strict=True):
            text(u,178,label,14,NOTE,True,"mm")
        for k,when in enumerate(run.first):
            y = 207+k*28
            if k%2:
                p.box(x,y-13,x+435,y+13,PALE)
            times = np.flatnonzero((run.keys==k)&(run.book.writes<3))
            words = (str(k+1),"Loaded" if when==0 else "—" if when<0 else f"{when:,}",
                     "—" if when<0 else str(int(run.final[k])+1),f"{times[0]+1:,}" if len(times) else "—")
            for u,v in zip(xs,words,strict=True):
                text(u,y,v,15,INK,True,"mm")
    text(28,343,"Confirmed updates / all applied updates",17,INK,True)
    xs = (212,373,535,696,856)
    for x,s in zip(xs,(*R.WORLDS,"Mixed"),strict=True):
        text(x,380,s,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 416+34*j
        text(28,y,run.name,16,HUES[j],True)
        for x,a,b in zip(xs,run.stats[1],run.stats[0],strict=True):
            text(x,y,f"{a:,} / {b:,}",15,INK,True,"mm")
    text(28,500,"Each pure window has 32 frames from one world. Confirmation requires a second block of 32 updates.",15,NOTE)
    text(28,540,"Low-error keys share a slot. Each high-error key needs an unused slot. Slot numbers are local to each arm.",15,NOTE)
    text(28,575,"The first complete example ends at tick 32. Before any key exists the base predictor handles every read.",14,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"VISUAL READOUT",f"{data.ticks[-1]:,} ticks   ·   accuracy (%)","Can new keys support all four skills?")
    text(28,103,data.subtitle,15,NOTE)
    xs = np.linspace(126,908,10)
    text(28,171,"Tick",14,NOTE,True)
    for i,run in enumerate(data.runs):
        text(xs[i*5+2],139,run.name,17,HUES[i],True,"mm")
        for j,label in enumerate(("A","D","E","A + D","Food")):
            text(xs[i*5+j],171,label,15,HUES[i],True,"mm")
    late = [t for t in data.ticks if t>=24000]
    for j,t in enumerate(data.ticks):
        y = 198+j*(22 if late else 40)
        if j%2:
            p.box(20,y-10,940,y+10,PALE)
        text(28,y,tick(t),14,INK,True)
        for k,run in enumerate(data.runs):
            pct = run.scores[t]["Key"]["pct"]
            for i,w in enumerate(("A","D","E","joint","Discs")):
                text(xs[5*k+i],y,f"{pct[w]:.2f}",15,HUES[k],w in ("D","E"),"mm")
    for j,run in enumerate(data.runs):
        if late:
            total = sum(passes(run.scores[t]["Key"]["pct"]) for t in late)
            label = f"{total}/{len(late)} late checks passed"
        else:
            pct = run.scores[6000]["Key"]["pct"]
            ok = min(pct["D"],pct["E"])>=30 and pct["Discs"]>=40
            label = "Passed 6k screen" if ok else "Missed 6k screen"
        text(xs[5*j+2],520,label,16,HUES[j],True,"mm")
    if late:
        text(28,551,"Each check from 24k needs A + D ≥60%, D and E ≥80% and food ≥45%. Confirmed updates are counted separately.",14,NOTE)
    else:
        text(28,551,"The 6k screen requires D and E ≥30% and food ≥40%. It cannot establish sustained performance.",14,NOTE)
    text(28,579,"A + D counts conflicting positions with both letters correct. Letter scores use +7 and food uses +8.",14,NOTE)
    return p


def diagnostic(data,t):
    p = Page()
    text = p.text
    title(p,data,"READING VS FORCING",f"Tick {t:,}   ·   accuracy (%)","Does the visual reader find a capable slot?")
    text(28,107,"Visual uses the selected slot for each example. Each forced column uses one slot for the entire test.",15,NOTE)
    xs = (247,362,474,585,698,855)
    for x,label in zip(xs,("Visual","Force 1","Force 2","Force 3","Reader","Slot 1 / 2 / 3"),strict=True):
        text(x,153,label,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        row = run.scores[t]
        fallback = not np.any((run.first>=0)&(run.first<=t))
        for k,w in enumerate(R.WORLDS):
            y = 190+161*j+35*k
            if k%2:
                p.box(20,y-16,940,y+16,PALE)
            if not k:
                text(28,y,run.name,16,HUES[j],True)
            text(143,y,"Food" if w=="Discs" else w,15,INK,True)
            for x,key in zip(xs[:4],("Key",*FORCED),strict=True):
                text(x,y,f"{row[key]['pct'][w]:.2f}",16,HUES[j] if key=="Key" else INK,key=="Key","mm")
            counts = " / ".join(map(str,row["Key"]["choice"][w]))
            text(xs[4],y,"Base" if fallback else "Key",15,NOTE,True,"mm")
            text(xs[5],y,"—" if fallback else counts,15,INK,False,"mm")
    text(28,513,"Counts show visual selections on 896 histories per rule and 1,024 for Discs. A base read uses no key.",15,NOTE)
    text(28,552,"Forcing a slot is an evaluation control. The learner receives no choice based on these scores.",15,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    title(p,data,"OPEN EXAMPLES",f"Tick {t:,}","Which prediction reaches the reader?")
    text(28,105,"The first board of each letter rule at age 3 and the first motion history. All predictions use the visual reader.",15,NOTE)
    xs = (164,335,514,691,868)
    for x,label in zip(xs,("−7","Last input",*(run.name for run in data.runs),"Observed"),strict=True):
        text(x,140,label,15,INK,True,"mm")
    for j,w in enumerate(R.WORLDS):
        y = 158+j*108
        text(28,y+32,w,18,INK,True)
        text(28,y+59,"+8" if w=="Discs" else "+7",15,NOTE,True)
        for x,image in zip((xs[0],xs[1],xs[-1]),data.cases[w],strict=True):
            panel(p,x,y,78,image,GOOD if x==xs[-1] else None)
        for x,run in zip(xs[2:4],data.runs,strict=True):
            slot,image = run.clips[t,w]
            panel(p,x,y,78,image)
            fallback = not np.any((run.first>=0)&(run.first<=t))
            text(x,y+94,"Base" if fallback else f"Slot {slot+1}",14,NOTE if fallback else COLORS[slot],True,"mm")
    return p


def moments(data):
    """A contiguous opening, then the 32 requests and first few updates of each new key."""
    times = set(range(1,73))
    for run in data.runs:
        for t in run.first:
            if t>0:
                times.update(range(max(1,t-32),min(t+8,data.ticks[-1])+1))
    return sorted(times)


def scenes(data):
    yield forecast(data,0),4*FPS
    yield diagnostic(data,0),4*FPS
    times = moments(data)
    stride = max(1,(len(times)+199)//200)
    starts = {int(t) for run in data.runs for t in run.first if t>0}
    for i,t in enumerate(times):
        if i%stride==0 or t in starts:
            yield event(data,t),7 if t in starts else 1
    yield opening(data),7*FPS
    yield diagnostic(data,6000),5*FPS
    yield forecast(data,data.ticks[-1]),5*FPS
    if data.ticks[-1]>6000:
        yield diagnostic(data,data.ticks[-1]),6*FPS
    yield trajectory(data),8*FPS


def render(out,previous,arms=ARMS,ticks=None,number=332,subtitle=SUBTITLE):
    data = read(out,previous,arms,ticks,number,subtitle)
    save(out,(trajectory(data),opening(data),diagnostic(data,data.ticks[-1])),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","previous"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    parser.add_argument("--number",type=int,default=332)
    parser.add_argument("--subtitle",default=SUBTITLE)
    render(**vars(parser.parse_args()))
