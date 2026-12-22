"""Task 00372. Show key updates on arrival and on familiar, uninterrupted visits."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from journey_media import WORLDS, mixed
from suffix_media import panel
from synapse_media import save
from veto_media import COLORS, title

KEYS = ("Base","Court","D","E","F")
TARGET = np.array([0,0,2,3,1,4,-1])
POLICIES = ("Immediate","Protected")


def audit(labels,data,protected):
    """Count each source only once and reconstruct when it enters the visible sum."""
    chosen = data["chosen"]
    included = data["incorporated"]
    n = len(labels)
    if chosen.shape!=(n,) or (included&((chosen==0)|(chosen>4))).any():
        raise ValueError("Invalid private key contributions")
    splits = np.flatnonzero(data["split"])
    if len(splits)>1:
        raise ValueError("Unexpected second recruitment")
    limit = int(splits[0]) if len(splits) else n
    before = np.arange(n)<limit
    direct = data["split"].copy()
    if not protected:
        direct |= before & (chosen>0) & (chosen<=4)
    source = direct.copy()
    changes = direct.astype(np.int64)
    for i in np.flatnonzero(data["promoted"]):
        if i<63 or data["writes"][i]>=4 or not (data["writes"][i-63:i+1]==data["writes"][i]).all():
            raise ValueError("Unconfirmed key block")
        first = slice(i-63,i-31)
        changes[i] += np.count_nonzero(~source[first])
        source[first] = True
    np.testing.assert_array_equal(source,included)
    np.testing.assert_array_equal(data["counts"].sum(1)-data["counts"][0].sum(),
                                  np.r_[0,changes.cumsum()][data["ticks"]])
    junction = mixed(labels)
    wrong = ~junction & (chosen!=TARGET[labels])
    return SimpleNamespace(when=limit+1 if limit<n else None,parent=int(data["parent"]),
                           mixed=included&junction,wrong=included&wrong,before=before,
                           added=included,changes=changes,total=changes.cumsum(),
                           by_key=np.bincount(chosen[included],minlength=5),
                           keys=chosen,writes=data["writes"],requests=data["requests"],
                           promotions=np.flatnonzero(data["promoted"])+1)


def branch(name,source,old,new):
    with np.load(source/"stream.npz") as f:
        labels = f["labels"]
    frames = np.load(source/"frames.npy",mmap_mode="r")[:31+len(labels)]
    records = []
    for root in (old,new):
        with np.load(root/"selection.npz") as f:
            records.append(dict(f))
    a,b = records
    runs = [audit(labels,r,i==1) for i,r in enumerate(records)]
    np.testing.assert_array_equal(a["ticks"],b["ticks"])
    changed = [int(np.count_nonzero(a[k]!=b[k])) for k in ("chosen","writes","rescued")]
    routes = [w+"_route" for w in WORLDS[:6]]
    changed.append(sum(np.count_nonzero(a[k]!=b[k]) for k in routes))
    return SimpleNamespace(name=name,runs=runs,labels=labels,frames=frames,changed=changed,
                           reads=sum(a[k].size for k in routes))


def read(out,journey,circuit):
    j = branch("Journey",journey,journey/"Journey",out/"Journey")
    c = branch("Circuit",circuit,out/"Original",out/"Circuit")
    return SimpleNamespace(number=357,journey=j,circuit=c)


def opening(d):
    p = Page()
    text = p.text
    title(p,d,"KEY PROTECTION","Routing only    ·    no training","Can we keep mixed windows out of familiar keys?")
    text(28,108,"Journey starts with shuffled letters, then F. Circuit revisits familiar worlds. A window contains 32 observed frames.",14,NOTE)
    xs = (303,433,543,651,763,881)
    for x,h in zip(xs,("Recruit","Parent","Added","Mixed","Wrong","Clean"),strict=True):
        text(x,154,h,14,NOTE,True,"mm")
    for j,b in enumerate((d.journey,d.circuit)):
        for i,r in enumerate(b.runs):
            y = 193+36*(j*2+i)
            if i:
                p.box(18,y-17,942,y+17,PALE)
            text(28,y,b.name,15,INK,True)
            text(119,y,POLICIES[i],15,GOOD if i else NOTE,True)
            vals = (f"{r.when:,}" if r.when else "None",KEYS[r.parent+1] if r.when else "—",
                    *(f"{v:,}" for v in (r.added.sum(),r.mixed.sum(),r.wrong.sum(),(r.added&~(r.mixed|r.wrong)).sum())))
            for x,v in zip(xs,vals,strict=True):
                text(x,y,v,15,BAD if x in (651,763) and v!="0" else INK,True,"mm")
    text(28,341,"Added counts source signatures by run end. Wrong counts single-world windows added to another world’s key.",14,NOTE)
    text(28,383,"Decision differences over each full recording",16,INK,True)
    xs = (244,386,522,662,837)
    for x,h in zip(xs,("Ticks","Choice","Write","Fallback","Open lookups"),strict=True):
        text(x,423,h,14,NOTE,True,"mm")
    for i,b in enumerate((d.journey,d.circuit)):
        y = 460+35*i
        text(28,y,b.name,15,INK,True)
        for x,v in zip(xs,(len(b.labels),*b.changed),strict=True):
            text(x,y,f"{v:,}"+(f" / {b.reads:,}" if x==837 else ""),15,INK,True,"mm")
    text(28,539,"Fallback counts changes to the rescue flag. Write counts changes to proposed updates only.",14,NOTE)
    text(28,570,"Open lookups compare selected predictors at every archived reading. No new forecasts or weight updates.",14,NOTE)
    return p


def mechanism(d):
    p = Page()
    text = p.text
    title(p,d,"ONE TEMPORARY SUM","Before recruitment","When does a key actually change?")
    text(28,104,"Immediate adds every accepted private signature. Protected waits for a run of 64 uninterrupted proposed writes.",14,NOTE)
    for i,label in enumerate(("Collect 32 signatures","Hold the sum for 32 writes")):
        x = 28+454*i
        text(x,149,label,16,GOOD if not i else NOTE,True)
        for j in range(32):
            p.box(x+14*j,175,x+14*j+11,201,GOOD if not i else "#a0afc0")
    text(28,232,"Write 1",14,NOTE)
    text(474,232,"32",14,NOTE,True,"rm")
    text(929,232,"64    ·    add the first 32",14,INK,True,"rm")
    text(28,272,"An interruption drops the sum. A request for a new slot can reuse the buffer immediately.",15,INK,True)
    text(28,314,"Journey before F recruitment",16,INK,True)
    for i,r in enumerate(d.journey.runs):
        n = lambda mask: int((mask&r.before).sum())
        text(28,350+31*i,POLICIES[i],15,GOOD if i else NOTE,True)
        text(190,350+31*i,f"{n(r.added):,} additions    ·    {n(r.mixed):,} mixed    ·    {n(r.wrong):,} wrong    ·    {n(r.writes<4):,} proposed writes",15,INK,True)
    text(28,429,"Circuit additions",16,INK,True)
    xs = (320,490,663,851)
    for x,h in zip(xs,("Court","D","E","F"),strict=True):
        text(x,429,h,15,NOTE,True,"mm")
    for i,r in enumerate(d.circuit.runs):
        y = 466+33*i
        text(28,y,POLICIES[i],15,GOOD if i else NOTE,True)
        for x,v in zip(xs,r.by_key[1:],strict=True):
            text(x,y,f"{v:,}",15,INK,True,"mm")
    text(28,560,"A and Discs share the frozen base. Court means Breakout. F is absent from the familiar circuit.",14,NOTE)
    return p


def event(d,b,t):
    p = Page()
    text = p.text
    k = t-1
    title(p,d,b.name.upper(),f"Tick {t:,}    ·    {WORLDS[b.labels[k]]}","What enters the routing memory at this tick?")
    text(28,108,"Eight images sampled across the current 32-frame window. Labels are used for the audit only.",14,NOTE)
    for j,offset in enumerate((0,4,9,13,18,22,27,31)):
        u = k+offset
        x = 77+115*j
        panel(p,x,150,84,b.frames[u])
        text(x,258,WORLDS[b.labels[u-31] if u>=31 else 4],14,NOTE,True,"mm")
    for x,h in ((292,"Selected key"),(516,"Proposed slot"),(704,"Added now"),(869,"Total added")):
        text(x,305,h,15,NOTE,True,"mm")
    for i,r in enumerate(b.runs):
        y = 350+59*i
        text(28,y,POLICIES[i],15,GOOD if i else NOTE,True)
        key = r.keys[k]
        text(292,y,KEYS[key] if key<5 else ("Request" if r.requests[k] else "Refused"),16,INK,True,"mm")
        for a in range(4):
            x = 516+(a-1.5)*44
            on = r.writes[k]==a
            p.box(x-17,y-17,x+17,y+17,COLORS[a] if on else PALE)
            label = "—" if a==3 and (not r.when or t<r.when) else ("B","D","E","F")[a]
            text(x,y,label,14,"white" if on else NOTE,True,"mm")
        text(704,y,f"+{r.changes[k]}",17,GOOD if r.changes[k] else NOTE,True,"mm")
        text(869,y,f"{r.total[k]:,}",16,INK,True,"mm")
    if b is d.circuit:
        first = b.runs[1].promotions[0]
        step = t-first+64
        line = ("Waiting for the first uninterrupted run." if step<=0 else
                f"Protected    ·    proposal {step} of 64    ·    "+("collect" if step<=32 else "hold" if step<64 else "add the first 32"))
    elif b.runs[1].when and t==b.runs[1].when:
        line = "Both policies initialize the new F key with its first signature."
    elif b.runs[0].wrong[k]:
        line = "Immediate adds an F signature to the D key even though the writer is idle."
    else:
        line = "Protected discards an unconfirmed sum if the writer stops or switches."
    text(28,489,line,16,INK,True)
    text(28,552,"B means Breakout. A dash marks the absent F slot. Gray slots have no proposed write.",14,NOTE)
    return p


def scenes(d):
    j,c = d.journey,d.circuit
    wrong = np.flatnonzero(j.runs[0].wrong)[0]+1
    first = c.runs[1].promotions[0]
    for b,times,hold in ((j,range(1,42),{1,12,13}),
                         (j,range(wrong-5,j.runs[1].when+1),{wrong,j.runs[1].when}),
                         (c,range(first-68,first+1),{first-32,first})):
        for t in times:
            yield event(d,b,t),2*FPS if t in hold else 1
    yield mechanism(d),9*FPS
    yield opening(d),10*FPS


def render(out,journey,circuit):
    d = read(out,journey,circuit)
    save(out,(opening(d),mechanism(d)),scenes(d))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out","journey","circuit"):
        parser.add_argument("--"+name,type=Path,required=True)
    render(**vars(parser.parse_args()))
