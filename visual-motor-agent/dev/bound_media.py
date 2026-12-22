"""Task 00338 onward. What gets through the similarity cutoff, and what gets learned?"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
from suffix_media import panel
import synapse_media as M
from vacant_media import first, recruitment
from veto_media import COLORS, REFUSED, title


DEFAULT = ("Fixed","Radius")


def decisions(chosen,writes,requests,held,n):
    """Separate refused observations, uncommitted requests and training pauses."""
    if (chosen.shape!=writes.shape or held.shape!=chosen.shape or requests.shape!=chosen.shape
            or not ((chosen<n)|(chosen==REFUSED)).all() or np.any(held & ~requests)
            or not ((writes==n)|((writes<n)&(writes==chosen)&~held)).all()):
        raise ValueError("Invalid admission or update")
    if n==3 and requests.any():
        raise ValueError("A full bank has no spare")
    start = recruitment(chosen,writes,requests,held) if n==4 else None
    accepted = (chosen<n)&~held
    return SimpleNamespace(chosen=chosen,registered=accepted,held=held,start=start,
                           refused=int((chosen==REFUSED).sum()),paused=int((accepted&(writes==n)).sum()),
                           updated=np.bincount(writes,minlength=n+1)[:n])


def read(out,letter,arms=DEFAULT,ticks=None,number=None,slack=0.):
    spare = len(arms)==1 and arms[0] not in DEFAULT
    if not spare and tuple(arms)!=DEFAULT:
        raise ValueError("Expected Fixed and Radius or Spare")
    data = M.read(out,letter,arms,ticks,number=number or (324 if spare else 323),same_writes=False)
    data.spare = spare
    data.slack = slack
    data.frames = np.load(letter/"frames.npy",mmap_mode="r")
    end = data.ticks[-1]
    for run in data.runs:
        legacy = run.name=="Full"
        root = letter/"Steady" if legacy else out/run.name
        with np.load(root/"selection.npz") as f:
            chosen = f["chosen"][:end]
            if run.n!=3+int(spare and not legacy):
                raise ValueError("Unexpected number of slots")
            requests,held = np.zeros((2,end),bool) if legacy else (f["requests"][:end],f["held"][:end])
            run.path = decisions(chosen,run.writes,requests,held,run.n)
            if not legacy:
                run.similarity,run.threshold = f["similarity"][:end],f["threshold"][:end]
                np.testing.assert_array_equal(run.similarity<run.threshold,(chosen==REFUSED)|requests)
    return data


def event(data,t):
    p = Page()
    text = p.text
    i = t-1
    title(p,data,"LIVE WRITERS",f"Tick {t:,}   ·   E board {i//500+1}",
          "Does a poor match open a new slot?" if data.spare else "Will the writer accept this example?")
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        idx = i+31+offset
        panel(p,x,100,78,data.frames[idx],COLORS[2] if idx<31 else GOOD)
        text(x,199,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,236,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,236,"8 observed training targets",15,INK,True,"rm")
    left = max(0,i-47)
    for x,s in ((182,"Best / cutoff"),(345,"Proposal"),(514,"Update"),(712,f"Updates {left+1:,}–{t:,}"),(891,"Total")):
        text(x,277,s,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 320+57*j
        text(28,y,run.name,16,M.COLORS[j],True)
        if j==0:
            score = "No cutoff"
        else:
            sim = run.similarity[i]
            score = ("None" if sim==-1 else f"{sim:.3f}")+f" / {run.threshold[i]:.3f}"
        text(182,y,score,15,NOTE,False,"mm")
        for center,slot in ((345,run.path.chosen[i]),(514,run.writes[i])):
            for k in range(run.n):
                x = center+(k-(run.n-1)/2)*35
                p.box(x-15,y-15,x+15,y+15,COLORS[k] if k==slot else "#dde5eb")
                text(x,y,str(k+1),15,"white" if k==slot else NOTE,True,"mm")
        for u in range(left,i+1):
            x = 822-4.7*(i-u)
            writer = run.writes[u]
            p.box(x,y-13,x+3.7,y+13,COLORS[writer] if writer<run.n else "#dce3eb")
        text(891,y,f"{(run.writes[:t]<run.n).sum():,}",16,INK,True,"mm")
    if data.spare:
        start = data.runs[-1].path.start
        note = "Slot 4 is available for prediction." if start.keys[i] else "Slot 4 has no stored key yet."
        text(28,446,f"Consecutive requests    {start.streak[i]}/32      {note}",16,COLORS[3],True)
    text(28,490,"Gray means no action. Training needs 32 consecutive proposals for one slot. Prediction always continues.",15,NOTE)
    text(28,531,"The best compatible cosine must reach the cutoff. The prior writer gets a 0.05 margin after this check.",15,NOTE)
    text(28,568,"Slots 1, 2 and 3 learned A, D and Discs. Total counts actual updates across slots.",15,NOTE)
    return p


def outcome(data):
    p = Page()
    text = p.text
    t = data.ticks[-1]
    title(p,data,"ADMISSION AND LEARNING",f"{t:,} ticks of E","Which writer gets the new examples?")
    text(28,100,"Full uses the vm-00318 assignments. All admission rules use a minimum cosine similarity of 0.5.",15,NOTE)
    mean = "mean cosine" + (f" minus {data.slack:g}" if data.slack else "")
    text(28,127,f"For high errors and ≥32 stored keys, the adaptive cutoff uses {mean} if higher.",15,NOTE)
    xs = (173,286,405,513,625,753,882)
    labels = ("Refused","Pending" if data.spare else "First write","Keys added","Paused","Updates","Slot 2",
              "Slot 4" if data.spare else "Changed")
    for x,label in zip(xs,labels,strict=True):
        text(x,168,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 201+34*j
        a = run.path
        text(28,y,run.name,16,M.COLORS[j],True)
        vals = (a.refused,a.held.sum() if data.spare else first(run.writes<run.n),a.registered.sum(),a.paused,
                a.updated.sum(),a.updated[1],(a.updated[3] if run.n==4 else None) if data.spare else run.changed)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,"—" if v is None else f"{v:,}",16,INK,True,"mm")
    if data.spare:
        r = data.runs[-1]
        hits = r.scores[t]["Key"]["choice"]["E"][3]
        text(28,264,f"At the final reading {hits}/896 E histories select slot 4. Forced slot 4 E accuracy is {r.scores[t]['Fourth']['pct']['E']:.2f}%.",16,INK,True)
        label = "Pending counts uncommitted requests. Paused counts keys stored without training. Slot totals are updates."
    else:
        label = "Paused counts keys stored without training. Slot 2 counts updates. Changed counts altered slot 2 weights."
    text(28,308,label,15,NOTE)
    p.box(28,332,932,333,P.GRID)
    text(28,362,"Final visual accuracy (%)",17,INK,True)
    text(652,362,"Forced",15,NOTE,True,"mm")
    text(829,362,"Suffix",15,NOTE,True,"mm")
    xs = (153,230,307,386,467,546,652,784,877)
    for x,label in zip(xs,("A","D","E","A + D","D + E","Food","Slot 2 D","D","E"),strict=True):
        text(x,397,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 428+33*j
        if j%2:
            p.box(20,y-15,940,y+15,PALE)
        text(28,y,run.name,16,M.COLORS[j],True)
        row = run.scores[t]
        values = [row["Key"]["pct"][k] for k in ("A","D","E","joint","DE","Discs")]
        values.extend((row["Second"]["pct"]["D"],row["Auto"]["pct"]["D"],row["Auto"]["pct"]["E"]))
        for i,(x,v) in enumerate(zip(xs,values,strict=True)):
            text(x,y,f"{v:.2f}",15,M.HUES[i-1] if i in (1,2) else INK,i<6,"mm")
    text(28,540,"Visual lookup always predicts. Suffix uses error on eight seen frames. Forced D always selects slot 2.",15,NOTE)
    text(28,575,"Both letters must be right on conflicting targets for each pair. Letters are scored at +7, food at +8.",15,NOTE)
    return p


def progress(data):
    p = Page()
    text = p.text
    if len(data.ticks)>4:
        return M.trajectory(data)
    if data.spare:
        title(p,data,"THE FIRST 6,000 TICKS","One spare   ·   visual forecasts","Can a new slot keep learning after recruitment?")
        text(28,106,"Slot 4 opens after 32 consecutive requests. Only its final request supplies a key and a training update.",15,NOTE)
    else:
        title(p,data,"THE FIRST 6,000 TICKS","Full bank   ·   visual forecasts","Can a writer protect D and still learn E?")
        text(28,106,"Fixed uses 0.5. Radius can require a closer match for high-error inputs. No new slots are available.",15,NOTE)
    xs = (171,253,332,412,493,577,665,760,874)
    for x,label in zip(xs,("Tick","D %","E %","A + D %","Food %","D + E %","Refused","Updates","E reads 2"),strict=True):
        text(x,147,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        for i,t in enumerate(data.ticks):
            y = 178+117*j+27*i
            if j%2:
                p.box(20,y-14,940,y+14,PALE)
            if not i:
                text(28,y,run.name,15,M.COLORS[j],True)
            row = run.scores[t]["Key"]
            scores = [f"{row['pct'][k]:.2f}" for k in ("D","E","joint","Discs","DE")]
            refused = int((run.path.chosen[:t]==REFUSED).sum())
            writes = int((run.writes[:t]<run.n).sum())
            vals = [tick(t),*scores,f"{refused:,}",f"{writes:,}",f"{row['choice']['E'][1]}/896"]
            for k,(x,v) in enumerate(zip(xs,vals,strict=True)):
                text(x,y,v,15,M.HUES[k-1] if k in (1,2) else INK,k<=2,"mm")
    if data.spare:
        r = data.runs[-1]
        start = r.path.start
        mature = first(start.keys>=32)
        text(28,410,"What happened to slot 4?",18,INK,True)
        if mature is not None and mature<len(r.writes):
            text(28,446,f"Key 32 arrived at tick {mature:,}. On the next tick the cutoff was {r.threshold[mature]:.4f} and the match was {r.similarity[mature]:.4f}.",15,NOTE)
            writes = int((r.writes[mature:]==3).sum())
            text(28,479,f"Through 6k, slot 4 received {start.keys[-1]-32:,} more keys and {writes:,} further updates.",16,INK,True)
        else:
            text(28,446,f"Slot 4 received {start.keys[-1]:,} keys in total.",15,NOTE)
        targets = "Visual targets    A + D ≥60%, D ≥80%, food ≥45% and E ≥80%. D + E is diagnostic."
    else:
        targets = "Retention targets    A + D ≥60%, D ≥80%, food ≥45%, D loss ≤2 points visually and forced. E target ≥80%."
    text(28,536,"Refusals and updates accumulate over time. E reads 2 counts E histories routed to D’s original slot.",15,NOTE)
    text(28,572,targets,15,NOTE)
    return p


def scenes(data):
    yield M.forecast(data,0),4*FPS
    windows = [(1,96),(482,529)]
    if data.spare:
        t = data.runs[-1].path.start.commit
        if t is not None and t>96 and not 482<=t<=529:
            windows.append((t-31,min(t+16,data.ticks[-1])))
    for start,end in sorted(windows):
        for t in range(start,end+1):
            yield event(data,t),1
    for t in data.ticks[1:]:
        yield M.forecast(data,t),3*FPS if len(data.ticks)==4 else FPS
    yield M.forecast(data,data.ticks[-1],0),3*FPS
    yield progress(data),10*FPS
    yield outcome(data),12*FPS


def render(out,letter,arms=DEFAULT,ticks=None,number=None,slack=0.):
    data = read(out,letter,arms,ticks,number,slack)
    pages = progress(data),outcome(data),M.forecast(data,data.ticks[-1])
    M.save(out,pages,scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--letter",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=DEFAULT)
    parser.add_argument("--ticks",nargs="+",type=int)
    parser.add_argument("--number",type=int)
    parser.add_argument("--slack",type=float,default=0.)
    render(**vars(parser.parse_args()))
