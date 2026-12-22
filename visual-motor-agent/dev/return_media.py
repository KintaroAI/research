"""Task 00342. Follow completed examples and forecasts as four worlds return."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import competition_inputs
import cross_data
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
from return_inputs import SAVES, WORLDS
from suffix_media import panel
from synapse_eval import fingerprint, selection
from synapse_media import COLORS as ARMCOLORS, FLOORS, passes, save
from veto_media import COLORS, REFUSED, title


ARMS = ("Three","Four")
SEEN = tuple(t for t in SAVES if t<=6000)
NEUTRAL = "#dce4eb"


def mixed(labels):
    """Every tick ends a 32-frame window. The preceding tail is entirely E."""
    if labels.ndim!=1 or not np.isin(labels,np.arange(4)).all():
        raise ValueError("Unexpected world code")
    full = np.pad(labels,(31,0),constant_values=WORLDS.index("E"))
    windows = np.lib.stride_tricks.sliding_window_view(full,32)
    return (windows!=labels[:,None]).any(1)


def counts(labels,chosen,writes,n):
    if (n not in (3,4) or chosen.shape!=labels.shape or writes.shape!=labels.shape
            or not ((chosen<n)|(chosen==REFUSED)).all()
            or not ((writes==n)|((writes<n)&(writes==chosen))).all()):
        raise ValueError("Invalid assignment trace")
    groups = np.where(mixed(labels),4,labels)
    # Rows are four pure worlds followed by all mixed windows.
    out = []
    for k in range(5):
        mask = groups==k
        per_slot = np.bincount(writes[mask],minlength=n+1)[:n]
        out.append((int(mask.sum()),int((chosen[mask]<n).sum()),int(per_slot.sum()),*per_slot))
    return np.array(out)


def examples():
    """The first board of each letter rule at age 3 and the first motion history."""
    pages = {}
    for world in ("A","D","E"):
        case = competition_inputs.exam() if world=="E" else cross_data.exam(world)
        pages[world] = cross_data.render(np.vstack((case["history"][3,0,[-8,-1]],case["future"][3,0,6])))
    exam,e,s = cross_discs._recording(cross_discs.OPEN[0])
    pages["Discs"] = exam.frames[e[0],s[0]+np.array([-7,0,8])]
    return pages


def run_data(out,name,ticks,labels):
    root = out/name
    with np.load(root/"selection.npz") as f:
        chosen = f["chosen"][:len(labels)]
        n = f["counts"].shape[1]
        if "held" in f and f["held"][:len(labels)].any():
            raise ValueError("Unexpected pending requests in a full bank")
    with np.load(root/"training.npz") as f:
        writes = f["chosen"][:len(labels)]
    stats = counts(labels,chosen,writes,n)
    keys = selection(out,out,name)
    scores,clips = {},{}
    for t in ticks:
        row = scores[t] = json.loads((root/f"score_{t}.json").read_text())
        with np.load(root/f"{t}.npz") as f:
            values = f["values"]
        for world in WORLDS:
            route = keys[t][world]
            np.testing.assert_array_equal(np.bincount(route,minlength=n),row["Key"]["choice"][world])
            index,j,h = (0,0,8) if world=="Discs" else (384,1,7)
            slot = int(route[index])
            with np.load(out/"forecasts"/f"{fingerprint(values[slot])}.npz") as f:
                clips[t,world] = slot,f[world+"_sample"][j,h-1]
    return SimpleNamespace(name=name,n=n,chosen=chosen,writes=writes,stats=stats,scores=scores,clips=clips)


def read(out,arms=ARMS,ticks=None,number=327,subtitle=None):
    if len(arms) not in (1,2) or len(set(arms))!=len(arms):
        raise ValueError("Show one or two distinct policies")
    if ticks is None:
        with np.load(out/arms[0]/"selection.npz") as f:
            ticks = list(map(int,f["ticks"]))
    ticks = tuple(ticks)
    if ticks not in (SEEN,SAVES):
        raise ValueError("Missing or out-of-order readings")
    frames = np.load(out/"frames.npy",mmap_mode="r")
    with np.load(out/"stream.npz") as f:
        labels = f["labels"][:ticks[-1]]
    if len(labels)!=ticks[-1] or len(frames)<ticks[-1]+31:
        raise ValueError("Missing recording or context tail")
    np.testing.assert_array_equal(labels,(np.arange(len(labels))//1000)%4)
    runs = [run_data(out,k,ticks,labels) for k in arms]
    return SimpleNamespace(number=number,subtitle=subtitle,runs=runs,ticks=ticks,labels=labels,frames=frames,
                           cases=examples(),mixed=mixed(labels))


def event(data,t):
    p = Page()
    text = p.text
    i = t-1
    world = WORLDS[data.labels[i]]
    title(p,data,"LIVE LEARNING",f"Tick {t:,}   ·   Visit {i//1000+1}   ·   {world}",
          "Which slot accepts the next example?")
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        pos = i+offset
        k = data.labels[pos] if pos>=0 else 3
        panel(p,x,98,76,data.frames[pos+31],GOOD if k==data.labels[i] else NOTE)
        text(x,194,WORLDS[k],14,INK,True,"mm")
    text(28,235,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,235,"8 observed targets",15,INK,True,"rm")
    left = max(0,i-63)
    for x,s in ((230,"Key added"),(407,"Update"),(663,f"Updates at ticks {left+1:,}–{t:,}"),(890,"Visit total")):
        text(x,277,s,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 326+j*75
        text(28,y,run.name,17,ARMCOLORS[j+1],True)
        for x,slot in ((230,run.chosen[i]),(407,run.writes[i])):
            for k in range(run.n):
                u = x+38*(k-(run.n-1)/2)
                p.box(u-16,y-16,u+16,y+16,COLORS[k] if k==slot else NEUTRAL)
                text(u,y,str(k+1),16,"white" if k==slot else NOTE,True,"mm")
        for pos in range(left,i+1):
            x = 811-4.65*(i-pos)
            k = run.writes[pos]
            p.box(x,y-14,x+3.6,y+14,COLORS[k] if k<run.n else NEUTRAL)
        text(890,y,f"{(run.writes[i//1000*1000:t]<run.n).sum():,}",18,INK,True,"mm")
    status = "Mixed window" if data.mixed[i] else f"All 32 frames from {world}"
    text(28,466,status,17,BAD if data.mixed[i] else GOOD,True)
    text(932,466,f"{world} frame {i%1000+1} of 1,000",16,INK,True,"rm")
    text(28,520,data.subtitle or "A gray row means no action. Learning needs 32 consecutive assignments to a slot.",15,NOTE)
    text(28,560,"Visit totals include mixed windows. World labels and changes are only shown to the viewer.",15,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    detail = "Opening" if t==0 else f"Tick {t:,}    ·    {WORLDS[data.labels[t-1]]} visit"
    title(p,data,"VISUAL FORECASTS",detail,"Do the old and new rules still work?")
    text(28,101,"First letter board at age 3 and first Discs history. Scores cover all examples. Discs uses food accuracy.",15,NOTE)
    xs = np.linspace(157,865,len(data.runs)+3)
    for x,s in zip(xs,("−7","Last input",*(r.name for r in data.runs),"Observed"),strict=True):
        text(x,137,s,15,INK,True,"mm")
    for i,w in enumerate(WORLDS):
        y = 158+i*108
        text(28,y+31,w,18,INK,True)
        text(28,y+61,"+8" if w=="Discs" else "+7",15,NOTE,True)
        for x,frame in zip((xs[0],xs[1],xs[-1]),data.cases[w],strict=True):
            panel(p,x,y,78,frame,GOOD if x==xs[-1] else None)
        for x,run in zip(xs[2:-1],data.runs,strict=True):
            slot,frame = run.clips[t,w]
            panel(p,x,y,78,frame)
            pct = run.scores[t]["Key"]["pct"][w]
            text(x,y+94,f"Slot {slot+1}   ·   {pct:.2f}%",14,COLORS[slot],True,"mm")
    return p


def centers(data):
    return (515,) if len(data.runs)==1 else (296,728)


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"RETURN TO LEARNING",f"Visual accuracy (%)   ·   {data.ticks[-1]:,} ticks",
          "What survives repeated visits?")
    text(28,102,"Each cycle lasts 4,000 ticks. A, Discs, D and E each run for 1,000. The learner sees no switch labels.",15,NOTE)
    fields = ("A","D","E","joint","Discs","poison")
    late = [t for t in data.ticks if t>=24000]
    text(28,169,"Tick",14,NOTE,True)
    for j,(center,run) in enumerate(zip(centers(data),data.runs,strict=True)):
        text(center,136,f"{run.name}    ·    {run.n} occupied slots",17,ARMCOLORS[j+1],True,"mm")
        for x,label in zip(np.linspace(center-174,center+174,6),("A","D","E","Joint","Food","Poison"),strict=True):
            text(x,169,label,14,NOTE,True,"mm")
    step = 22 if late else 42
    for i,t in enumerate(data.ticks):
        y = 197+i*step
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        if t in (1000,2000):
            p.box(20,y-8,24,y+8,NOTE)
        text(28,y,tick(t),14,INK,True)
        for center,run in zip(centers(data),data.runs,strict=True):
            pct = run.scores[t]["Key"]["pct"]
            for x,key in zip(np.linspace(center-174,center+174,6),fields,strict=True):
                color = GOOD if pct[key]>=FLOORS.get(key,0) else BAD
                text(x,y,f"{pct[key]:.2f}",14,color if key in FLOORS else INK,key in FLOORS,"mm")
    for center,run in zip(centers(data),data.runs,strict=True):
        n = sum(passes(run.scores[t]["Key"]["pct"]) for t in late)
        if late:
            text(center,513,f"All targets met at {n}/{len(late)} late checks",16,GOOD if n==len(late) else BAD,True,"mm")
        else:
            text(center,492,"6k screen only   ·   no late checks",15,NOTE,True,"mm")
    text(28,549,"Green meets target    Joint A + D ≥60%, D ≥80%, E ≥80%, food ≥45%. Late checks begin at 24k.",15,NOTE)
    text(28,578,"Marked rows end the first A and Discs visits. Joint needs both conflicting targets right at +7. Food uses +8.",14,NOTE)
    return p


def writers(data):
    p = Page()
    text = p.text
    title(p,data,"TRAINING DECISIONS","First cycle above   ·   totals over the full run below",
          "Who updates when the world changes?")
    # Five adjacent ticks per column. Every tick occupies one fifth of its height.
    for i,w in enumerate(WORLDS):
        text(238+198*i,112,w,15,INK,True,"mm")
    for j,run in enumerate(data.runs):
        y = 130+38*j
        text(28,y+14,run.name,15,ARMCOLORS[j+1],True)
        for i,block in enumerate(run.writes[:4000].reshape(-1,5)):
            x = 139+i*.99
            for k,slot in enumerate(block):
                p.box(x,y+5*k,x+.99,y+5*k+5,COLORS[slot] if slot<run.n else NEUTRAL)
    for i,c in enumerate((*COLORS,NEUTRAL)):
        x = 139+119*i
        p.box(x,210,x+14,224,c)
        text(x+23,217,"Skipped" if i==4 else f"Slot {i+1}",14,NOTE,True)
    text(932,217,"5 ticks per column",14,NOTE,False,"rm")
    xs = (268,373,479,583,686,787,886)
    for x,s in zip(xs,("Windows","Keys","Updates","Slot 1","Slot 2","Slot 3","Slot 4"),strict=True):
        text(x,262,s,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        for k,label in enumerate((*WORLDS,"Mixed")):
            y = 292+124*j+23*k
            if j%2:
                p.box(20,y-12,940,y+12,PALE)
            if not k:
                text(28,y,run.name,15,ARMCOLORS[j+1],True)
            text(145,y,label,14,NOTE,True)
            for h,x in enumerate(xs):
                count = run.stats[k,h] if h<run.stats.shape[1] else None
                color = COLORS[h-3] if h>=3 and count else INK
                text(x,y,"—" if count is None else f"{count:,}",14,color,h==2 or color!=INK,"mm")
    text(28,548,"World rows use 32 frames entirely inside one world. Mixed windows cross a switch, including the opening.",15,NOTE)
    text(28,578,"Keys count accepted examples. Slot columns count actual updates. Each five-tick column runs top to bottom.",14,NOTE)
    return p


def first_visits(data):
    p = Page()
    text = p.text
    title(p,data,"THE FIRST RETURN","Opening   →   A   →   Discs","Does motion accuracy recover when Discs returns?")
    text(28,103,"The same open Discs history at +8. Food percentages use the whole open set. Updates count all slots.",15,NOTE)
    for x,s in zip((218,405,592,798),("Opening","After A","After Discs","Observed"),strict=True):
        text(x,149,s,16,INK,True,"mm")
    for j,run in enumerate(data.runs):
        y = 175+174*j
        text(28,y+52,run.name,17,ARMCOLORS[j+1],True)
        for x,t in zip((218,405,592),(0,1000,2000),strict=True):
            slot,frame = run.clips[t,"Discs"]
            panel(p,x,y,104,frame)
            score = run.scores[t]["Key"]["pct"]["Discs"]
            text(x,y+125,f"Slot {slot+1}    {score:.2f}%",15,COLORS[slot],True,"mm")
            if t:
                num = int((run.writes[t-1000:t]<run.n).sum())
                text(x,y+150,f"{num:,} updates",14,NOTE,False,"mm")
        panel(p,798,y,104,data.cases["Discs"][-1],GOOD)
    text(28,539,"Visit totals include windows that straddle the change. Each forecast uses its own visual lookup.",15,NOTE)
    text(28,575,"A food hit requires a location within two pixels of the target eight frames ahead.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),3*FPS
    for start in (1,988,1988,2988,3988):
        for t in range(start,start+64):
            yield event(data,t),1
        if start==1:
            yield forecast(data,1000),2*FPS
        elif start==988:
            yield first_visits(data),6*FPS
    for t in data.ticks:
        if t>=3000:
            yield forecast(data,t),FPS if t==data.ticks[-1] else FPS//2
    yield writers(data),8*FPS
    yield trajectory(data),9*FPS


def render(out,arms=ARMS,ticks=None,number=327,subtitle=None):
    data = read(out,arms,ticks,number,subtitle)
    save(out,(trajectory(data),writers(data),first_visits(data)),scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    parser.add_argument("--number",type=int,default=327)
    parser.add_argument("--subtitle")
    render(**vars(parser.parse_args()))
