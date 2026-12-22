"""Task 00341. Compare two ways to make space for E inside three live slots."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import cross_data
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
from ongoing_media import tick
import readme_images as P
from suffix_media import panel
from synapse_eval import fingerprint, selection
import synapse_media as M
from veto_media import COLORS, REFUSED, title


ARMS = ("Lower","Higher")
WORLDS = ("A","D","E","Discs")
ROLES = ("A","D","Discs")


def direction(cal,name):
    """The ordering comes exclusively from pre-E calibration."""
    retire,survivor = cal["retire"],cal["survivor"]
    if (name not in ARMS or {retire,survivor}!={0,2}
            or not cal["ratio"][retire]<=cal["ratio"][survivor]
            or min(cal["samples"][k] for k in (0,2))<=0):
        raise ValueError("Wrong calibration order or missing samples")
    return (retire,survivor) if name=="Lower" else (survivor,retire)


def decisions(f,writes,cal,name):
    """Distinguish provisional targets, assignments and actual weight changes."""
    r,s = direction(cal,name)
    if (int(f["retire"]),int(f["survivor"]))!=(r,s):
        raise ValueError("Retirement differs from calibration")
    commit = int(f["commit"])
    chosen,asked,held = f["chosen"],f["requests"],f["held"]
    if (chosen.shape!=writes.shape or (held & (~asked|(chosen!=REFUSED))).any()
            or not ((writes==3)|((writes<3)&(writes==chosen))).all()):
        raise ValueError("Unrecorded assignment or premature update")
    i = commit-1
    if (not 31<=i<len(writes) or not held[i-31:i].all() or held[i]
            or not asked[i] or chosen[i]!=r or writes[i]!=r):
        raise ValueError("Missing 32-request commitment")
    # Count keys already in each center immediately before merging them.
    before = f["counts"][0]+np.bincount(chosen[:i][chosen[:i]<3],minlength=3)
    after = before.copy()
    after[s] += before[r]
    after[r] = 1
    end = after+np.bincount(chosen[commit:][chosen[commit:]<3],minlength=3)
    np.testing.assert_array_equal(end,f["counts"][-1])
    return SimpleNamespace(r=r,s=s,commit=commit,chosen=chosen,held=held,before=before,after=after,
                           refused=int(((chosen==REFUSED)&~held).sum()))


def add_examples(data,out,letter):
    """Augment the paired D/E examples with forecasts on the displaced skills."""
    a = cross_data.exam("A")
    data.pages["A",3] = cross_data.render(np.vstack((a["history"][3,0,[-15,-8,-1]],a["future"][3,0,6])))
    exam,e,s = cross_discs._recording(cross_discs.OPEN[0])
    data.pages["Discs",0] = exam.frames[e[0],s[0]+np.array([-14,-7,0,8])]
    for j,run in enumerate(data.runs):
        root = out/run.name if j else letter/"Steady"
        keys = selection(out,letter,run.name) if j else selection(letter,letter,"Steady")
        for t in data.ticks:
            with np.load(root/f"{t}.npz") as f:
                values = f["values"]
            for world,age,sample,h in (("A",3,1,7),("Discs",0,0,8)):
                choice = keys[t][world]
                counts = run.scores[t]["Key"]["choice"][world]
                np.testing.assert_array_equal(np.bincount(choice,minlength=run.n),counts)
                slot = int(choice[age*128])
                path = out/"forecasts"/f"{fingerprint(values[slot])}.npz" if j else root/f"test_{t}.npz"
                with np.load(path) as f:
                    clip = f[world+"_sample"]
                run.clips[t,world,age] = slot,(clip if j else clip[slot])[sample,h-1]


def read(out,letter,arms=ARMS,ticks=None):
    if tuple(arms)!=ARMS:
        raise ValueError("Compare Lower and Higher")
    data = M.read(out,letter,arms,ticks,number=326,same_writes=False)
    data.frames = np.load(letter/"frames.npy",mmap_mode="r")
    data.cal = json.loads((out/"calibration.json").read_text())
    for run in data.runs[1:]:
        with np.load(out/run.name/"selection.npz") as f:
            run.path = decisions(f,run.writes,data.cal,run.name)
    add_examples(data,out,letter)
    return data


def event(data,t):
    p = Page()
    text = p.text
    title(p,data,"AT CAPACITY",f"Tick {t:,} of E","Which slot is available to learn?")
    i = t-1
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        idx = i+31+offset
        panel(p,x,98,74,data.frames[idx],COLORS[2] if idx<31 else GOOD)
        text(x,194,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,228,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,228,"8 observed training targets",15,INK,True,"rm")
    for x,label in ((206,"Pending"),(363,"Key added"),(520,"Learning"),(764,"Live center roles")):
        text(x,269,label,15,NOTE,True,"mm")
    for j,run in enumerate(data.runs[1:]):
        a = run.path
        y = 317+j*105
        text(28,y,run.name,17,M.COLORS[j+1],True)
        for x,slot in ((206,a.r if a.held[i] else None),(363,a.chosen[i]),(520,run.writes[i])):
            for k in range(3):
                u = x+(k-1)*38
                p.box(u-16,y-16,u+16,y+16,COLORS[k] if slot==k else PALE)
                text(u,y,str(k+1),16,"white" if slot==k else NOTE,True,"mm")
        roles = list(ROLES)
        if t>=a.commit:
            roles[a.r],roles[a.s] = "E","A + Discs"
        for k,s in enumerate(roles):
            text(764+110*(k-1),y,f"{k+1}   {s}",14,COLORS[k],True,"mm")
        if t<a.commit:
            note = f"Existing predictors remain available. Slot {a.r+1} is the candidate for reuse."
        else:
            note = (f"Tick {a.commit}    Center {a.s+1} absorbed center {a.r+1} and kept its predictor. "
                    f"Slot {a.r+1} reset to base and began learning E.")
        text(28,y+39,note,15,INK)
    p.box(28,498,932,499,P.GRID)
    text(28,532,"Colored squares identify the slot at each step. Gray means no action. Predictions continue during the wait.",15,NOTE)
    text(28,571,"Only the 32nd consecutive request commits a key. Roles describe the merge. Readout can differ.",15,NOTE)
    return p


def forecast(data,t):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"After {t:,} ticks of E","Can three slots still predict all four worlds?")
    text(28,101,"First letter board at age 3 and first Discs history. Each slot number is the visual reader’s choice.",15,NOTE)
    xs = (160,296,444,583,722,871)
    for x,s in zip(xs,("−7","Last input","Full","Lower","Higher","Observed"),strict=True):
        text(x,137,s,15,INK,True,"mm")
    for i,world in enumerate(WORLDS):
        y = 158+i*108
        age = 0 if world=="Discs" else 3
        _,prior,last,right = data.pages[world,age]
        text(28,y+31,world,18,INK,True)
        text(28,y+61,"+8" if age==0 else "+7",15,NOTE,True)
        for x,frame in ((xs[0],prior),(xs[1],last),(xs[-1],right)):
            panel(p,x,y,78,frame,GOOD if x==xs[-1] else None)
        for x,run in zip(xs[2:-1],data.runs,strict=True):
            slot,frame = run.clips[t,world,age]
            panel(p,x,y,78,frame)
            p.box(x-35,y+88,x-24,y+99,COLORS[slot])
            text(x-17,y+94,f"Slot {slot+1}",14,COLORS[slot],True)
    return p


def comparison(data):
    p = Page()
    text = p.text
    t = data.ticks[-1]
    title(p,data,"SUBSTITUTION TEST","Three occupied slots   ·   no spare","Which predictor can its neighbor replace?")
    text(28,105,"Before E, each eligible probe compared the writer with its peer on one shared example before training.",15,NOTE)
    text(28,133,"Ratio = total peer loss / total writer loss. Lower reuses the lower-ratio slot. Higher reverses that choice.",15,NOTE)
    for j,run in enumerate(data.runs[1:]):
        a = run.path
        r,s = a.r,a.s
        x = 28+463*j
        p.box(x,161,x+440,310,PALE)
        text(x+15,187,f"{run.name}    ·    Retire slot {r+1} ({ROLES[r]})",17,M.COLORS[j+1],True)
        text(x+15,221,f"{data.cal['samples'][r]} probes      Ratio {data.cal['ratio'][r]:.4f}×",16,INK,True)
        text(x+15,255,f"Tick {a.commit}    Slot {s+1} keeps its weights and merges keys",15,INK)
        text(x+15,284,f"{a.before[s]:,} + {a.before[r]:,} = {a.after[s]:,}    ·    Slot {r+1} resets for E",15,NOTE)
    text(28,349,"Through the final tick",17,INK,True)
    text(932,349,f"{t:,} ticks of E",15,NOTE,True,"rm")
    xs = (190,297,414,541,660,788,903)
    labels = ("Pending","Refused","Updates","Reused","A reads","Discs reads","E reads")
    for x,s in zip(xs,labels,strict=True):
        text(x,387,s,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs[1:]):
        y = 424+38*j
        a = run.path
        c = run.scores[t]["Key"]["choice"]
        vals = (f"{a.held.sum():,}",f"{a.refused:,}",f"{(run.writes<3).sum():,}",f"{(run.writes==a.r).sum():,}",
                f"{c['A'][a.s]}/896",f"{c['Discs'][a.s]}/1024",f"{c['E'][a.r]}/896")
        text(28,y,run.name,16,M.COLORS[j+1],True)
        for x,v in zip(xs,vals,strict=True):
            text(x,y,v,15,INK,True,"mm")
    text(28,509,"Pending requests store no key. Reused counts updates to the reset predictor. Refused excludes pending.",15,NOTE)
    text(28,542,"A and Discs reads count histories sent to the merged center. E reads count histories sent to the reset slot.",15,NOTE)
    text(28,575,"The control Full keeps all three predictors and uses the original vm-00318 writer.",15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"AFTER REUSE",f"Visual accuracy (%)   ·   {data.ticks[-1]:,} ticks","Which skills survive the merger?")
    text(28,103,"Joint requires both A and D right where their letters disagree. Letters use +7. Food and poison use +8.",15,NOTE)
    late = [t for t in data.ticks if t>=24000]
    fields = ("A","D","E","joint","Discs","poison")
    for j,run in enumerate(data.runs[1:]):
        center = 289+433*j
        r = run.path.r
        text(center,145,f"{run.name}    ·    Slot {r+1} changes from {ROLES[r]} to E",16,M.COLORS[j+1],True,"mm")
        for x,label in zip(np.linspace(center-178,center+178,6),("A","D","E","Joint","Food","Poison"),strict=True):
            text(x,180,label,14,NOTE,True,"mm")
    text(28,180,"Tick",14,NOTE,True)
    step = 23 if late else 46
    for i,t in enumerate(data.ticks):
        y = 207+i*step
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        text(28,y,tick(t),14,INK,True)
        for j,run in enumerate(data.runs[1:]):
            center = 289+433*j
            pct = run.scores[t]["Key"]["pct"]
            for x,k in zip(np.linspace(center-178,center+178,6),fields,strict=True):
                color = GOOD if pct[k]>=M.FLOORS.get(k,0) else BAD
                text(x,y,f"{pct[k]:.2f}",14,color if k in M.FLOORS else INK,k in M.FLOORS,"mm")
    if not late:
        for j,run in enumerate(data.runs[1:]):
            ok = M.passes(run.scores[6000]["Key"]["pct"])
            text(289+433*j,412,"All targets met at 6k" if ok else "Below target at 6k",16,GOOD if ok else BAD,True,"mm")
    else:
        for j,run in enumerate(data.runs[1:]):
            n = sum(M.passes(run.scores[t]["Key"]["pct"]) for t in late)
            text(289+433*j,495,f"All targets met at {n}/{len(late)} late checks",16,GOOD if n==len(late) else BAD,True,"mm")
    text(28,536,"Green meets target    Joint ≥60%, D ≥80%, E ≥80%, food ≥45%. A and poison are separate diagnostics.",15,NOTE)
    text(28,573,"Sustained success requires all four targets at each of seven checks from 24k through 48k.",15,NOTE)
    return p


def scenes(data):
    yield comparison(data),9*FPS
    yield forecast(data,0),4*FPS
    for t in range(1,97):
        yield event(data,t),1
    for t in data.ticks[1:]:
        hold = 4*FPS if len(data.ticks)==4 else FPS
        yield forecast(data,t),hold
    yield M.forecast(data,data.ticks[-1]),5*FPS
    yield trajectory(data),12*FPS
    yield comparison(data),6*FPS


def render(out,letter,arms=ARMS,ticks=None):
    data = read(out,letter,arms,ticks)
    pages = trajectory(data),comparison(data),forecast(data,data.ticks[-1])
    M.save(out,pages,scenes(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--letter",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=ARMS)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
