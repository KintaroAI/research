"""Task 00330. Pause learning after a proposed writer changes, with the router still active."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, HORIZON
from assignment_media import boards
import cross_data
import cross_scores
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from folio_eval import decode
from ongoing_media import FIRST, MEASURES, SAVES, TITLES, passes, tick
from ongoing_train import CHECKPOINTS
import readme_images as P
from selective_media import first_difference, selected
from suffix_media import WORLDS, panel
from unbroken_media import COLORS, ordered
from unbroken_run import WORLDS as SOURCES


ARMS = ("All","Steady","Matched")
HUES = ("#375493",GOOD,"#974467")
SLOTS = ("#375493","#a03d64","#a25608")


def stable(chosen):
    """Check the last 32 proposals, including a shorter prefix at startup."""
    changes = np.r_[False,chosen[1:]!=chosen[:-1]]
    return np.convolve(changes,np.ones(31,dtype=int))[:len(chosen)]==0


def inventory(chosen,pure,updates,ends=CHECKPOINTS[1:]):
    """The writer is always selected, even when its optimizer skips a step."""
    np.testing.assert_array_equal(chosen,updates[0])
    np.testing.assert_array_equal(np.where(stable(chosen),chosen,3),updates[1])
    if not ((updates[2]==chosen)|(updates[2]==3)).all():
        raise ValueError("Random control reassigned a writer")
    start = 0
    for t in ends:
        stop = t-FIRST+1
        counts = [np.bincount(path[start:stop],minlength=4) for path in updates[1:]]
        np.testing.assert_array_equal(*counts)
        start = stop
    if start!=len(chosen):
        raise ValueError("Missing intervals")
    return np.array([[np.bincount(path[mask],minlength=4) for mask in (pure,~pure)] for path in updates])


def sample_index(folders,routes,scores,expected):
    hits = []
    for arm in ARMS[1:]:
        with np.load(folders[arm]/f"test_{SAVES[-1]}.npz") as f:
            images = f["D_pixels"][routes["D"][-1],np.arange(896)]
        labels,_ = decode(images.reshape(7,128,64,64),np.broadcast_to(np.arange(16),(7,128,16)))
        counts = (labels==expected).sum(-1).ravel()
        np.testing.assert_equal(counts.sum(),scores[arm,SAVES[-1]]["Key"]["D"]["correct"])
        hits.append(counts)
    return first_difference(*hits)


def read(out,prior,control):
    with np.load(prior/"stream.npz") as f:
        labels,_,pure = ordered(f,0)
    with np.load(prior/"routes.npz") as f:
        chosen = f["chosen"][0,2]
    folders = {"All":control/"Provisional","Steady":out/"Steady","Matched":out/"Matched"}
    scores,routes,updates = {},{},[]
    for arm,folder in folders.items():
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["chosen"],chosen)
            for w in WORLDS:
                values = f[w+"_route"]
                if arm=="All":
                    routes[w] = values
                np.testing.assert_array_equal(routes[w],values)
        with np.load(folder/"training.npz") as f:
            updates.append(f["chosen"])
        for i,t in enumerate(SAVES):
            row = json.loads((folder/f"test_{t}.json").read_text())
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w][i],minlength=3),row["Key"]["choice"][w])
            scores[arm,t] = row
    counts = inventory(chosen,pure,updates)
    targets = cross_scores.targets()
    index,different = sample_index(folders,routes,scores,targets["D"][1]["correct"])
    clips = {(a,t):selected(folder,t,i,routes,index) for a,folder in folders.items()
             for i,t in enumerate(SAVES)}
    truth = {"Discs":boards()["Discs",0]}
    hits = {}
    for w in ("A","D"):
        case = cross_data.exam(w)
        a,j = divmod(index,128)
        truth[w] = (cross_data.render(case["history"][a,j,-1]),cross_data.render(case["future"][a,j]))
        images = np.array([[clips[arm,t][w][1] for t in SAVES] for arm in ARMS])
        answer,_ = decode(images,np.broadcast_to(np.arange(16),(*images.shape[:2],16)))
        hits[w] = (answer==targets[w][1]["correct"][a,j]).sum(-1)
    return SimpleNamespace(labels=labels,pure=pure,chosen=chosen,updates=updates,counts=counts,
                           frames=np.load(prior/"frames.npy",mmap_mode="r"),
                           scores=scores,clips=clips,index=index,different=different,truth=truth,hits=hits)


def outcome(scores):
    rows = [[scores[a,t]["Key"]["pct"] for t in SAVES[-3:]] for a in ARMS]
    means = np.array([[[r[m] for m in ("D","joint")] for r in arm] for arm in rows]).mean(1)
    gains = means[1]-means[[0,2]]
    ok = [all(map(passes,arm)) for arm in rows]
    return means,gains,ok,bool(ok[1] and (gains[:,0]>=2).all())


def event(data,t):
    p = Page()
    text = p.text
    j = t-FIRST
    text(28,26,"VM 00315    /    SHARED WRITER",14,GOOD,True)
    text(932,26,f"Tick {t:,}    ·    "+("Pure window" if data.pure[j] else "Mixed window"),16,NOTE,True,"rm")
    text(28,68,"When does learning resume?",25,INK,True)
    run = 1
    while run<min(32,j+1) and data.chosen[j-run]==data.chosen[j]:
        run += 1
    text(930,68,f"Proposed slot {data.chosen[j]+1}    ·    {run} / 32 consecutive",17,INK,True,"rm")
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        panel(p,x,108,84,data.frames[t-1+offset],COLORS[data.labels[t-1+offset]])
        text(x,214,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,250,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,250,"8 targets   ·   ends in "+SOURCES[data.labels[t-1]],15,INK,True,"rm")
    text(28,293,"Policy",14,NOTE,True)
    text(230,293,"Update now",14,NOTE,True,"mm")
    left = max(0,j-63)
    text(329,293,f"Update slots    /    ticks {left+FIRST:,}–{t:,}",14,NOTE,True)
    text(932,293,"Total skips",14,NOTE,True,"rm")
    for k,name in enumerate(ARMS):
        y = 340+k*63
        path = data.updates[k]
        text(28,y,name,17,HUES[k],True)
        for n in range(3):
            x = 183+47*n
            active = n==path[j]
            p.box(x-18,y-18,x+18,y+18,SLOTS[n] if active else "#dde5eb")
            text(x,y,str(n+1),17,"white" if active else NOTE,True,"mm")
        for pos in range(left,j+1):
            x = 808-7.5*(j-pos)
            slot = path[pos]
            p.box(x,y-16,x+6,y+16,SLOTS[slot] if slot<3 else "#dce3eb")
        text(925,y,f"{(path[:j+1]==3).sum():,}",17,INK,True,"rm")
    first,random,resumed = opening(data.updates)
    onset = int(np.flatnonzero(data.labels==SOURCES.index("D"))[0]+1)
    text(28,522,f"Gray = skipped    ·    First Matched skip {random}    ·    D starts {onset}    ·    Steady pauses {first} and resumes {resumed}",15,INK,True)
    text(28,552,"Steady keeps routing through each 31-tick pause. Matched skips an equal number per slot",15,NOTE)
    text(28,576,"at random within each checkpoint interval. Only Matched needs future counts.",15,NOTE)
    return p


def forecasts(data,t):
    p = Page()
    text = p.text
    text(28,25,"VM 00315    /    OPEN FORECASTS",14,GOOD,True)
    text(932,25,f"History {data.index+1} of 896   ·   First Discs case",15,NOTE,True,"rm")
    text(28,65,f"After {t:,} training ticks",25,INK,True)
    title = ("First D case with unequal Steady and Matched glyph scores at 48k." if data.different
             else "No D case differs in glyph hits at 48k. First case shown.")
    text(28,101,title+" Percentages cover all open cases.",15,NOTE)
    for j,label in enumerate(("Last input",*ARMS,"Answer")):
        text(185+166*j,140,label,16,HUES[j-1] if 1<=j<=3 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 163+116*j
        last,future = data.truth[w]
        text(28,y+18,"Food" if w=="Discs" else w,17,INK,True)
        text(28,y+49,f"+{HORIZON[w]}",16,NOTE,True)
        slot = data.clips["All",t][w][0]
        text(28,y+76,f"Slot {slot+1}",14,NOTE,True)
        panel(p,185,y,82,last)
        panel(p,849,y,82,future[HORIZON[w]-1])
        for k,arm in enumerate(ARMS):
            x = 351+k*166
            panel(p,x,y,82,data.clips[arm,t][w][1],HUES[k])
            value = data.scores[arm,t]["Key"]["pct"][w]
            sample = f"{data.hits[w][k,SAVES.index(t)]}/16    " if w!="Discs" else ""
            text(x,y+100,sample+f"{value:.2f}%",14,HUES[k],True,"mm")
    p.box(28,513,932,514,P.GRID)
    for i,(method,label) in enumerate((("Key","Joint · visual key"),("Auto","Joint · suffix check"))):
        text(28,538+32*i,label,15,INK,True)
        for k,arm in enumerate(ARMS):
            value = data.scores[arm,t][method]["pct"]["joint"]
            text(351+166*k,538+32*i,f"{value:.2f}%",16,HUES[k],i==0,"mm")
    return p


def trajectory(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00315    /    VISUAL KEY LOOKUP",14,GOOD,True)
    text(932,26,"A first   ·   one 48,000-frame stream",15,NOTE,True,"rm")
    text(28,66,"Can a pause after a writer change protect D?",25,INK,True)
    text(28,101,"Percent correct. Joint requires both +7 answers on conflicts. Food and poison use +8. Green bars mark passes.",14,NOTE)
    text(28,161,"Ticks",14,INK,True)
    for k,name in enumerate(ARMS):
        x = 226+283*k
        text(x,132,name,17,HUES[k],True,"mm")
        for j,label in enumerate(TITLES):
            text(x-108+54*j,161,label,13,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 193+30*i
        if i>=len(SAVES)-3:
            p.box(23,y-14,937,y+14,PALE)
        text(28,y,tick(t),15,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]["Key"]["pct"]
            x = 226+283*k
            if passes(row):
                p.box(x-138,y-8,x-134,y+8,GOOD)
            for j,m in enumerate(MEASURES):
                text(x-108+54*j,y,f"{row[m]:.2f}",13,HUES[k] if j in (1,2) else INK,j in (1,2),"mm")
    for x in (367,650):
        p.box(x,122,x+1,414,P.GRID)
    means,gains,success,_ = outcome(data.scores)
    text(28,442,"Late D / joint",15,INK,True)
    for k,(d,joint) in enumerate(means):
        state = "Pass" if success[k] else "Fail"
        text(245+275*k,442,f"{d:.2f}   /   {joint:.2f}   ·   {state}",15,HUES[k],True,"mm")
    text(28,482,"Late means average the three shaded tests. Each test must reach ≥60% joint, ≥80% D and ≥45% food.",15,NOTE)
    text(28,514,"All reuses Provisional from vm-00310. Steady pauses 31 ticks at each writer change. Matched skips as",15,NOTE)
    text(28,540,"many updates per slot and interval at random. The routing keys and primary choices are identical.",15,NOTE)
    text(28,573,f"Steady’s late D change    ·    {gains[0,0]:+.2f} points vs All    ·    {gains[1,0]:+.2f} points vs Matched",16,INK,True)
    return p


def comparison(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00315    /    UPDATE COUNTS AND CONTROLS",14,GOOD,True)
    text(932,26,"Same writers and visual lookup",15,NOTE,True,"rm")
    text(28,67,"Which updates still cross a hidden switch?",24,INK,True)
    for x,s in ((278,"Pure updates by slot"),(596,"Mixed updates by slot"),(851,"All windows")):
        text(x,109,s,15,GOOD,True,"mm")
    xs = (181,278,375,505,596,687,799,898)
    for x,s in zip(xs,("1","2","3","1","2","3","Skipped","Trained"),strict=True):
        text(x,138,s,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        y = 169+32*k
        text(28,y,arm,16,HUES[k],True)
        counts = data.counts[k]
        for x,v in zip(xs,(*counts[:,:3].ravel(),counts[:,3].sum(),counts[:,:3].sum()),strict=True):
            text(x,y,f"{v:,}",15,INK,k==1,"mm")
    for x in (440,739):
        p.box(x,96,x+1,249,P.GRID)
    p.box(28,262,932,263,P.GRID)
    text(28,295,"Final D accuracy by readout",18,INK,True)
    text(932,295,"48,000 ticks   ·   percent correct",15,NOTE,True,"rm")
    for x,s in zip(xs,("Slot 1","Slot 2","Slot 3","Key D","Suffix D","Key joint","Suffix joint","Food"),strict=True):
        text(x,329,s,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        y = 358+32*k
        row = data.scores[arm,SAVES[-1]]
        text(28,y,arm,16,HUES[k],True)
        values = [row[m]["pct"]["D"] for m in (*FORCED,"Key","Auto")]
        values.extend([row[m]["pct"]["joint"] for m in ("Key","Auto")]+[row["Key"]["pct"]["Discs"]])
        for x,v in zip(xs,values,strict=True):
            text(x,y,f"{v:.2f}",15,INK,x in (505,687),"mm")
    _,gains,_,supported = outcome(data.scores)
    text(28,457,"Slots force one context on all D histories. Key is primary. Suffix uses the observed error of each context.",14,NOTE)
    text(28,488,f"Steady’s late joint change    ·    {gains[0,1]:+.2f} points vs All    ·    {gains[1,1]:+.2f} points vs Matched",16,INK,True)
    lost = data.counts[1,0,3]
    mixed = data.counts[1,1,:3].sum()
    total = data.counts[1,1].sum()
    text(28,521,f"Steady drops {lost:,} pure examples and still trains on {mixed:,} of {total:,} mixed examples. Labels are for scoring only.",15,NOTE)
    verdict = "Steady passes." if supported else "Steady falls short."
    text(28,562,verdict+"   Required all late passes and ≥2 points of mean D gain over both controls.",16,INK,True)
    return p


def opening(updates):
    """Show both first omissions and the first resumption in one time window."""
    first = [int(np.flatnonzero(path==3)[0]) for path in updates[1:]]
    resume = first[0]+int(np.flatnonzero(updates[1][first[0]:]!=3)[0])
    return tuple(t+FIRST for t in (*first,resume))


def scenes(data):
    landmarks = opening(data.updates)
    for t in range(max(FIRST,min(landmarks)-8),max(landmarks)+12):
        yield event(data,t),20 if t in landmarks else 1
    for t in SAVES:
        yield forecasts(data,t),3*FPS
    yield comparison(data),11*FPS
    yield trajectory(data),11*FPS


def render(out,prior,control):
    data = read(out,prior,control)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((trajectory(data),event(data,opening(data.updates)[2]),comparison(data))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (180,144,116,96,72,48):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size<200000:
            break
    else:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(data):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","prior","control"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
