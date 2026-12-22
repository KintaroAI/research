"""Task 00331. Check the same pause on the second 48k recording."""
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
from steady_media import SLOTS, stable
import readme_images as P
from selective_media import first_difference, selected
from suffix_media import WORLDS, panel
from unbroken_media import COLORS, ordered
from unbroken_run import WORLDS as SOURCES


ARMS = ("All","Steady")
HUES = ("#375493",GOOD)


def inventory(chosen,labels,pure,updates):
    """Use hidden labels to count exposures only. This recording has spaced changes."""
    np.testing.assert_array_equal(chosen,updates[0])
    np.testing.assert_array_equal(np.where(stable(chosen),chosen,3),updates[1])
    before,after = labels[FIRST-32:-31], labels[FIRST-1:]
    np.testing.assert_array_equal(before==after,pure)
    counts = np.zeros((2,3,3),int)
    for k,slots in enumerate(updates):
        keep = slots!=3
        np.add.at(counts[k],(before[keep],after[keep]),1)
    return counts


def sample_index(folders,routes,scores,expected):
    hits = []
    for arm in ARMS:
        with np.load(folders[arm]/f"test_{SAVES[-1]}.npz") as f:
            images = f["D_pixels"][routes["D"][-1],np.arange(896)]
        labels,_ = decode(images.reshape(7,128,64,64),np.broadcast_to(np.arange(16),(7,128,16)))
        counts = (labels==expected).sum(-1).ravel()
        np.testing.assert_equal(counts.sum(),scores[arm,SAVES[-1]]["Key"]["D"]["correct"])
        hits.append(counts)
    return first_difference(*hits)


def read(out,prior):
    with np.load(prior/"stream.npz") as f:
        labels,_,pure = ordered(f,0)
    with np.load(out/"All"/"selection.npz") as f:
        chosen = f["chosen"]
    folders = {a:out/a for a in ARMS}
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
    counts = inventory(chosen,labels,pure,updates)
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
    gains = means[1]-means[0]
    ok = [all(map(passes,arm)) for arm in rows]
    return means,gains,ok,bool(ok[1] and gains[0]>=2)


def event(data,t):
    p = Page()
    text = p.text
    j = t-FIRST
    text(28,26,"VM 00316    /    SECOND RECORDING",14,GOOD,True)
    text(932,26,f"Tick {t:,}    ·    "+("Pure window" if data.pure[j] else "Mixed window"),16,NOTE,True,"rm")
    text(28,68,"Writer change → 31-tick pause",25,INK,True)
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
        y = 348+k*68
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
    changes = np.flatnonzero(np.diff(data.labels[:t]))+2
    status = f"Last hidden change at {changes[-1]:,}" if changes.size else "No hidden change yet"
    text(28,475,status,16,INK,True)
    next_step = "Updating" if data.updates[1][j]!=3 else f"Paused   ·   {32-run} more matches needed"
    text(932,475,"Steady    /    "+next_step,16,GOOD,True,"rm")
    text(28,525,"Gray means no update. Routing continues every tick. Steady learns once the last 32 proposals agree.",15,NOTE)
    text(28,559,"At startup Steady uses all proposals so far. The hidden world labels are shown for analysis only.",15,NOTE)
    return p


def forecasts(data,t):
    p = Page()
    text = p.text
    text(28,25,"VM 00316    /    OPEN FORECASTS",14,GOOD,True)
    text(932,25,f"History {data.index+1} of 896   ·   First Discs case",15,NOTE,True,"rm")
    text(28,65,f"After {t:,} training ticks",25,INK,True)
    title = ("First D case with unequal glyph scores at 48k." if data.different
             else "All D cases tie in glyph hits at 48k. First case shown.")
    text(28,101,title+" Percentages cover all open cases.",15,NOTE)
    for j,label in enumerate(("Last input",*ARMS,"Answer")):
        text(204+207*j,140,label,16,HUES[j-1] if 1<=j<=2 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 163+116*j
        last,future = data.truth[w]
        text(28,y+18,"Food" if w=="Discs" else w,17,INK,True)
        text(28,y+49,f"+{HORIZON[w]}",16,NOTE,True)
        slot = data.clips["All",t][w][0]
        text(28,y+76,f"Slot {slot+1}",14,NOTE,True)
        panel(p,204,y,82,last)
        panel(p,825,y,82,future[HORIZON[w]-1])
        for k,arm in enumerate(ARMS):
            x = 411+k*207
            panel(p,x,y,82,data.clips[arm,t][w][1],HUES[k])
            value = data.scores[arm,t]["Key"]["pct"][w]
            sample = f"{data.hits[w][k,SAVES.index(t)]}/16    " if w!="Discs" else ""
            text(x,y+100,sample+f"{value:.2f}%",14,HUES[k],True,"mm")
    p.box(28,513,932,514,P.GRID)
    for i,(method,label) in enumerate((("Key","Joint · visual key"),("Auto","Joint · suffix check"))):
        text(28,538+32*i,label,15,INK,True)
        for k,arm in enumerate(ARMS):
            value = data.scores[arm,t][method]["pct"]["joint"]
            text(411+207*k,538+32*i,f"{value:.2f}%",16,HUES[k],i==0,"mm")
    return p


def trajectory(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00316    /    SECOND RECORDING",14,GOOD,True)
    text(932,26,"A first   ·   seed 321   ·   RTX 3090",15,NOTE,True,"rm")
    text(28,66,"Does waiting for a stable writer help on this stream?",24,INK,True)
    text(28,101,"Visual lookup accuracy (%). Joint requires both +7 answers on conflicts. Food and poison use +8.",15,NOTE)
    text(28,161,"Ticks",14,INK,True)
    for k,name in enumerate(ARMS):
        x = 310+420*k
        text(x,132,name,17,HUES[k],True,"mm")
        for j,label in enumerate(TITLES):
            text(x-156+78*j,161,label,14,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 193+30*i
        if i>=len(SAVES)-3:
            p.box(23,y-14,937,y+14,PALE)
        text(28,y,tick(t),15,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]["Key"]["pct"]
            x = 310+420*k
            if passes(row):
                p.box(x-195,y-8,x-190,y+8,GOOD)
            for j,m in enumerate(MEASURES):
                text(x-156+78*j,y,f"{row[m]:.2f}",15,HUES[k] if j in (1,2) else INK,j in (1,2),"mm")
    p.box(520,122,521,414,P.GRID)
    means,gains,success,ok = outcome(data.scores)
    text(28,445,"Late means",15,INK,True)
    for k,(d,joint) in enumerate(means):
        state = "Pass" if success[k] else "Fail"
        text(310+420*k,445,f"D {d:.2f}    ·    Joint {joint:.2f}    ·    {state}",16,HUES[k],True,"mm")
    text(28,480,"Green bars mark ≥60% joint, ≥80% D and ≥45% food. Steady must pass all three shaded tests.",15,NOTE)
    text(28,507,"It must also gain ≥2 points in mean D over All. Both runs use the same routing decisions.",15,NOTE)
    verdict = "Pass" if ok else "Fail"
    text(28,550,f"This recording    /    {verdict}      ·      Steady − All     D {gains[0]:+.2f} points     Joint {gains[1]:+.2f} points",17,INK,True)
    text(28,582,"These images were used to develop the router. The paired test repeats the same pause without retuning.",14,NOTE)
    return p


def comparison(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00316    /    TRAINING WINDOWS",14,GOOD,True)
    text(932,26,"32 frames each   ·   labels for scoring only",15,NOTE,True,"rm")
    text(28,66,"Which mixed examples still reach the model?",25,INK,True)
    for i,name in enumerate(("Change","All","Steady","Skipped")):
        text((28,245,350,455)[i],112,name,15,GOOD,True,"mm" if i else "lm")
    rows = [(2,0),(0,2),(2,1),(1,2),(0,1),(1,0)]
    for k,(a,b) in enumerate(rows):
        y = 147+30*k
        text(28,y,f"{SOURCES[a]} → {SOURCES[b]}",15,INK,True)
        total,kept = data.counts[:,a,b]
        for x,n in zip((245,350,455),(total,kept,total-kept),strict=True):
            text(x,y,f"{n:,}",16,INK,False,"mm")
    p.box(515,103,516,322,P.GRID)
    stats = data.counts
    pure = stats.trace(axis1=1,axis2=2)
    total = stats.sum((1,2))
    values = (total-pure,pure,total)
    for j,(key,counts) in enumerate(zip(("Mixed","Pure","All"),values,strict=True)):
        x = 588+140*j
        text(x,112,key,15,GOOD,True,"mm")
        text(x,149,f"{counts[0]-counts[1]:,}",23,INK,True,"mm")
        text(x,179,"skipped",14,NOTE,False,"mm")
    text(548,230,f"All applied {total[0]:,} updates.",17,HUES[0],True)
    text(548,266,f"Steady applied {total[1]:,} updates.",17,HUES[1],True)
    text(548,303,"No deferred updates or replay.",15,NOTE)
    p.box(28,339,932,340,P.GRID)
    text(28,372,"Final accuracy by readout",18,INK,True)
    text(932,372,"48,000 ticks   ·   percent correct",15,NOTE,True,"rm")
    xs = (174,273,372,485,585,700,823,910)
    for x,s in zip(xs,("Slot 1","Slot 2","Slot 3","Key D","Suffix D","Key joint","Suffix joint","Food"),strict=True):
        text(x,410,s,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        y = 447+37*k
        row = data.scores[arm,SAVES[-1]]
        text(28,y,arm,16,HUES[k],True)
        values = [row[m]["pct"]["D"] for m in (*FORCED,"Key","Auto")]
        values.extend([row[m]["pct"]["joint"] for m in ("Key","Auto")]+[row["Key"]["pct"]["Discs"]])
        for x,v in zip(xs,values,strict=True):
            text(x,y,f"{v:.2f}",16,INK,x in (485,700),"mm")
    text(28,537,"The first three columns force a single slot on all D histories. Key uses one visual lookup.",15,NOTE)
    text(28,567,"Suffix compares errors over the last eight visible frames. Food uses the primary Key lookup.",15,NOTE)
    return p


def openings(labels):
    return tuple(int(np.flatnonzero(labels==SOURCES.index(world))[0])+1 for world in ("D","Discs"))


def scenes(data):
    for onset in openings(data.labels):
        for t in range(onset-7,onset+53):
            yield event(data,t),1
    for t in SAVES:
        yield forecasts(data,t),3*FPS
    yield comparison(data),11*FPS
    yield trajectory(data),11*FPS


def render(out,prior):
    data = read(out,prior)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((trajectory(data),event(data,openings(data.labels)[0]+32),comparison(data))):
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
    for key in ("out","prior"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
