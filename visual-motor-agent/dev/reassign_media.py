"""Task 00319. Follow the first pure correction and separate the two changes of writer."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, HORIZON
from assignment_media import boards, example
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from handoff_media import COLORS as SLOT_COLORS, SLOTS, window
import readme_images as P
from suffix_media import WORLDS, panel
from transition_inputs import FILMS, SAVES, render
from transition_media import DISPLAY, passes


ARMS = ("Guard","Patch","Radius")
COLORS = ("#9b405b","#3151a3",GOOD)
GOALS = {"joint":60,"D":80,"Discs":45}


def inventory(labels,paths):
    """Separate changes in single-rule and mixed windows, including the eight targets."""
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)==0
    if paths.shape!=(3,len(pure)) or (paths>=3).any():
        raise ValueError("Skipped or missing updates")
    guard,patch,radius = paths
    np.testing.assert_array_equal(patch,np.where(pure,radius,guard))
    np.testing.assert_array_equal(radius[pure],labels[23:-8][pure])
    counts = np.array([[np.bincount(path[mask],minlength=3) for mask in (pure,~pure)] for path in paths])
    changes = np.array([(guard!=patch).sum(),(patch!=radius).sum()])
    return counts,changes


def training(out,prior):
    counts = np.zeros((3,2,3),int)
    changes = np.zeros(2,int)
    demo = None
    for i in range(FILMS):
        with np.load(out/"inputs"/f"{i}.npz") as f,np.load(prior/"inputs"/f"{i}.npz") as g:
            labels = f["labels"]
            np.testing.assert_array_equal(labels,g["labels"])
            np.testing.assert_array_equal(f["sha256"],g["sha256"])
            paths = np.vstack((g["choices"][0],f["choices"]))
            block,change = inventory(labels,paths)
            counts += block
            changes += change
            if demo is None and change[0]:
                first = int(np.flatnonzero(paths[0]!=paths[1])[0])
                switch = int(np.flatnonzero(np.diff(labels[:first+1]))[-1]+1)
                frames = render(f["pages"],int(f["phase"]))
                np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),f["sha256"])
                demo = SimpleNamespace(film=i,labels=labels,choices=paths,scores=f["scores"],frames=frames,
                                       onset=switch,first=first+23-switch)
    if demo is None or counts[:,:,1].any():
        raise ValueError("Expected letter-only destinations and at least one pure correction")
    return demo,counts,changes


def read(out,prior,full):
    demo,counts,changes = training(out,prior)
    with np.load(full/"Guard"/"selection.npz") as f:
        routes = {w:f[w+"_route"][-1] for w in WORLDS}
    scores,images,diagnostics = {},{},{}
    for arm in ARMS:
        folder = prior/"All" if arm=="Guard" else out/arm
        for t in SAVES:
            row = json.loads((folder/f"test_{t}.json").read_text())
            scores[arm,t] = row["Key"]["pct"]
            diagnostics[arm,t] = [row[reader]["pct"][key] for reader,key in
                                  zip(("Auto",*FORCED),("joint","D","Discs","A"))]
            clips = example(folder,t,3)
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w],minlength=3),row["Key"]["choice"][w])
                for age in ((0,) if w=="Discs" else (0,3)):
                    candidates,_ = clips[w,age]
                    choice = routes[w][age*128]
                    images[arm,t,w,age] = candidates[choice,HORIZON[w]-1].copy()
                    if not t:
                        np.testing.assert_array_equal(images[arm,t,w,age],images["Guard",t,w,age])
    return SimpleNamespace(demo=demo,counts=counts,changes=changes,scores=scores,diagnostics=diagnostics,
                           images=images,truth=boards(),routes=routes)


def effects(scores):
    checks = [[scores[arm,t] for t in SAVES] for arm in ARMS]
    joint = np.array([[s["joint"] for s in row[-3:]] for row in checks])
    means = joint.mean(axis=1)
    delta = np.array([means[1]-means[0],means[2]-means[1],means[2]-means[0]])
    minimum = [min(s["D"] for s in row) for row in checks]
    hits = [sum(map(passes,row)) for row in checks]
    if delta[-1]<=-2:
        result = "Harm"
    elif delta[-1]<2:
        result = "Unresolved"
    elif hits[-1]<len(SAVES):
        result = "Missed a target"
    else:
        result = "Pass"
    return SimpleNamespace(means=means,delta=delta,minimum=minimum,hits=hits,result=result)


def event(demo,d):
    p = Page()
    text = p.text
    frame = demo.onset+d
    row = window(demo,frame)
    text(28,26,"VM 00304    /    FIRST SINGLE-RULE CORRECTION",13,GOOD,True)
    text(932,26,f"Film {demo.film+1}    ·    Decision {d:+d} frames from the change",15,NOTE,True,"rm")
    text(28,64,"When does each writer switch?",24,INK,True)
    text(932,64,"Mixed rules" if np.ptp(row.labels) else "Single rule",17,INK,True,"rm")
    for j,image in enumerate(demo.frames[frame-20:frame+9:4]):
        x = 78+112*j+(18 if j>=6 else 0)
        panel(p,x,100,83,image)
        text(x,204,"Now" if j==5 else f"{4*j-20:+d}",14,NOTE,True,"mm")
    text(28,245,"24 visible inputs    ·    Rules shown for review",15,INK,True)
    text(932,245,"8 later targets",15,INK,True,"rm")
    for i,label in enumerate(row.labels):
        x = 42+i*28+(8 if i>=24 else 0)
        c = SLOT_COLORS[label]
        p.box(x-12,268,x+12,294,c if i<24 else PALE)
        text(x,281,SLOTS[label],15,"white" if i<24 else c,True,"mm")
    text(28,330,"Guard uses raw distances to each center. Radius adjusts for how widely examples spread around each center.",14,NOTE)
    text(28,375,"Relative frame",14,NOTE,True)
    text(910,375,"Writer",14,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 410+39*j
        text(28,y,arm,16,INK,True)
        for k,delay in enumerate(DISPLAY):
            x = 165+15*k
            if not j and delay%10==0:
                text(x,375,f"{delay:+d}",13,NOTE,True,"mm")
            c = PALE if delay>d else SLOT_COLORS[demo.choices[j,demo.onset+delay-23]]
            p.box(x-6,y-13,x+6,y+13,c)
        writer = row.choices[j]
        text(910,y,SLOTS[writer],17,SLOT_COLORS[writer],True,"mm")
    x0 = 165-15*DISPLAY.start-7
    p.box(x0-1,391,x0+1,507,INK)
    text(28,540,"Patch uses Radius for single-rule windows and Guard for mixed windows. Only Patch needs hidden boundaries.",14,NOTE)
    text(28,574,f"The first correction is at {demo.first:+d}. Updates occur eight frames after each decision.",16,INK,True)
    return p


def forecasts(data,t,age=3):
    p = Page()
    text = p.text
    text(28,25,"VM 00304    /    OPEN TEST",13,GOOD,True)
    text(932,25,f"First board, age {age}    ·    First Discs history",15,NOTE,True,"rm")
    text(28,65,f"After {t:,} training ticks",24,INK,True)
    text(28,104,"The same frozen visual keys choose each test slot across runs. Percentages cover all open histories.",15,NOTE)
    for j,title in enumerate(("Last input",*ARMS,"Answer")):
        text(188+166*j,144,title,16,COLORS[j-1] if 1<=j<=3 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 166+119*j
        a = age if w!="Discs" else 0
        last,future = data.truth[w,a]
        text(28,y+16,"Food" if w=="Discs" else w,16,INK,True)
        text(28,y+43,f"+{HORIZON[w]}",15,NOTE,True)
        text(28,y+70,"Slot "+SLOTS[data.routes[w][a*128]],15,NOTE,True)
        panel(p,188,y,84,last)
        panel(p,852,y,84,future[HORIZON[w]-1])
        for k,arm in enumerate(ARMS):
            x = 354+k*166
            panel(p,x,y,84,data.images[arm,t,w,a],COLORS[k])
            text(x,y+103,f"{data.scores[arm,t][w]:.2f}%",15,COLORS[k],True,"mm")
    p.box(28,523,932,524,P.GRID)
    text(28,559,"Joint across all conflicts",16,INK,True)
    for k,arm in enumerate(ARMS):
        text(354+k*166,559,f'{data.scores[arm,t]["joint"]:.2f}%',18,COLORS[k],True,"mm")
    return p


def trajectory(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00304    /    FROZEN VISUAL READOUT",13,GOOD,True)
    text(932,26,"Open histories    ·    Same slot in all runs",15,NOTE,True,"rm")
    text(28,65,"Do any of the three skills fall below target?",23,INK,True)
    text(28,103,"Joint requires both +7 answers on conflicting letters. Food is scored at +8. Shading marks the late readings.",14,NOTE)
    text(28,174,"Ticks",15,INK,True)
    for k,arm in enumerate(ARMS):
        x = 234+283*k
        text(x,142,arm,17,COLORS[k],True,"mm")
        for j,label in enumerate(("A","D","Joint","Food")):
            text(x-99+66*j,174,label,14,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 207+34*i
        if t in SAVES[-3:]:
            p.box(23,y-16,937,y+16,PALE)
        text(28,y,f"{t//1000}k" if t>=1000 else str(t),15,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            for j,metric in enumerate(("A","D","joint","Discs")):
                value = row[metric]
                x = 135+283*k+66*j
                missed = value<GOALS.get(metric,0)
                if missed:
                    p.box(x-30,y-14,x+30,y+14,"#ffdfbf")
                text(x,y,f"{value:.2f}",14,INK,j==2 or missed,"mm")
    stats = effects(data.scores)
    for k in (1,2):
        x = 234+283*k-141
        p.box(x,129,x+1,465,P.GRID)
    text(28,493,"Lowest D",15,INK,True)
    text(28,523,"Passed",15,INK,True)
    for k,arm in enumerate(ARMS):
        x = 234+283*k
        text(x,493,f"{stats.minimum[k]:.2f}%",16,COLORS[k],True,"mm")
        text(x,523,f"{stats.hits[k]}/{len(SAVES)} readings",15,INK,True,"mm")
    text(28,569,"Scores are percentages. Orange marks any miss on ≥60% joint, ≥80% D or ≥45% food.",15,NOTE,True)
    return p


def comparison(data):
    p = Page()
    text = p.text
    stats = effects(data.scores)
    text(28,26,"VM 00304    /    LEARNING THROUGH SWITCHES",13,GOOD,True)
    text(932,26,"32 previously seen films   ·   96,000 ticks   ·   No replay",14,NOTE,True,"rm")
    text(28,64,"Do corrected assignments improve later predictions?",23,INK,True)
    text(28,102,"Each training window contains 24 inputs and eight targets. A rule change anywhere in those 32 frames makes it mixed.",14,NOTE)
    cols = (208,341,477,607,739,874)
    for x,label in zip(cols,("Pure to A","Pure to D","Mixed to A","Mixed to D","Updates","Late joint")):
        text(x,142,label,14,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        pure,mixed = data.counts[j]
        y = 174+30*j
        text(28,y,arm,15,COLORS[j],True)
        values = [f"{v:,}" for v in (pure[2],pure[0],mixed[2],mixed[0],pure.sum()+mixed.sum())]
        for x,s in zip(cols,[*values,f"{stats.means[j]:.2f}%"]):
            text(x,y,s,15,INK,x==cols[-1],"mm")
    p.box(28,260,932,261,P.GRID)
    text(28,289,"Joint change in points    ·    Mean of 24k, 48k and 96k",18,INK,True)
    text(932,289,stats.result,18,GOOD if stats.result=="Pass" else INK,True,"rm")
    for i,(label,note) in enumerate((("Guard → Patch",f"{data.changes[0]:,} pure corrections"),
                                     ("Patch → Radius",f"{data.changes[1]:,} mixed changes"),
                                     ("Guard → Radius","Both steps together"))):
        x = 29+305*i
        p.box(x,314,x+289,396,PALE)
        text(x+10,337,label,15,INK,True)
        text(x+278,337,f"{stats.delta[i]:+.2f}",17,INK,True,"rm")
        text(x+10,372,note,15,NOTE)
    text(28,427,"Radius needs all eight passes plus a gain of two points over Guard. A two-point drop counts as harm.",15,NOTE)
    text(28,457,"The two steps are measured in this order only. Patch needs hidden boundaries and is a control.",14,NOTE)
    text(28,495,"Separate checks at 96k (%)",15,INK,True)
    for j,arm in enumerate(ARMS):
        text(442+200*j,495,arm,15,COLORS[j],True,"mm")
        values = data.diagnostics[arm,SAVES[-1]]
        text(442+200*j,531,f"{values[0]:.2f}",15,INK,True,"mm")
        text(442+200*j,566," / ".join(f"{v:.1f}" for v in values[1:]),15,INK,False,"mm")
    text(28,531,"Suffix choice, joint",14,NOTE,True)
    text(28,566,"Forced slots for D / food / A",14,NOTE,True)
    return p


def scenes(data):
    for d in DISPLAY:
        yield event(data.demo,d),3+(16 if d in (-1,0,4,data.demo.first) else 0)
    for t in SAVES:
        yield forecasts(data,t),2*FPS
    yield forecasts(data,SAVES[-1],0),2*FPS
    yield trajectory(data),10*FPS
    yield comparison(data),12*FPS


def render_media(out,prior,full):
    data = read(out,prior,full)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((comparison(data),trajectory(data),event(data.demo,DISPLAY[-1]))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (220,160,116,96,72,48):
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
    for key in ("out","prior","full"):
        parser.add_argument("--"+key,type=Path,required=True)
    render_media(**vars(parser.parse_args()))
