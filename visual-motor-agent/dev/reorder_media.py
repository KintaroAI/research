"""Task 00317. Compare episode writers and the same open readout across five runs."""
import argparse
from itertools import permutations
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON, ROWS
from assignment_media import boards, example
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from reorder_train import ARMS, SAVES
from suffix_media import panel
from surprise_train import ARMS as PRIOR, ENDS, PLAN, VISITS


RUNS = (*ARMS,*PRIOR)
BEFORE = ENDS[0]
AFTER = BEFORE+500
REQUIRED = tuple(t for t in SAVES if t>=BEFORE+24000)
TARGETS = {"joint":60,"D":80,"Discs":45}
COLORS = ("#3151a3",GOOD,"#9b436f")
BAD = "#9e3b18"


def failures(row):
    return "".join(code for (key,goal),code in zip(TARGETS.items(),"JDF") if row[key]<goal)


def agreement(path):
    """Best fixed one-to-one assignment across all five visits, for description only."""
    sources = np.array([world for world,_ in PLAN])
    groups = np.stack([np.bincount(path[sources==w],minlength=3) for w in ROWS])
    return max(int(groups[np.arange(3),p].sum()) for p in permutations(range(3)))


def offer(arm,path,scores,i=BEFORE//500):
    """Compare the best pre-update error against the previous writer's error."""
    previous,best = int(path[i-1]),int(scores[i].argmin())
    old,low = float(scores[i,previous]),float(scores[i,best])
    gain = 1-low/old if old else None
    if arm in ARMS:
        margin = {"Quarter":.25,"Half":.5}.get(arm)
        expected = best if margin is None or low<(1-margin)*old else previous
        if path[i]!=expected:
            raise ValueError("Observed assignment and improvement disagree")
    return SimpleNamespace(previous=previous,best=best,gain=gain,cost=scores[i],chosen=int(path[i]))


def comparison(scores,arm):
    passed = sum(not failures(scores[arm,t]) for t in REQUIRED)
    means = [np.mean([scores[method,t]["joint"] for t in ENDS[1:]]) for method in (arm,"Three")]
    difference = means[0]-means[1]
    return SimpleNamespace(passed=passed,mean=means[0],difference=difference,
                           transfer=passed==len(REQUIRED) and difference>=10)


def read(out,prior):
    paths,offers,images,scores = {},{},{},{}
    for arm in RUNS:
        folder = (out if arm in ARMS else prior)/arm
        with np.load(folder/"training.npz") as f:
            path = paths[arm] = f["chosen"]
            errors = f["scores"].sum(-1)
        if (path.shape!=(len(PLAN),) or path.dtype!=np.uint8 or path.max()>=3
                or errors.shape!=(len(PLAN),3) or not np.isfinite(errors).all()):
            raise ValueError("Invalid writer record")
        offers[arm] = offer(arm,path,errors)
        for t in SAVES:
            row = json.loads((folder/f"test_{t}.json").read_text())["Auto"]["pct"]
            if not all(0<=row[k]<=100 for k in ("A",*TARGETS)):
                raise ValueError("Invalid open score")
            scores[arm,t] = row
            clips = example(folder,t,3)
            for w in ROWS:
                forecasts,index = clips[w,0 if w=="Discs" else 3]
                images[arm,t,w] = forecasts[index,HORIZON[w]-1].copy(),index
    return SimpleNamespace(paths=paths,offers=offers,images=images,scores=scores,truth=boards())


def arrival(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00302    /    FIRST D EPISODE",13,GOOD,True)
    text(932,26,"240,000 → 240,500 ticks   ·   469 updates",15,NOTE,True,"rm")
    text(28,64,"Does another copy predict D well enough to take over?",23,INK,True)
    for i,frame in enumerate(cross_data.render(cross_data.episode(*PLAN[BEFORE//500])[3:24:4])):
        panel(p,104+150*i,93,90,frame)
        text(104+150*i,205,f"Frame {4*(i+1)}",14,NOTE,False,"mm")
    cols = (158,255,352,449,535,625,712,854)
    for x,s in zip(cols,("Copy 1","Copy 2","Copy 3","Previous","Best","Gain","Writer","Joint before → after")):
        text(x,249,s,14,NOTE,True,"mm")
    for j,arm in enumerate(RUNS):
        y = 282+33*j
        if arm=="Quarter":
            p.box(24,y-15,936,y+15,PALE)
        row = data.offers[arm]
        text(28,y,arm,15,INK,True)
        for k,value in enumerate(row.cost):
            text(cols[k],y,f"{value:.5f}",14,INK,k==row.best,"mm")
        for k,slot in ((3,row.previous),(4,row.best),(6,row.chosen)):
            text(cols[k],y,f"#{slot+1}",16,COLORS[slot],True,"mm")
        text(cols[5],y,"—" if row.gain is None else f"{row.gain:.2%}",14,INK,True,"mm")
        a,b = [data.scores[arm,t]["joint"] for t in (BEFORE,AFTER)]
        text(cols[7],y,f"{a:.2f}% → {b:.2f}%",14,INK,True,"mm")
    p.box(28,443,932,444,P.GRID)
    text(28,473,"Copies predict 17–24 from 1–16 before learning. Gain is the best error reduction over the previous writer.",15,NOTE)
    text(28,505,"Three takes the lowest error. Quarter requires more than 25% improvement to switch and Half requires over 50%.",14,NOTE)
    text(28,537,"Near uses visual similarity. Surprise adds an error alarm to the visual choice. Both are earlier runs.",15,NOTE)
    text(28,571,"At open tests all five choose the lowest error for each history, independently of the writer.",15,INK,True)
    return p


def snapshot(data,t):
    p = Page()
    text = p.text
    text(28,25,"VM 00302    /    OPEN FORECASTS",13,GOOD,True)
    text(932,25,f"{t:,} ticks",16,NOTE,True,"rm")
    visit = np.searchsorted(ENDS,t)
    title = f"Visit {visit+1}    /    {VISITS[visit][0]} training" if t else "Three identical copies"
    special = {BEFORE:"Before the first D visit",AFTER:"After one D episode",REQUIRED[0]:"First required reading",
               ENDS[-2]+500:"After one episode of returning D"}
    text(28,61,special.get(t,title),22,INK,True)
    text(932,61,"Forecast and chosen copy    ·    Joint accuracy below",14,NOTE,True,"rm")
    xs = (147,270,393,516,639,762,885)
    for x,s in zip(xs,("Last input",*RUNS,"Truth")):
        text(x,101,s,16,INK,True,"mm")
    for j,w in enumerate(ROWS):
        y = 125+j*115
        past,truth = data.truth[w,0 if w=="Discs" else 3]
        text(28,y+26,w,16,INK,True)
        text(28,y+57,f"+{HORIZON[w]}",15,NOTE,True)
        panel(p,xs[0],y,85,past)
        panel(p,xs[-1],y,85,truth[HORIZON[w]-1])
        for x,arm in zip(xs[1:],RUNS):
            frame,chosen = data.images[arm,t,w]
            panel(p,x,y,85,frame)
            score = data.scores[arm,t][w]
            text(x,y+100,f"#{chosen+1}   {score:.1f}%",14,COLORS[chosen],True,"mm")
    p.box(28,474,932,475,P.GRID)
    text(28,497,"Joint",15,INK,True)
    text(28,525,"Last writer",15,NOTE,True)
    for x,arm in zip(xs[1:],RUNS):
        score = data.scores[arm,t]["joint"]
        text(x,497,f"{score:.2f}%",16,INK,True,"mm")
        last = data.paths[arm][t//500-1] if t else None
        text(x,525,f"#{last+1}" if t else "—",15,COLORS[last] if t else NOTE,True,"mm")
    text(28,553,"First board three ticks after a change and first motion history. Copy numbers apply to these examples.",14,NOTE)
    text(28,579,"Scores cover every open history. Discs shows food. Joint requires both answers on conflicting letters.",14,NOTE)
    return p


def allocation(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00302    /    LEARNING AND RETENTION",13,GOOD,True)
    text(932,26,"One writer per 500 ticks    ·    1,632 episodes",15,NOTE,True,"rm")
    text(28,67,"Which copy learned each visit?",22,INK,True)
    for k,c in enumerate(COLORS):
        x = 591+118*k
        p.box(x,59,x+16,75,c)
        text(x+24,67,f"Copy {k+1}",15,c,True)
    bounds = np.array([0,*ENDS])/500
    dx = 602/len(PLAN)
    for a,b,(world,_,_) in zip(bounds,bounds[1:],VISITS):
        text(128+dx*(a+b)/2,107,world,14,NOTE,True,"mm")
    text(785,107,"Flips",14,NOTE,True,"mm")
    text(881,107,"Match",14,NOTE,True,"mm")
    for j,arm in enumerate(RUNS):
        y = 139+29*j
        text(28,y,arm,15,INK,True)
        path = data.paths[arm]
        edges = np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
        for a,b in zip(edges,edges[1:]):
            p.box(128+dx*a,y-9,128+dx*(b-1),y+9,COLORS[path[a]])
        text(785,y,str(len(edges)-2),15,INK,True,"mm")
        text(881,y,f"{agreement(path)/len(path):.2%}",15,INK,True,"mm")
    for mark in bounds[1:-1]:
        p.box(128+dx*mark,126,129+dx*mark,269,P.SURFACE)
    text(28,292,"Flips count writer changes. Match is the best one-to-one fit of copies to worlds after all five visits.",15,NOTE)
    p.box(28,316,932,317,P.GRID)
    text(28,348,"Which skills fell below target?",22,INK,True)
    text(932,348,f"{len(REQUIRED)} required readings from 264k   ·   Equal spacing",15,NOTE,True,"rm")
    bounds = [0,*[np.searchsorted(REQUIRED,t,side="right") for t in ENDS[1:]]]
    step = 806/len(REQUIRED)
    for i,(a,b) in enumerate(zip(bounds,bounds[1:])):
        text(128+step*(a+b)/2,385,VISITS[i+1][0],14,NOTE,True,"mm")
    for j,arm in enumerate(RUNS):
        y = 416+28*j
        text(28,y,arm,15,INK,True)
        for k,t in enumerate(REQUIRED):
            miss = failures(data.scores[arm,t])
            x = 128+step*k
            p.box(x,y-12,x+step-1,y+12,"#fce5d6" if miss else "#c8e8dd")
            if miss:
                text(x+step/2,y,miss,11,BAD,True,"mm")
    for mark in bounds[1:-1]:
        p.box(127+step*mark,399,129+step*mark,546,INK)
    text(28,571,"Green meets all targets. Letters mark misses    J   joint 60%       D   rule D 80%       F   food 45%.",15,NOTE,True)
    return p


def table(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00302    /    FIVE VISIT ENDS",13,GOOD,True)
    text(932,26,"Open scores (%)    ·    All readers select by prediction error",15,NOTE,True,"rm")
    text(28,64,"Which skills survive each change of world?",23,INK,True)
    xs = (258,409,560,711,862)
    for x,arm in zip(xs,RUNS):
        text(x,105,arm,16,INK,True,"mm")
    for i,t in enumerate(ENDS):
        y = 144+57*i
        text(28,y,VISITS[i][0],15,INK,True)
        text(28,y+22,f"{t//1000}k",14,NOTE)
        text(110,y,"A  /  D",14,NOTE,True)
        text(110,y+22,"J  /  F",14,NOTE,True)
        for x,arm in zip(xs,RUNS):
            row = data.scores[arm,t]
            fill = ("#fce5d6" if failures(row) else "#d7efe9") if t in REQUIRED else PALE
            p.box(x-73,y-15,x+73,y+37,fill)
            for j,(a,b) in enumerate((("A","D"),("joint","Discs"))):
                text(x,y+22*j,f"{row[a]:.2f}  /  {row[b]:.2f}",14,INK,j==1,"mm")
    for y,label in ((437,"Readings passed"),(463,"Mean joint"),(489,"vs Three (points)")):
        text(28,y,label,15,NOTE,True)
    for x,arm in zip(xs,RUNS):
        row = comparison(data.scores,arm)
        text(x,437,f"{row.passed}/{len(REQUIRED)}",15,INK,True,"mm")
        text(x,463,f"{row.mean:.2f}%",15,INK,True,"mm")
        text(x,489,f"{row.difference:+.2f}" if arm!="Three" else "—",15,INK,True,"mm")
    text(28,522,"J is joint. F is food. Green meets all three targets at that visit end. The mean uses the last four visit ends.",14,NOTE)
    text(28,548,"Transfer needs ≥60% joint, ≥80% D and ≥45% food at every reading from 264k plus ≥10 points over Three.",14,NOTE)
    for j,arm in enumerate(("Quarter","Half")):
        hit = comparison(data.scores,arm).transfer
        text(28+j*458,577,arm+(" met the transfer test" if hit else " missed the transfer test"),16,GOOD if hit else BAD,True)
    return p


def scenes(data):
    yield arrival(data),8*FPS
    for t in SAVES:
        yield snapshot(data,t),5+(17 if t in (0,*ENDS,AFTER,REQUIRED[0]) else 0)
    yield allocation(data),10*FPS
    yield table(data),11*FPS


def render(out,prior):
    data = read(out,prior)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((table(data),allocation(data),arrival(data))):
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
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior",type=Path,required=True)
    render(**vars(parser.parse_args()))
