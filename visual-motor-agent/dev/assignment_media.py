"""Task 00295. Show who learned each episode and what the pair can still predict."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import ROWS, SAMPLES, choose
from assignment_train import ARMS, SAVES, VISITS
import cross_data
import cross_discs
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
import readme_images as P
from suffix_media import COLORS, WORLDS, panel


LABELS = {"A":"A shift","D":"D substitution","Discs":"Discs"}
RULER = {**dict(zip(ARMS,(TIE,"#b56a0c",GOOD),strict=True)),"Informed":"#6e42aa"}
METRICS = (("A","A +7"),("D","D +7"),("joint","Joint +7"),("Discs","Food +8"),("poison","Poison +8"))
BOUNDS = np.r_[0,np.cumsum([n for _,_,n in VISITS])]
ENDS = 500*BOUNDS[1:]
NAMES = (*ARMS,"Informed")


def boards():
    """Preselected histories and targets. Labels are for the viewer only."""
    cases = {}
    for world in ("A","D"):
        sample = cross_data.exam(world)
        for age in (0,3):
            past = cross_data.render(sample["history"][age,0,-1])
            future = cross_data.render(sample["future"][age,0])
            cases[world,age] = past,future
    for age in (0,3):
        np.testing.assert_array_equal(cases["A",age][0],cases["D",age][0])
    exam,e,s = cross_discs._recording(cross_discs.OPEN[0])
    clip = exam.frames[e[0],s[0]:s[0]+9]
    cases["Discs",0] = clip[0],clip[1:]
    return cases


def example(folder,tick):
    """Only the Error arm supplies the videos. Check each choice against its loss."""
    result = {}
    with np.load(folder/f"test_{tick}.npz") as f:
        for world in WORLDS:
            losses = f[world+"_loss"]
            chosen = f[world+"_choice"]
            pixels = f[world+"_sample"]
            if (pixels.shape != (2,len(SAMPLES[world]),8,64,64) or pixels.dtype != np.uint8
                    or losses.shape != (2,ROWS[world],2)):
                raise ValueError("Invalid candidate forecasts")
            np.testing.assert_array_equal(chosen,choose(losses),strict=True)
            for age in ((0,3) if world!="Discs" else (0,)):
                index = age*128
                row = SAMPLES[world].index(index)
                result[world,age] = pixels[:,row],int(chosen[index])
    return result


def read(out):
    scores = {name:[] for name in NAMES}
    chosen = {}
    for arm in ARMS:
        folder = out/arm
        with np.load(folder/"training.npz") as f:
            a = f["chosen"]
        if a.shape != (BOUNDS[-1],) or not np.isin(a,(0,) if arm=="Single" else (0,1)).all():
            raise ValueError("Invalid training assignments")
        chosen[arm] = a
        for tick in SAVES:
            summary = json.loads((folder/f"test_{tick}.json").read_text())
            scores[arm].append(summary["Auto"]["pct"])
            if arm=="Error":
                scores["Informed"].append(summary["Informed"]["pct"])
    for readings in scores.values():
        if not all(0 <= row[k] <= 100 for row in readings for k,_ in METRICS):
            raise ValueError("Invalid percentages")
    clips = [example(out/"Error",tick) for tick in SAVES]
    return SimpleNamespace(chosen=chosen,scores=scores,clips=clips,truth=boards())


def assignment_bar(p,chosen,x,y,width,height,*,until=None):
    """Stack groups of 12 adjacent episodes. Hide future training when animating."""
    until = len(chosen) if until is None else until
    p.box(x,y,x+width,y+height,PALE)
    for a in range(0,until,12):
        b = min(a+12,until)
        left,right = x+width*a/len(chosen),x+width*b/len(chosen)
        frac = chosen[a:b].mean()
        mid = y+height*(1-frac)
        if frac<1:
            p.box(left,y,right,mid,COLORS[0])
        if frac>0:
            p.box(left,mid,right,y+height,COLORS[1])


def assignments(p,d):
    p.text(28,33,"Which copy received each episode?",24,INK,True)
    for i,name in enumerate(("First copy","Second copy")):
        x = 640+142*i
        p.box(x,25,x+15,40,COLORS[i])
        p.text(x+22,33,name,14,NOTE,True)
    p.text(28,75,"Each bar groups 12 episodes of 500 ticks. One assignment applies to all 469 updates in an episode.",15,NOTE)
    for j,(world,_,_) in enumerate(VISITS):
        left,right = 116+816*BOUNDS[j:j+2]/BOUNDS[-1]
        p.text((left+right)/2,112,f"{world} · {ENDS[j]//1000}k",13,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 132+40*j
        p.text(28,y+14,arm,15,INK,True)
        assignment_bar(p,d.chosen[arm],116,y,816,28)
        for pos in BOUNDS[1:-1]:
            x = 116+816*pos/BOUNDS[-1]
            p.box(x-1,y,x+1,y+28,P.SURFACE)
    p.text(28,273,"Single trains one copy. Random flips a coin. Error trains the copy with lower error on frames 17–24.",14,NOTE)


def curves(p,d,top=0):
    """Equal spacing between readings makes the first 500 ticks visible."""
    text = p.text
    text(28,top+33,"What skills remain?",24,INK,True)
    for j,name in enumerate(NAMES):
        x = 438+j*123
        p.box(x,top+25,x+15,top+40,RULER[name])
        text(x+23,top+33,name,14,NOTE,True)
    text(28,top+76,"Readings are evenly spaced. The first point after a switch is 500 ticks later. Dotted lines mark the targets.",15,NOTE)
    x = np.linspace(110,930,len(SAVES))
    marks = np.searchsorted(SAVES,np.r_[0,ENDS])
    for j,(a,b) in enumerate(zip(marks[:-1],marks[1:],strict=True)):
        text((x[a]+x[b])/2,top+114,LABELS[VISITS[j][0]],15,INK,True,"mm")
    for j,(metric,name,goal) in enumerate((("joint","Joint +7",60),("D","D +7",80),("Discs","Food +8",45))):
        y = top+245+135*j
        for v in (0,50,100):
            yy = y-v*1.06
            p.box(x[0],yy,x[-1],yy+.5,P.GRID)
            text(99,yy,f"{v}%",12,NOTE,False,"rm")
        for u in x[marks]:
            p.box(u-.5,y-106,u+.5,y,P.GRID)
        for u in np.arange(110,930,8):
            p.box(u,y-goal*1.06,u+4,y-goal*1.06+.7,NOTE)
        text(20,y-72,name,15,INK,True)
        # Show informed as a wider reference so overlaps with Error remain visible.
        for arm in ("Informed",*ARMS):
            series = [(round(2*u),round(2*(y-1.06*r[metric]))) for r,u in zip(d.scores[arm],x,strict=True)]
            p.draw.line(series,RULER[arm],10 if arm=="Informed" else 4,joint="curve")
            for u,v in series:
                r = 6 if arm=="Informed" else 4
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=RULER[arm])
    for i,t in zip(marks,[0,*ENDS],strict=True):
        text(x[i],top+543,f"{t//1000}k" if t else "0",13,NOTE,True,"rm" if i==marks[-1] else "mm")
    text(28,top+578,"Ticks at visit ends. Informed uses the test answers to select one copy of the Error pair per world.",14,NOTE)


def table(p,d,top=0):
    text = p.text
    text(28,top+34,"Accuracy at the end of each visit",24,INK,True)
    text(28,top+74,"Episodes show first / second copy counts. At test time both pairs choose afresh using the first 24 frames.",15,NOTE)
    columns = (453,554,655,763,874)
    for title,x in (("Visit",28),("Policy",157),("Episodes",301)):
        text(x,top+116,title,14,NOTE,True,"mm" if x==301 else "lm")
    for (_,title),x in zip(METRICS,columns,strict=True):
        text(x,top+116,title,14,NOTE,True,"mm")
    for j,(world,_,_) in enumerate(VISITS):
        i = SAVES.index(ENDS[j])
        base = top+152+j*94
        if j%2==0:
            p.box(22,base-15,938,base+75,PALE)
        text(28,base+12,LABELS[world],14,INK,True)
        text(28,base+42,f"{ENDS[j]//1000}k ticks",14,NOTE)
        for k,arm in enumerate(ARMS):
            y = base+k*29
            chosen = d.chosen[arm][BOUNDS[j]:BOUNDS[j+1]]
            second = int(chosen.sum())
            allocation = str(len(chosen)) if arm=="Single" else f"{len(chosen)-second} / {second}"
            text(157,y,arm,14,RULER[arm],True)
            text(301,y,allocation,14,INK,False,"mm")
            for (metric,_),x in zip(METRICS,columns,strict=True):
                value = d.scores[arm][i][metric]
                text(x,y,f"{value:.2f}%",14,INK,arm=="Error","mm")
    text(28,top+536,"Joint requires both answers on each of 13,349 A/D conflicts. Discs count centers within two pixels.",14,NOTE)
    text(28,top+569,"Joint ≥ 60%, D ≥ 80%, food ≥ 45% every visit end. Mean joint must beat both controls by 10 points.",15,INK,True)


def chart(path,d):
    p = Page(1500)
    assignments(p,d)
    curves(p,d,300)
    table(p,d,900)
    for y in (295,895):
        p.box(28,y,932,y+1,P.GRID)
    p.image.resize((960,1500),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized chart")


def snapshot(d,i,age=0,step=None):
    """Advance training in saved steps, or play all eight future frames at one step."""
    p = Page()
    text = p.text
    tick = SAVES[i]
    visit = np.searchsorted(ENDS,tick)
    world = VISITS[visit][0]
    latest = tick//500
    assignments = d.chosen["Error"]
    recent = assignments[BOUNDS[visit]:latest]
    second = int(recent.sum())
    text(28,26,f"VM 00280    /    ERROR PAIR     ·     READING {i+1} OF {len(SAVES)}",13,GOOD,True)
    text(932,26,f"{tick:,} training ticks",16,INK,True,"rm")
    title = f"Visit {visit+1}   /   {LABELS[world]}" if tick else "Two identical copies"
    text(28,62,title,24,INK,True)
    text(474,63,"Episodes this visit",15,NOTE,True)
    for j,(label,value) in enumerate((("First",len(recent)-second),("Second",second))):
        text(768+j*164,63,f"{label}   {value}",17,COLORS[j],True,"rm")
    assignment_bar(p,assignments,28,89,904,16,until=latest)
    for pos in BOUNDS[1:-1]:
        x = 28+904*pos/BOUNDS[-1]
        p.box(x-1,88,x+1,106,P.SURFACE)

    for j,name in enumerate(("Last input","First","Second","Selected","True future","All histories")):
        color = COLORS[j-1] if j in (1,2) else INK
        text(163+j*142,132,name,15,color,True,"mm")
    for j,w in enumerate(WORLDS):
        key = w,0 if w=="Discs" else age
        last,actual = d.truth[key]
        pair,winner = d.clips[i][key]
        horizon = 8 if w=="Discs" else 7
        t = (step if step is not None else horizon)-1
        y = 156+j*110
        text(28,y+28,w,19,INK,True)
        text(28,y+60,f"+{t+1}",18,NOTE,True)
        for k,image in enumerate((last,*pair[:,t],pair[winner,t],actual[t])):
            border = COLORS[winner] if k in (1+winner,3) else None
            panel(p,163+k*142,y,92,image,border)
        metric = "Food" if w=="Discs" else w
        text(873,y+28,f"{metric} +{horizon}",15,NOTE,True,"mm")
        text(873,y+60,f"{d.scores['Error'][i][w]:.2f}%",18,INK,True,"mm")
    text(28,495,f"First board, {age} ticks since change. First Discs clip. Borders mark best fit to frames 17–24. First wins ties.",15,NOTE)
    p.box(28,517,932,518,P.GRID)
    text(28,549,"Joint +7",19,INK,True)
    text(28,575,"All conflicts",14,NOTE)
    for j,name in enumerate(NAMES):
        x = 243+j*191
        text(x,544,name if name!="Informed" else "Informed (answers)",15,RULER[name],True,"mm")
        text(x,573,f"{d.scores[name][i]['joint']:.2f}%",17,INK,True,"mm")
    return p


def scenes(d):
    for i,tick in enumerate(SAVES):
        if tick in ENDS:
            for step in range(1,9):
                yield snapshot(d,i,step=step),3
        yield snapshot(d,i),30 if not tick else 22 if tick in ENDS else 10
    yield snapshot(d,len(SAVES)-1,age=3),44
    for draw in (curves,table):
        p = Page()
        draw(p,d)
        yield p,8*FPS


def render(out):
    d = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(out/"images"/"accuracy.png",d)
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(d):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
