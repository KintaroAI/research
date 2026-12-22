"""Task 00334. What learns the court, and what remains of the three older skills?"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, HORIZON, choose
from assignment_media import boards, example
from competition_media import inventory
from draws_media import BAD, GOOD, FPS, INK, NOTE, PALE, SIZE, Page
import fourth_eval as E
import fourth_inputs as I
from ongoing_media import featured, passes, tick
import readme_images as P
from steady_media import SLOTS
from suffix_media import WORLDS, panel


LATE = 24000
COURT = "Breakout"
METHODS = ("Key","Auto",*FORCED,"Copy")


def rate(result,kind="ball"):
    return 100*result[kind]["hits"]/result[kind]["n"]


def criteria(row,opening):
    """Separate the two ball comparisons from the old-skill thresholds."""
    base,extra = row
    old,control = opening
    ball = rate(extra["Key"])
    progress = ball >= max(rate(control["Key"]),rate(extra["Copy"]))+2
    retained = passes(base["Key"]["pct"]) and all(
        old[method]["pct"]["D"]-base[method]["pct"]["D"]<=2 for method in ("Key","Second"))
    return progress,retained


def first_case():
    """The first regular history from the first open recording, independent of results."""
    exam,episodes,starts = E.recording(next(iter(E.FRAMES)))
    s = int(starts[0])
    frames = exam.frames[episodes[0],s-23:s+9]
    return frames[:24].copy(),frames[24:].copy()


def read(out):
    folder = out/"Steady"
    with np.load(folder/"training.npz") as f:
        writes = f["chosen"]
    with np.load(folder/"selection.npz") as f:
        proposals = f["chosen"]
        routes = {w:f[w+"_route"] for w in (*WORLDS,COURT)}
    frames = np.load(out/"frames.npy",mmap_mode="r")
    if frames.shape!=(I.LENGTH+31,64,64) or proposals.shape!=(I.LENGTH,):
        raise ValueError("Missing a writer or the preceding Discs history")
    counts = inventory(proposals,writes)
    scores,clips,old = {},{},{}
    for i,t in enumerate(I.SAVES):
        base,extra = [json.loads((folder/f"{prefix}_{t}.json").read_text()) for prefix in ("test","extra")]
        scores[t] = base,extra
        for w in routes:
            expected = extra["Key"]["choice"] if w==COURT else base["Key"]["choice"][w]
            np.testing.assert_array_equal(np.bincount(routes[w][i],minlength=3),expected)
        if extra["Copy"] != scores[0][1]["Copy"]:
            raise ValueError("Copy baseline changed")
        with np.load(folder/f"extra_{t}.npz") as f:
            suffix = choose(f["Breakout_loss"])
            np.testing.assert_array_equal(suffix,f["Breakout_choice"])
            samples = f["Breakout_sample"]
            if samples.shape!=(3,1,8,64,64) or samples.dtype!=np.uint8:
                raise ValueError("Missing first court example")
            clips[t] = int(routes[COURT][i,0]),int(suffix[0]),samples[:,0]
        if t in (0,I.LENGTH):
            old[t] = featured(example(folder,t,3),routes,i)
    history,future = first_case()
    return SimpleNamespace(frames=frames,proposals=proposals,writes=writes,counts=counts,
                           scores=scores,clips=clips,history=history,future=future,old=old,truth=boards())


def forecast(data,t,h=8):
    """Reveal the same first forecast as training progresses."""
    p = Page()
    text = p.text
    key,suffix,pixels = data.clips[t]
    extra = data.scores[t][1]
    text(28,25,"VM 00319    /    BREAKOUT",14,GOOD,True)
    text(932,25,f"After {t:,} training ticks    ·    Forecast +{h}",16,INK,True,"rm")
    text(28,64,"Can the selected slot follow the ball?",25,INK,True)
    text(28,101,"First open history. Copy holds the last frame. The visual key chooses a slot from 24 observed frames.",15,NOTE)
    images = (data.history[-9],data.history[-1],pixels[key,h-1],data.future[h-1])
    captions = ("Input −8","Last frame / copy",f"Key · slot {key+1}","Answer")
    for j,(label,frame) in enumerate(zip(captions,images,strict=True)):
        x = 131+232*j
        text(x,140,label,16,INK,True,"mm")
        panel(p,x,165,178,frame,SLOTS[key] if j==2 else None)
    p.box(28,369,932,370,P.GRID)
    for k in range(3):
        x = 96+151*k
        text(x,401,f"Slot {k+1}",15,SLOTS[k],True,"mm")
        panel(p,x,427,116,pixels[k,h-1],SLOTS[k])
    text(487,399,"All eligible targets at +8",17,INK,True)
    for j,name in enumerate(("Ball","Paddle")):
        text(746+132*j,435,name,15,NOTE,True,"mm")
    for i,(method,label) in enumerate((("Key","Visual key"),("Copy","Copy"))):
        y = 470+34*i
        text(487,y,label,16,INK,True)
        for j,kind in enumerate(E.KINDS):
            text(746+132*j,y,f"{rate(extra[method],kind):.2f}%",17,INK,i==0,"mm")
    text(487,549,f"Suffix chose slot {suffix+1} for this example.",15,NOTE)
    ball_reads = extra["Key"]["choice"][1]
    d_reads = data.scores[t][0]["Key"]["choice"]["D"][1]
    text(28,580,f"Visual lookup chose slot 2 on {ball_reads:,}/1,024 Breakout histories and {d_reads}/896 D histories.",15,NOTE)
    return p


def event(data,t):
    p = Page()
    text = p.text
    j = t-1
    text(28,26,"VM 00319    /    CONTINUOUS TRAINING",14,GOOD,True)
    text(932,26,f"Tick {t:,} of {I.LENGTH:,}",16,INK,True,"rm")
    text(28,69,"Which slot receives the update?",25,INK,True)
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        index = j+31+offset
        panel(p,x,104,84,data.frames[index],SLOTS[2] if index<31 else GOOD)
        text(x,211,"Now" if offset==0 else str(offset),14,NOTE,True,"mm")
    text(28,244,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,244,"8 observed targets",15,INK,True,"rm")
    left = max(0,j-63)
    text(28,291,"Decision",14,NOTE,True)
    text(217,291,"Active slot",14,NOTE,True,"mm")
    text(313,291,f"Ticks {left+1:,}–{t:,}",14,NOTE,True)
    text(932,291,"Totals by slot",14,NOTE,True,"rm")
    for k,(name,path) in enumerate((("Proposed",data.proposals),("Updated",data.writes))):
        y = 343+66*k
        text(28,y,name,17,INK,True)
        for n in range(3):
            x = 170+47*n
            active = n==path[j]
            p.box(x-18,y-18,x+18,y+18,SLOTS[n] if active else "#dde5eb")
            text(x,y,str(n+1),17,"white" if active else NOTE,True,"mm")
        for pos in range(left,j+1):
            x = 716-6.4*(j-pos)
            slot = path[pos]
            p.box(x,y-16,x+5,y+16,SLOTS[slot] if slot<3 else "#dce3eb")
        counts = np.bincount(path[:t],minlength=4)
        for n in range(3):
            text(775+65*n,y,f"{counts[n]:,}",14,SLOTS[n],True,"mm")
    text(28,473,"Slot 1 learned A, slot 2 learned D and slot 3 learned Discs. All three can still change.",16,INK,True)
    text(28,514,"Gray means no update. Steady learns only after the last 32 proposed writers agree.",15,NOTE)
    text(28,553,"First and last 64 training ticks. The first window begins with 31 Discs frames from the previous run.",15,NOTE)
    return p


def older(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00319    /    RETENTION",14,GOOD,True)
    text(932,26,"Visual lookup   ·   opening and final checkpoints",15,NOTE,True,"rm")
    text(28,69,"What happened to the older skills?",25,INK,True)
    text(28,105,"First letter board on its fourth frame and first Discs clip. Accuracy covers all eligible open targets.",15,NOTE)
    xs = (202,370,540,710,873)
    for x,label in zip(xs,("Last input","Before","After 48k","Answer","Change"),strict=True):
        text(x,144,label,16,INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 170+135*j
        age = 0 if w=="Discs" else 3
        last,future = data.truth[w,age]
        text(28,y+30,"Food" if w=="Discs" else w,18,INK,True)
        text(28,y+62,f"+{HORIZON[w]}",16,NOTE,True)
        panel(p,xs[0],y,92,last)
        panel(p,xs[3],y,92,future[HORIZON[w]-1])
        values = []
        for i,t in enumerate((0,I.LENGTH)):
            slot,pixels = data.old[t][w,age]
            values.append(data.scores[t][0]["Key"]["pct"][w])
            panel(p,xs[i+1],y,92,pixels,SLOTS[slot])
            text(xs[i+1],y+114,f"Slot {slot+1}   {values[-1]:.2f}%",14,INK,True,"mm")
        diff = values[1]-values[0]
        text(xs[4],y+40,f"{diff:+.2f}",17,BAD if diff<0 else INK,True,"mm")
        text(xs[4],y+67,"points",14,NOTE,False,"mm")
    return p


def trajectory(data):
    p = Page()
    text = p.text
    opening = data.scores[0]
    copy = opening[1]["Copy"]
    text(28,26,"VM 00319    /    FOUR WORLDS, THREE SLOTS",14,GOOD,True)
    text(932,26,"Visual lookup    ·    open accuracy (%)",15,NOTE,True,"rm")
    text(28,66,"Can the learner add Breakout and keep its older skills?",24,INK,True)
    text(28,105,f"Ball at +8    ·    Starting accuracy {rate(opening[1]['Key']):.2f}%    ·    Copy {rate(copy):.2f}%    ·    Required gain ≥2 points over both",15,INK,True)
    xs = (123,203,283,366,452,537,622,706,789,877)
    names = ("A","D","Fixed D","A + D","Food","Poison","Ball","Misses","Paddle","Misses")
    text(28,144,"Tick",14,INK,True)
    for x,s in zip(xs,names,strict=True):
        text(x,144,s,14,NOTE,True,"mm")
    late = []
    for i,t in enumerate(I.SAVES):
        y = 172+26*i
        row = data.scores[t]
        base,extra = row
        if t>=LATE:
            status = criteria(row,opening)
            late.append(status)
            ok = all(status)
            p.box(20,y-12,940,y+12,PALE)
            p.box(20,y-10,24,y+10,GOOD if ok else BAD)
            text(76,y,"✓" if ok else "×",14,GOOD if ok else BAD,True,"mm")
        text(31,y,tick(t),14,INK,True)
        key = base["Key"]["pct"]
        old = [key["A"],key["D"],base["Second"]["pct"]["D"],key["joint"],key["Discs"],key["poison"]]
        values = [f"{value:.2f}" for value in old]
        for obj in E.KINDS:
            values.extend((f"{rate(extra['Key'],obj):.2f}",str(extra["Key"][obj]["misses"])))
        for x,value,name in zip(xs,values,names,strict=True):
            color = GOOD if name=="Ball" else SLOTS[1] if name in ("D","Fixed D") else INK
            text(x,y,value,15,color,color!=INK,"mm")
    n = len(late)
    text(28,496,f"Late passes    ·    Ball gain {sum(a for a,b in late)}/{n}     Retention {sum(b for a,b in late)}/{n}     Both {sum(map(all,late))}/{n}",17,INK,True)
    text(28,530,"Retention needs ≥60% A + D, ≥80% D and ≥45% food, with ≤2 points lost on D and on forced slot 2 D.",15,NOTE)
    text(28,557,"Crosses mark failed checks. Misses count undetected targets. A detected position over two pixels away",15,NOTE)
    text(28,580,"also fails the accuracy test. Ball and paddle use +8, letters use +7 and Discs uses +8.",15,NOTE)
    return p


def exposure(data):
    p = Page()
    text = p.text
    base,extra = data.scores[I.LENGTH]
    text(28,26,"VM 00319    /    TRAINING AND LOOKUP",14,GOOD,True)
    text(932,26,"48,000 ticks    ·    no replay",15,NOTE,True,"rm")
    text(28,66,"Which slot learned from the new world?",25,INK,True)
    xs = (217,338,457,578,700,799,893)
    titles = ("Proposed","Updated","Skipped","Longest","Court","D","Discs")
    for x,s in zip(xs,titles,strict=True):
        text(x,109,s,15,NOTE,True,"mm")
    for k,name in enumerate(("1    A","2    D","3    Discs")):
        y = 144+34*k
        text(28,y,"Slot "+name,16,SLOTS[k],True)
        readers = [extra["Key"]["choice"][k],*[base["Key"]["choice"][w][k] for w in ("D","Discs")]]
        for x,n in zip(xs,(*data.counts[:,k],*readers),strict=True):
            text(x,y,f"{n:,}",15,INK,x==338,"mm")
    text(28,251,"Longest counts consecutive proposals. The last three columns count final lookups for Breakout, D and Discs.",14,NOTE)
    p.box(28,276,932,277,P.GRID)
    text(28,307,"Final predictions at +8",19,INK,True)
    ball,paddle = (extra["Key"][k]["n"] for k in E.KINDS)
    text(932,307,f"Eligible positions    ·    {ball:,} ball    ·    {paddle:,} paddle",15,NOTE,True,"rm")
    xs = (212,345,468,610,743,870)
    for x,s in zip(xs,("Ball %","Hits","Misses","Paddle %","Hits","Misses"),strict=True):
        text(x,344,s,15,NOTE,True,"mm")
    for i,(method,name) in enumerate(zip(METHODS,("Visual key","Suffix","Slot 1","Slot 2","Slot 3","Copy"),strict=True)):
        y = 375+i*30
        if method=="Key":
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,name,15,INK,True)
        for j,kind in enumerate(E.KINDS):
            measure = extra[method][kind]
            values = (f"{rate(extra[method],kind):.2f}",str(measure["hits"]),str(measure["misses"]))
            for k,value in enumerate(values):
                text(xs[3*j+k],y,value,15,INK,i==0,"mm")
    text(28,567,"Suffix uses prediction error on visible frames. Each slot row forces that predictor. Copy holds the last input.",14,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),4*FPS
    first = np.flatnonzero(data.writes==1)
    first_d = int(first[0])+1 if len(first) else None
    for start in (1,I.LENGTH-63):
        for t in range(start,start+64):
            yield event(data,t),9 if t in (1,first_d) else 1
    for t in I.SAVES[1:-1]:
        yield forecast(data,t),FPS
    for h in range(1,9):
        yield forecast(data,I.LENGTH,h),FPS//2
    yield forecast(data,I.LENGTH),3*FPS
    yield older(data),6*FPS
    yield exposure(data),8*FPS
    yield trajectory(data),10*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(1800)
    for i,page in enumerate((trajectory(data),exposure(data),forecast(data,I.LENGTH))):
        chart.image.paste(page.image,(0,1200*i))
        if i:
            chart.box(28,600*i,932,600*i+1,P.GRID)
    image = chart.image.resize((960,1800),Image.Resampling.LANCZOS)
    path = out/"images"/"accuracy.png"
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
    parser.add_argument("--out",type=Path,required=True)
    render(parser.parse_args().out)
