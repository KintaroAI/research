"""Task 00336. Follow a spare from its first request to its first eligible prediction."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import BAD, GOOD, FPS, INK, NOTE, PALE, SIZE, Page
from fourth_inputs import LENGTH, SAVES
from fourth_media import COURT, LATE, rate
from ongoing_media import tick
import readme_images as P
from suffix_media import panel
import veto_media as V


SPARE = 3
HUES = (*V.HUES,V.COLORS[SPARE])


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0])+1 if hits.size else None


def recruitment(chosen,written,requests,held):
    """A request does not imply an admitted key. Use the saved decisions to distinguish them."""
    if np.any(held & ~requests) or np.any(requests & (chosen!=SPARE)):
        raise ValueError("Unexpected pending request")
    commit = first(requests & ~held)
    if commit!=first(written==SPARE):
        raise ValueError("First slot 4 write must coincide with commitment")
    registered = np.where(held,V.REFUSED,chosen)
    keys = np.cumsum(registered==SPARE)
    proposal = np.arange(1,len(chosen)+1)
    streak = proposal-np.maximum.accumulate(np.where(requests,0,proposal))
    if commit is not None and streak[commit-1]!=32:
        raise ValueError("Commitment without a full request streak")
    d = first(written==1)
    early = commit is not None and commit<=500 and (d is None or d>commit)
    return SimpleNamespace(commit=commit,early=early,first_d=d,registered=registered,keys=keys,
                           requests=requests,held=held,streak=streak)


def read(out,court,veto):
    data = V.read(out,court,321)
    control,new = data.arms
    data.arms = (control,V.run_data(veto),new)
    with np.load(out/"selection.npz") as f:
        data.start = recruitment(new.chosen,new.written,f["requests"],f["held"])
        np.testing.assert_array_equal(f["counts"][:,SPARE],np.r_[0,data.start.keys][list(SAVES)])
    return data


def late(arm):
    total,retention,ball = V.late_counts(arm)
    paddle = sum(rate(arm.scores[t]["Key"],"paddle")>=70 for t in SAVES if t>=LATE)
    return total,retention,ball,paddle


def event(data,t):
    p = Page()
    text = p.text
    arm,start = data.arms[-1],data.start
    i = t-1
    V.title(p,data,"RECRUITING A SPARE",f"Breakout tick {t:,} of {LENGTH:,}",
            "When can slot 4 start learning?")
    for j,offset in enumerate(range(-28,1,4)):
        x = 80+j*111+(20 if j>=6 else 0)
        idx = i+31+offset
        panel(p,x,101,76,data.frames[idx],V.COLORS[2] if idx<31 else GOOD)
        text(x,199,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,233,"24 inputs    ·    every fourth frame shown",15,INK,True)
    text(932,233,"8 observed training targets",15,INK,True,"rm")
    left = max(0,i-63)
    for x,s in ((28,"Decision"),(222,"Active slot"),(396,f"Ticks {left+1:,}–{t:,}"),(819,"Slot 4 total")):
        text(x,275,s,14,NOTE,True)
    paths = (("Proposed",arm.chosen),("Key added",start.registered),("Updated",arm.written))
    for j,(name,path) in enumerate(paths):
        y = 318+55*j
        text(28,y,name,16,INK,True)
        for k in range(4):
            x = 194+46*k
            active = k==path[i]
            p.box(x-17,y-17,x+17,y+17,V.COLORS[k] if active else "#dde5eb")
            text(x,y,str(k+1),16,"white" if active else NOTE,True,"mm")
        for step in range(left,i+1):
            x = 798-6.4*(i-step)
            slot = path[step]
            p.box(x,y-13,x+5,y+13,V.COLORS[slot] if slot<4 else "#dce3eb")
        text(926,y,f"{(path[:t]==SPARE).sum():,}",16,INK,True,"rm")
    if start.requests[i]:
        state = f"Slot 4 requests    {start.streak[i]} / 32"
        state += "    ·    Waiting for the first routing key" if start.held[i] else "    ·    First routing key and first update"
    else:
        state = "Slot 4 is available for visual lookup." if start.keys[i] else "Slot 4 has no routing key yet."
    text(28,484,state,18,HUES[-1],True)
    text(28,529,"The first 31 requests leave the routing center empty. Only the current key is added on request 32.",15,NOTE)
    text(28,565,"Gray means no action. Visual lookup can use the spare only after commitment.",15,NOTE)
    return p


def forecast(data,t,h=8):
    p = Page()
    text = p.text
    V.title(p,data,"OPEN FORECASTS",f"After {t:,} ticks of Breakout","What changes when a spare is available?")
    text(28,103,"First Breakout history and first D board on its fourth frame. Percentages cover all eligible open targets.",15,NOTE)
    xs = (151,330,505,680,860)
    for x,s in zip(xs,("Last input",*(a.name for a in data.arms),"Answer"),strict=True):
        text(x,145,s,16,INK,True,"mm")
    for y,w,step,size in ((171,COURT,h,136),(395,"D",7,126)):
        text(18,y+38,"Court" if w==COURT else "D",16,INK,True)
        text(18,y+66,f"+{step}",16,NOTE,True)
        prev,actual = data.truth[w]
        panel(p,xs[0],y,size,prev)
        panel(p,xs[-1],y,size,actual[step-1])
        if w==COURT:
            text(28,y+160,"Ball +8",14,NOTE,True)
            text(28,y+185,"Paddle +8",14,NOTE,True)
        for k,arm in enumerate(data.arms):
            x = xs[k+1]
            sel,values = arm.clips[t,w]
            panel(p,x,y,size,values[step-1],V.COLORS[sel])
            key = arm.scores[t]["Key"]
            if w==COURT:
                text(x,y+160,f"Slot {sel+1}  ·  {rate(key):.2f}%",14,HUES[k],True,"mm")
                text(x,y+185,f"{rate(key,'paddle'):.2f}%",14,HUES[k],True,"mm")
            else:
                text(x,y+150,f"Slot {sel+1}  ·  {key['pct']['D']:.2f}%",14,HUES[k],True,"mm")
    text(28,581,"Each forecast uses the nearest committed center. The colored border shows which slot was selected.",14,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    arm = data.arms[-1]
    V.title(p,data,"VACANT    /    VISUAL LOOKUP","Open accuracy (%)","Can a fourth slot add Breakout without losing D?")
    text(28,101,"A + D requires both answers on conflicts. Fixed D forces slot 2. Each miss is an undetected target.",15,NOTE)
    xs = (118,202,284,363,448,533,620,706,791,882)
    titles = ("A","D","Fixed D","A + D","Food","Poison","Ball","Misses","Paddle","Misses")
    text(28,142,"Tick",14,INK,True)
    for x,s in zip(xs,titles,strict=True):
        text(x,142,s,14,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 171+i*26
        if t>=LATE:
            p.box(21,y-12,939,y+12,PALE)
        text(28,y,tick(t),14,INK,True)
        row = arm.scores[t]
        key = row["Key"]
        pct = key["pct"]
        values = [f"{n:.2f}" for n in (pct["A"],pct["D"],row["Second"]["pct"]["D"],
                                       pct["joint"],pct["Discs"],pct["poison"])]
        for obj in ("ball","paddle"):
            values.extend((f"{rate(key,obj):.2f}",str(key[obj]["misses"])))
        for x,s,value in zip(xs,titles,values,strict=True):
            color = V.COLORS[1] if s=="D" else HUES[-1] if s in ("Ball","Paddle") else INK
            text(x,y,value,15,color,color!=INK,"mm")
    n,r,b,z = late(arm)
    text(28,495,f"Late passes   ·   Retention {r}/{n}     Ball gain {b}/{n}     Paddle ≥70%   {z}/{n}",17,INK,True)
    text(28,531,"Each shaded test needs ≥60% joint, ≥80% D and ≥45% food, with ≤2 points lost on D and Fixed D.",15,NOTE)
    text(28,558,"Ball needs ≥2 points gained over opening and copying. Ball and paddle hits must be within two pixels at +8.",14,NOTE)
    text(28,582,"The paddle test is separate. It cannot substitute for the ball criterion.",14,NOTE)
    return p


def comparison(data):
    p = Page()
    text = p.text
    arm = data.arms[-1]
    V.title(p,data,"SLOT 4    /    VACANT","32 matching requests required","Did the spare receive updates before D did?")
    start = data.start
    commit = str(start.commit) if start.commit else "never"
    d = str(start.first_d) if start.first_d else "none"
    status = "Pass" if start.early else "Fail"
    text(28,102,f"First key and update at tick {commit}    ·    First write to D’s slot   {d}    ·    Recruitment by tick 500    {status}",15,INK,True)
    xs = (224,349,475,600,727,860)
    for x,s in zip(xs,("Proposed","Keys added","Updates","Changed","Court reads","D reads"),strict=True):
        text(x,142,s,14,NOTE,True,"mm")
    key = arm.scores[LENGTH]["Key"]
    for j,label in enumerate(("A","D","Discs","Spare")):
        y = 175+29*j
        if j==SPARE:
            p.box(20,y-13,940,y+13,PALE)
        text(28,y,f"{j+1}    {label}",16,V.COLORS[j],True)
        proposed,updated,_,changed = arm.stats[j]
        values = (proposed,int((start.registered==j).sum()),updated,changed,
                  key["choice"][COURT][j],key["choice"]["D"][j])
        for x,n in zip(xs,values,strict=True):
            text(x,y,f"{n:,}",15,INK,j==SPARE,"mm")
    text(28,304,f"Changed counts differences among {arm.width:,} private weights per slot. Reads are final visual choices.",15,NOTE)
    p.box(28,328,932,329,P.GRID)
    text(28,357,"Three policies on the same court",19,INK,True)
    text(931,357,"Final accuracy (%)   ·   late checks passed",15,NOTE,True,"rm")
    xs = (170,265,365,466,576,690,793,894)
    for x,s in zip(xs,("D","A + D","Food","Ball","Paddle","Retained","Ball gain","Pad ≥70%"),strict=True):
        text(x,395,s,14,NOTE,True,"mm")
    for i,variant in enumerate(data.arms):
        y = 429+32*i
        text(28,y,variant.name,16,HUES[i],True)
        row = variant.scores[LENGTH]["Key"]
        total,*passed = late(variant)
        values = [f"{row['pct'][w]:.2f}" for w in ("D","joint","Discs")]
        values.extend((f"{rate(row):.2f}",f"{rate(row,'paddle'):.2f}"))
        values.extend(f"{x}/{total}" for x in passed)
        for x,value in zip(xs,values,strict=True):
            text(x,y,value,15,INK,i==2,"mm")
    text(28,539,"Steady writes to a compatible slot after a pause. Veto can refuse. Vacant can also recruit the spare.",15,NOTE)
    text(28,572,f"Copying the last frame scores {rate(arm.scores[0]['Copy']):.2f}% ball and {rate(arm.scores[0]['Copy'],'paddle'):.2f}% paddle.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),4*FPS
    for start in (1,LENGTH-63):
        for t in range(start,start+64):
            yield event(data,t),9 if t in (1,2,32,33) else 1
    for t in SAVES[1:-1]:
        yield forecast(data,t),FPS
    for h in range(1,9):
        yield forecast(data,LENGTH,h),FPS//2
    yield forecast(data,LENGTH),4*FPS
    yield comparison(data),11*FPS
    yield trajectory(data),10*FPS


def render(out,court,veto):
    data = read(out,court,veto)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(1800)
    for i,page in enumerate((trajectory(data),comparison(data),forecast(data,LENGTH))):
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
    parser.add_argument("--court",type=Path,required=True)
    parser.add_argument("--veto",type=Path,required=True)
    render(**vars(parser.parse_args()))
