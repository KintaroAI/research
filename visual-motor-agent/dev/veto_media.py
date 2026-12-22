"""Task 00335. Separate accepting data, changing parameters and making predictions."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import BAD, GOOD, FPS, INK, NOTE, PALE, SIZE, Page
from fourth_inputs import LENGTH, SAVES
from fourth_media import COURT, LATE, criteria, first_case, rate
from ongoing_media import tick
import readme_images as P
from steady_media import SLOTS
from suffix_media import panel
from veto_eval import fingerprint


REFUSED = 255
COLORS = (*SLOTS, "#694b9e")
HUES = ("#395795",GOOD)
# Fourth frame of the first letter board, first Breakout history.
SAMPLES = {"D":(384,1),COURT:(0,0)}


def accounting(chosen,written,opening,final):
    """Count admissions, actual writes, pauses and changed values per slot."""
    n = len(opening)
    if (n not in (3,4) or opening.shape!=final.shape or chosen.shape!=written.shape
            or not ((chosen<n)|(chosen==REFUSED)).all()
            or not ((written==n)|((written<n)&(chosen==written))).all()):
        raise ValueError("Invalid writer assignment")
    admissions = np.bincount(chosen[chosen<n], minlength=n)
    updates = np.bincount(written,minlength=n+1)[:n]
    changed = np.count_nonzero(opening!=final,axis=1)
    if np.any(changed[updates==0]):
        raise ValueError("Idle slot changed")
    return np.stack((admissions,updates,admissions-updates,changed),axis=1)


def control_scores(root,t):
    """Make the two original vm-00319 score files use the current format."""
    old,extra = (json.loads((root/f"{k}_{t}.json").read_text()) for k in ("test","extra"))
    result = {"Copy":extra["Copy"]}
    for method in extra:
        if method!="Copy":
            base,new = old[method],extra[method]
            result[method] = dict(pct=base["pct"],ball=new["ball"],paddle=new["paddle"],
                                  choice={**base["choice"],COURT:new["choice"]})
    return result


def sample(root,t,world,slot,values,legacy):
    if legacy:
        prefix = "test" if world=="D" else "extra"
        path = root/f"{prefix}_{t}.npz"
    else:
        path = root/"forecasts"/f"{fingerprint(values[slot])}.npz"
    with np.load(path) as f:
        data = f[world+"_sample"]
    if legacy:
        data = data[slot]
    result = data[SAMPLES[world][1]]
    if result.shape!=(8,64,64) or result.dtype!=np.uint8:
        raise ValueError("Incomplete sample")
    return result


def run_data(root,legacy=False):
    name = "Steady" if legacy else json.loads((root/"info.json").read_text())["arm"]
    with np.load(root/"selection.npz") as f:
        chosen = f["chosen"]
        if not legacy:
            np.testing.assert_array_equal(f["ticks"],SAVES)
        similarity = None if legacy else f["similarity"]
        routes = {w:f[w+"_route"] for w in SAMPLES}
    with np.load(root/"training.npz") as f:
        written = f["chosen"]
    if chosen.shape!=(LENGTH,):
        raise ValueError("Missing decisions")
    scores,clips = {},{}
    if not legacy:
        raw = json.loads((root/"scores.json").read_text())
    for i,t in enumerate(SAVES):
        with np.load(root/f"{t}.npz") as f:
            values = f["values"]
        if t==0:
            opening = values
        scores[t] = control_scores(root,t) if legacy else raw[str(t)]
        for w,(row,_) in SAMPLES.items():
            route = routes[w][i]
            np.testing.assert_array_equal(np.bincount(route,minlength=len(values)),scores[t]["Key"]["choice"][w])
            slot = int(route[row])
            clips[t,w] = slot,sample(root,t,w,slot,values,legacy)
    stats = accounting(chosen,written,opening,values)
    return SimpleNamespace(name=name,n=len(values),chosen=chosen,written=written,similarity=similarity,
                           stats=stats,width=values.shape[1],scores=scores,clips=clips)


def read(out,court,number=320):
    arms = (run_data(court/"Steady",True),run_data(out))
    frames = np.load(court/"frames.npy",mmap_mode="r")
    if frames.shape!=(LENGTH+31,64,64):
        raise ValueError("Missing the preceding 31 frames")
    history,future = first_case()
    d = cross_data.exam("D")
    truth = {COURT:(history[-1],future),
             "D":(cross_data.render(d["history"][3,0,-1]),cross_data.render(d["future"][3,0]))}
    return SimpleNamespace(arms=arms,frames=frames,truth=truth,number=number)


def title(p,data,section,detail,headline):
    p.text(28,25,f"VM {data.number:05}    /    {section}",14,GOOD,True)
    p.text(932,25,detail,15,NOTE,True,"rm")
    p.text(28,66,headline,24,INK,True)


def event(data,t):
    p = Page()
    text = p.text
    j = t-1
    trial = data.arms[1]
    title(p,data,"TRAINING DECISIONS",f"Breakout tick {t:,} of {LENGTH:,}","Can the writer decline an update?")
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        idx = j+31+offset
        panel(p,x,100,76,data.frames[idx],COLORS[2] if idx<31 else GOOD)
        text(x,198,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,228,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,228,"8 observed targets",15,INK,True,"rm")
    left = max(0,j-63)
    for x,label in ((28,"Policy"),(166,"Decision"),(299,"Slot"),(460,f"Ticks {left+1:,}–{t:,}"),(854,"Count")):
        text(x,267,label,14,NOTE,True)
    for k,arm in enumerate(data.arms):
        for r,path in enumerate((arm.chosen,arm.written)):
            y = 307+101*k+44*r
            text(28,y,arm.name,16,HUES[k],True)
            accepted = path[j]<arm.n
            state = (("Admit" if accepted else "Refuse"),("Update" if accepted else "Skip"))[r]
            text(166,y,state,15,INK if accepted else BAD,True)
            for m in range(arm.n):
                active = m==path[j]
                x = 282+m*43
                p.box(x-15,y-15,x+15,y+15,COLORS[m] if active else "#e0e6ed")
                text(x,y,str(m+1),15,"white" if active else NOTE,True,"mm")
            for pos in range(left,j+1):
                x = 809-5.5*(j-pos)
                slot = path[pos]
                p.box(x,y-13,x+4,y+13,COLORS[slot] if slot<arm.n else "#dce3eb")
            text(924,y,f"{(path[:t]<arm.n).sum():,}",16,INK,True,"rm")
    sim = trial.similarity[j]
    label = "No compatible slot" if sim==-1 else f"Best compatible cosine   {sim:.3f}"
    text(28,501,f"{trial.name}   ·   {label}    /    Cutoff 0.500",16,INK,True)
    text(932,501,f"Refusals so far    {(trial.chosen[:t]==REFUSED).sum():,}",16,INK,True,"rm")
    text(28,539,"Counts track admissions and updates separately. Gray means no slot. A refusal restarts the 32-choice wait.",14,NOTE)
    text(28,570,"First and last 64 ticks. Prediction uses a separate visual lookup, even when no slot accepts a write.",15,NOTE)
    return p


def forecast(data,t,h=8):
    p = Page()
    text = p.text
    title(p,data,"OPEN FORECASTS",f"After {t:,} Breakout ticks","Prediction continues independently of writing")
    text(28,104,"First court history and first D board on its fourth frame. Percentages cover all eligible open targets.",15,NOTE)
    xs = (191,399,612,825)
    for x,label in zip(xs,("Last input",*(a.name for a in data.arms),"Answer"),strict=True):
        text(x,145,label,16,INK,True,"mm")
    for y,w,step,size in ((171,COURT,h,152),(409,"D",7,132)):
        text(28,y+46,"Court" if w==COURT else "D",18,INK,True)
        text(28,y+77,f"+{step}",16,NOTE,True)
        if w==COURT:
            text(28,y+176,"Ball +8",14,NOTE,True)
            text(28,y+199,"Paddle +8",14,NOTE,True)
        last,future = data.truth[w]
        panel(p,xs[0],y,size,last)
        panel(p,xs[-1],y,size,future[step-1])
        for k,arm in enumerate(data.arms):
            slot,pixels = arm.clips[t,w]
            x = xs[k+1]
            panel(p,x,y,size,pixels[step-1],COLORS[slot])
            row = arm.scores[t]["Key"]
            if w==COURT:
                text(x,y+176,f"Slot {slot+1}   ·   {rate(row):.2f}%",14,HUES[k],True,"mm")
                text(x,y+199,f"{rate(row,'paddle'):.2f}%",14,HUES[k],True,"mm")
            else:
                text(x,y+156,f"Slot {slot+1}   ·   {row['pct']['D']:.2f}%",15,HUES[k],True,"mm")
    return p


def late_counts(arm):
    """The retention and acquisition criteria have independent pass counts."""
    checks = []
    opening = arm.scores[0]
    for t in SAVES:
        if t>=LATE:
            row = arm.scores[t]
            checks.append(criteria((row,row),(opening,opening)))
    return len(checks),sum(ok for _,ok in checks),sum(ok for ok,_ in checks)


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"OPEN ACCURACY (%)","Same 48,000 Breakout ticks","What does refusing an update protect?")
    text(28,100,"Visual lookup uses 24 observed frames. Fixed D forces slot 2. Joint requires both A and D on conflicts.",15,NOTE)
    text(28,159,"Tick",14,INK,True)
    for k,arm in enumerate(data.arms):
        center = 290+437*k
        text(center,129,f"{arm.name}    ·    {arm.n} slots",17,HUES[k],True,"mm")
        for j,label in enumerate(("D","Fixed D","Joint","Food","Ball","Paddle")):
            text(center+68*(j-2.5),159,label,14,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 185+24*i
        if t>=LATE:
            p.box(20,y-11,940,y+11,PALE)
        text(28,y,tick(t),14,INK,True)
        for k,arm in enumerate(data.arms):
            row = arm.scores[t]
            key = row["Key"]
            pct = key["pct"]
            values = (pct["D"],row["Second"]["pct"]["D"],pct["joint"],pct["Discs"],
                      rate(key),rate(key,"paddle"))
            for j,value in enumerate(values):
                x = 290+437*k+68*(j-2.5)
                emphasis = j in (0,5)
                text(x,y,f"{value:.2f}",14,HUES[k] if emphasis else INK,emphasis,"mm")
    p.box(507,119,508,465,P.GRID)
    text(28,487,"Passes",15,INK,True)
    for k,arm in enumerate(data.arms):
        n,retained,gained = late_counts(arm)
        text(290+437*k,487,f"Retention {retained}/{n}     Ball gain {gained}/{n}",16,HUES[k],True,"mm")
    text(28,525,"Each shaded test needs ≥60% joint, ≥80% D, ≥45% food and ≤2 points lost on D and Fixed D for retention.",14,NOTE)
    text(28,554,"Ball accuracy at +8 must gain at least two points over both its opening value and copying the last frame.",14,NOTE)
    text(28,581,"The two checks are separate. A model can retain an old skill while learning little about the new world.",14,NOTE)
    return p


def exposure(data):
    p = Page()
    text = p.text
    title(p,data,"ADMISSIONS AND WEIGHTS","Steady is the vm-00319 control","Which slots actually changed?")
    trial = data.arms[1]
    refused = (trial.chosen==REFUSED).sum()
    text(28,104,f"{trial.name} declined {refused:,} of {LENGTH:,} windows. Admission and a training update are separate decisions.",15,NOTE)
    xs = (226,353,477,599,724,849)
    for x,name in zip(xs,("Admitted","Updated","Paused","Changed","Court reads","D reads"),strict=True):
        text(x,141,name,14,INK,True,"mm")
    for k,arm in enumerate(data.arms):
        routes = arm.scores[LENGTH]["Key"]["choice"]
        for j,row in enumerate(arm.stats):
            y = 170+27*(k*3+j)
            if k:
                p.box(20,y-12,940,y+12,PALE)
            text(28,y,arm.name,15,HUES[k],True)
            text(150,y,str(j+1),15,COLORS[j],True,"mm")
            values = (*row,routes[COURT][j],routes["D"][j])
            for x,value in zip(xs,values,strict=True):
                text(x,y,f"{value:,}",15,INK,x in (353,599),"mm")
    text(150,141,"Slot",14,INK,True,"mm")
    text(28,364,f"Changed counts private values differing from the start out of {trial.width:,} per slot. Reads are final visual choices.",14,NOTE)
    p.box(28,384,932,385,P.GRID)
    text(28,410,"Final visual scores",17,INK,True)
    xs = (211,338,468,598,734,871)
    targets = trial.scores[LENGTH]["Key"]
    labels = ("A %","Poison %","Ball hits","Ball misses","Paddle hits","Missed paddle")
    for x,label in zip(xs,labels,strict=True):
        text(x,442,label,14,NOTE,True,"mm")
    for k,arm in enumerate(data.arms):
        row = arm.scores[LENGTH]["Key"]
        values = [f"{row['pct'][w]:.2f}" for w in ("A","poison")]
        values += [f"{row[w][m]:,}" for w in ("ball","paddle") for m in ("hits","misses")]
        y = 474+31*k
        text(28,y,arm.name,16,HUES[k],True)
        for x,value in zip(xs,values,strict=True):
            text(x,y,value,15,INK,True,"mm")
    text(28,542,f"At +8 there are {targets['ball']['n']:,} eligible balls and {targets['paddle']['n']:,} paddles. Misses count undetected targets.",15,NOTE)
    text(28,572,"A hit requires a position within two pixels. A detected target farther away also fails the accuracy test.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),4*FPS
    for start in (1,LENGTH-63):
        for t in range(start,start+64):
            yield event(data,t),9 if t in (1,2,33) else 1
    for t in SAVES[1:-1]:
        yield forecast(data,t),FPS
    for h in range(1,9):
        yield forecast(data,LENGTH,h),FPS//2
    yield forecast(data,LENGTH),5*FPS
    yield exposure(data),10*FPS
    yield trajectory(data),11*FPS


def render(out,court,number=320):
    data = read(out,court,number)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(1800)
    for i,page in enumerate((trajectory(data),exposure(data),forecast(data,LENGTH))):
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
    render(**vars(parser.parse_args()))
