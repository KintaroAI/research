"""Task 00302. Separate private weight cost, forced learning and selection."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON, SAMPLES, choose
import cross_data
import cross_discs
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
import readme_images as P
from suffix_media import WORLDS, panel
from vectors_train import ARMS, PRIVATE, SAVES, WIDTH


COLORS = (TIE,GOOD,"#ae5c10")
X = (142,288,434,580,726,872)
CHECKS = (24000,48000,96000)


def targets():
    """The first board at ages zero and three, and the first open Discs clip."""
    truth = {}
    for w in WORLDS[:2]:
        cases = cross_data.exam(w)
        for a in (0,3):
            truth[w,a] = (cross_data.render(cases["history"][a,0,-1]),cross_data.render(cases["future"][a,0]))
    exam,e,t = cross_discs._recording(cross_discs.OPEN[0])
    clip = exam.frames[e[0],t[0]:t[0]+9]
    truth["Discs",0] = clip[0],clip[1:]
    return truth


def load(out):
    scores,clips,original = {},{},{}
    for arm in ARMS:
        for tick in SAVES:
            path = out/arm/f"test_{tick}"
            r = scores[arm,tick] = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as f:
                for w in WORLDS:
                    pair = f[w+"_sample"]
                    route = choose(f[w+"_loss"])
                    np.testing.assert_array_equal(route,f[w+"_choice"],strict=True)
                    np.testing.assert_array_equal(np.bincount(route,minlength=2),r["Auto"]["choice"][w])
                    for j,index in enumerate(SAMPLES[w]):
                        key = w,index//128
                        np.testing.assert_array_equal(original.setdefault(key,pair[0,j]),pair[0,j])
                        clips[arm,tick,key] = pair[1,j],int(route[index])
    return SimpleNamespace(scores=scores,clips=clips,original=original,truth=targets())


def stage(data,tick,age=3,step=None):
    p = Page()
    text = p.text
    text(28,26,"VM 00287    /    LEARNING D",13,GOOD,True)
    text(932,26,f"{tick:,} training ticks   ·   First board, age {age}   ·   First Discs clip",14,NOTE,True,"rm")
    text(28,65,f"How much can {PRIVATE:,} private values learn?",24,INK,True)
    text(28,102,f"Original stays frozen. Full trains all {WIDTH:,} values. Vectors and Random each train {PRIVATE/WIDTH:.3%} of them.",15,NOTE)
    for k,title in enumerate(("Last input","Original",*ARMS,"Truth")):
        text(X[k],139,title,16,COLORS[k-2] if 2<=k<=4 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 160+129*j
        key = w,0 if w=="Discs" else age
        h = HORIZON[w] if step is None else step
        last,truth = data.truth[key]
        text(28,y+26,w,17,INK,True)
        text(28,y+58,f"+{h}",16,NOTE,True)
        for x,im in ((X[0],last),(X[1],data.original[key][h-1]),(X[-1],truth[h-1])):
            panel(p,x,y,92,im)
        for k,arm in enumerate(ARMS):
            forecasts,chosen = data.clips[arm,tick,key]
            x = X[k+2]
            panel(p,x,y,92,forecasts[h-1],COLORS[k] if chosen else None)
            text(x,y+111,("Use original","Use trained")[chosen],14,COLORS[k] if chosen else NOTE,True,"mm")
    text(28,572,"A border marks a selected alternative. The lower error on observed frames 17–24 wins. Ties select Original.",15,NOTE)
    return p


def curves(p,data,top=0):
    text = p.text
    text(28,top+34,"Did the alternative learn D?",24,INK,True)
    for k,arm in enumerate(ARMS):
        x = 536+133*k
        p.box(x,top+26,x+14,top+40,COLORS[k])
        text(x+21,top+34,arm,15,NOTE,True)
    text(28,top+77,"Alone always uses the trained alternative. Routed chooses between it and Original for each test history.",15,NOTE)
    for i,(title,mode,key,goal) in enumerate((("D +7 alone","Second","D",80),("D +7 routed","Auto","D",80),
                                             ("Joint +7 routed","Auto","joint",60),("Food +8 routed","Auto","Discs",45))):
        x0 = 28+464*(i%2)
        y = top+274+210*(i//2)
        text(x0,y-151,title,17,INK,True)
        text(x0+429,y-151,f"{goal}% reference",14,NOTE,False,"rm")
        x = np.linspace(x0+45,x0+412,len(SAVES))
        for pct in (0,50,100):
            level = y-pct*1.19
            text(x0+36,level,f"{pct}%",12,NOTE,False,"rm")
            p.box(x[0],level,x[-1],level+.5,P.GRID)
        for u in np.arange(x[0],x[-1],8):
            p.box(u,y-1.19*goal,u+4,y-1.19*goal+.6,NOTE)
        for tick,u in zip(SAVES,x,strict=True):
            text(u,y+22,f"{tick//1000}k" if tick>=1000 else str(tick),12,NOTE,tick in CHECKS,"mm")
        for k,arm in enumerate(ARMS):
            series = [(round(u*2),round((y-1.19*data.scores[arm,t][mode]["pct"][key])*2))
                      for t,u in zip(SAVES,x,strict=True)]
            p.draw.line(series,COLORS[k],8-2*k,joint="curve")
            for u,v in series:
                r = 7-2*k
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=COLORS[k])
    text(28,top+547,"Routed targets apply at 24k, 48k and 96k. Final joint accuracy must be within ten points of Full.",15,NOTE)
    text(28,top+577,"Readings are evenly spaced. Joint needs both rules correct on conflicts. Food counts centers within two pixels.",14,NOTE)


def diagnosis(r):
    """Differences in percentage points on the same histories."""
    learned = r["Second"]["pct"]["D"]
    routed = r["Auto"]["pct"]["D"]
    gain = learned-r["First"]["pct"]["D"]
    if learned<80:
        finding = "Below 80% alone."
    elif routed<80:
        finding = "Routing drops D below 80%."
    else:
        finding = "Both D scores reach 80%."
    return f"D gain alone   {gain:+.2f} pts      Routing effect   {routed-learned:+.2f} pts      {finding}"


def summary(p,data,top=0):
    text = p.text
    text(28,top+34,"Private storage and results at 96k ticks",24,INK,True)
    text(28,top+74,"The original weights are shared. Counts below cover private float32 values and two Adam moments per value.",15,NOTE)
    for x,title in ((28,"Arm"),(194,"Values"),(365,"Weight bytes"),(535,"Moment bytes"),(655,"Which entries learn")):
        text(x,top+112,title,14,NOTE,True,"lm" if x in (28,655) else "mm")
    for k,arm in enumerate(ARMS):
        y = top+147+30*k
        n = WIDTH if arm=="Full" else PRIVATE
        text(28,y,arm,15,COLORS[k],True)
        for x,v in ((194,n),(365,4*n),(535,8*n)):
            text(x,y,f"{v:,}",15,INK,False,"mm")
        text(655,y,("All predictor parameters","All one-dimensional parameters","Fixed random entries")[k],14,INK)
    text(28,top+244,f"Each optimizer adds a clock. Totals exclude audit indices. Random’s {8*PRIVATE:,} index bytes can be rebuilt from seed 302.",14,NOTE)
    p.box(28,top+266,932,top+267,P.GRID)
    text(28,top+292,"Alternative use is the fraction of D histories that chose the trained view. The final four scores use routing.",15,NOTE)
    labels = ("D alone","Alternative use","A +7","D +7","Joint +7","Food +8")
    for j,title in enumerate(labels):
        text(181+139*j,top+331,title,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        y = top+365+k*30
        r = data.scores[arm,SAVES[-1]]
        usage = r["Auto"]["choice"]["D"]
        vals = (r["Second"]["pct"]["D"],100*usage[1]/sum(usage),
                *(r["Auto"]["pct"][key] for key in ("A","D","joint","Discs")))
        text(28,y,arm,15,COLORS[k],True)
        for j,v in enumerate(vals):
            text(181+139*j,y,f"{v:.2f}%",15,INK,True,"mm")
    for k,arm in enumerate(ARMS[1:],1):
        text(28,top+444+34*k,arm,15,COLORS[k],True)
        text(134,top+444+34*k,diagnosis(data.scores[arm,SAVES[-1]]),15,INK)
    text(28,top+568,"D gain compares the alternative to Original. Routing effect compares routed D accuracy to the alternative alone.",14,NOTE)


def scenes(data):
    for tick in SAVES:
        yield stage(data,tick),38
    for step in range(1,9):
        yield stage(data,SAVES[-1],step=step),7 if step<7 else 20
    yield stage(data,SAVES[-1],age=0),52
    for draw in (curves,summary):
        p = Page()
        draw(p,data)
        yield p,12*FPS


def render(out):
    data = load(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    p.image.paste(stage(data,SAVES[-1]).image)
    curves(p,data,600)
    summary(p,data,1200)
    for y in (600,1200):
        p.box(28,y,932,y+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(144,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(data):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
