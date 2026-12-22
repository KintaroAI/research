"""Task 00309. Compare acquisition times for a fixed private parameter set."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON, SAMPLES, choose
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from rates import RATES
import readme_images as P
from suffix_media import WORLDS, panel
from vectors_media import CHECKS, targets
from vectors_train import PRIVATE, SAVES, WIDTH


ARMS = ("Full","Vectors","Triple","Ten")
RATE = {"Full":.00003,"Vectors":.00003,**RATES}
COLORS = {"Full":TIE,"Vectors":"#934772","Triple":GOOD,"Ten":"#3151a3"}


def read(out,parent):
    scores,clips,original = {},{},{}
    for arm in ARMS:
        for tick in SAVES:
            path = (out if arm in RATES else parent)/arm/f"test_{tick}"
            row = scores[arm,tick] = json.loads(path.with_suffix(".json").read_text())
            with np.load(path.with_suffix(".npz")) as f:
                for w in WORLDS:
                    pair = f[w+"_sample"]
                    route = choose(f[w+"_loss"])
                    np.testing.assert_array_equal(route,f[w+"_choice"],strict=True)
                    np.testing.assert_array_equal(np.bincount(route,minlength=2),row["Auto"]["choice"][w])
                    for j,index in enumerate(SAMPLES[w]):
                        key = w,index//128
                        np.testing.assert_array_equal(original.setdefault(key,pair[0,j]),pair[0,j])
                        clips[arm,tick,key] = pair[1,j],int(route[index])
    return SimpleNamespace(scores=scores,clips=clips,original=original,truth=targets())


def passed(p):
    return p["D"]>=80 and p["joint"]>=60 and p["Discs"]>=45


def acquisition(checks):
    """First success and first reading in an unbroken run of passes to 96k."""
    first = next((t for t in SAVES if checks[t]),None)
    held = next((t for i,t in enumerate(SAVES) if all(checks[s] for s in SAVES[i:])),None)
    return first,held


def label(t):
    return "—" if t is None else f"{t//1000}k" if t>=1000 else str(t)


def speed(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00294    /    LEARNING RATE",13,GOOD,True)
    text(932,26,"192 D episodes    ·    96,000 ticks    ·    No replay",15,NOTE,True,"rm")
    text(28,70,"How soon do all three scores stay above target?",24,INK,True)
    text(28,111,"Each cell shows D (top) and joint (bottom) in percent. Green requires ≥80% D, ≥60% joint and ≥45% food.",15,NOTE)
    text(28,153,"AdamW",15,NOTE,True)
    for i,t in enumerate(SAVES):
        text(178+80*i,153,label(t),15,INK if t in CHECKS else NOTE,t in CHECKS,"mm")
    text(821,153,"First",15,NOTE,True,"mm")
    text(902,153,"Held",15,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 202+66*j
        text(28,y-11,arm,17,COLORS[arm],True)
        text(28,y+13,f"{RATE[arm]:.5f}",14,NOTE)
        flags = {}
        for i,t in enumerate(SAVES):
            x = 178+80*i
            row = data.scores[arm,t]["Auto"]["pct"]
            flag = flags[t] = passed(row)
            p.box(x-38,y-30,x+38,y+30,"#d7efe9" if flag else PALE)
            text(x,y-12,f'{row["D"]:.2f}',15,GOOD if flag else INK,True,"mm")
            text(x,y+13,f'{row["joint"]:.2f}',15,INK,False,"mm")
        for k,value in enumerate(acquisition(flags)):
            text(821+81*k,y,label(value),16,COLORS[arm],True,"mm")
    text(28,459,"First marks the first pass. Held marks the first pass with no later failures. Required checks are in bold.",15,NOTE)
    text(28,501,"Gain over Vectors at 24k",16,INK,True)
    ref = data.scores["Vectors",24000]["Auto"]["pct"]
    for j,arm in enumerate(RATES):
        row = data.scores[arm,24000]["Auto"]["pct"]
        text(28+463*j,539,f'{arm}     D {row["D"]-ref["D"]:+.2f} pts     Joint {row["joint"]-ref["joint"]:+.2f} pts',16,COLORS[arm],True)
    text(28,578,f"Full learns {WIDTH:,} values. The other three train the same {PRIVATE:,} values at different rates.",15,NOTE)
    return p


def forecasts(data,tick,age=3,step=None):
    p = Page()
    text = p.text
    text(28,26,"VM 00294    /    OPEN FORECASTS",13,GOOD,True)
    text(932,26,f"First board, age {age}    ·    First Discs clip",15,NOTE,True,"rm")
    text(28,65,f"After {tick:,} ticks of D training",24,INK,True)
    text(28,103,"Original stays frozen. Full updates all weights. Vectors, Triple and Ten change only the same vector entries.",15,NOTE)
    xs = (130,258,386,514,642,770,898)
    for x,name in zip(xs,("Last input","Original",*ARMS,"Truth")):
        text(x,142,name,16,COLORS.get(name,INK),True,"mm")
    for j,w in enumerate(WORLDS):
        y = 165+130*j
        key = w,0 if w=="Discs" else age
        h = HORIZON[w] if step is None else step
        now,actual = data.truth[key]
        text(22,y+28,w,16,INK,True)
        text(22,y+59,f"+{h}",16,NOTE,True)
        for x,img in ((xs[0],now),(xs[1],data.original[key][h-1]),(xs[-1],actual[h-1])):
            panel(p,x,y,90,img)
        for x,arm in zip(xs[2:-1],ARMS):
            frames,use = data.clips[arm,tick,key]
            panel(p,x,y,90,frames[h-1],COLORS[arm] if use else None)
            text(x,y+111,"Use trained" if use else "Use Original",14,COLORS[arm] if use else NOTE,True,"mm")
    text(28,577,"Full through Ten show the trained forecasts. Borders mark lower error than Original on frames 17–24.",15,NOTE)
    return p


def detail(data):
    p = Page()
    text = p.text
    text(28,35,"Do the trained weights or the selector limit D?",24,INK,True)
    text(28,77,"D alone forces the trained predictor. Picks count histories using it out of 896 for A and D, 1,024 for Discs.",15,NOTE)
    text(28,119,"Tick",14,NOTE,True)
    text(99,119,"Arm",14,NOTE,True)
    xs = (234,324,414,502,589,679,849)
    for x,name in zip(xs,("D alone","A","D","Joint","Food","Poison","Picks A / D / Discs")):
        text(x,119,name,14,NOTE,True,"mm")
    for i,t in enumerate(CHECKS):
        y = 150+111*i
        if i!=1:
            p.box(22,y-14,938,y+97,PALE)
        text(28,y,label(t),15,INK,True)
        for j,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            text(99,y+27*j,arm,14,COLORS[arm],True)
            vals = [row["Second"]["pct"]["D"]]+[row["Auto"]["pct"][k] for k in ("A","D","joint","Discs","poison")]
            for k,(x,value) in enumerate(zip(xs,vals)):
                text(x,y+27*j,f"{value:.2f}%",14,INK,k in (2,3),"mm")
            picks = " / ".join(str(row["Auto"]["choice"][w][1]) for w in WORLDS)
            text(xs[-1],y+27*j,picks,14,INK,False,"mm")
    text(28,487,"Other scores use the selector. Joint needs both answers on +7 conflicts. Food and poison use +8.",15,NOTE)
    text(28,528,"96k joint vs Full",16,INK,True)
    full = data.scores["Full",96000]["Auto"]["pct"]["joint"]
    for i,arm in enumerate(ARMS[1:]):
        gap = data.scores[arm,96000]["Auto"]["pct"]["joint"]-full
        text(335+230*i,528,f"{arm}    {gap:+.2f} pts",16,COLORS[arm],True,"mm")
    text(28,573,"Passing requires all three targets at all three checks and a final joint score no more than 10 points below Full.",15,NOTE)
    return p


def scenes(data):
    for tick in SAVES:
        yield forecasts(data,tick),36 if tick!=24000 else 60
    for step in range(1,9):
        yield forecasts(data,24000,step=step),8 if step<7 else 20
    yield forecasts(data,24000,age=0),3*FPS
    yield speed(data),12*FPS
    yield detail(data),12*FPS


def render(out,parent):
    data = read(out,parent)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((speed(data),detail(data),forecasts(data,24000))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (116,96,72,48):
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
    for key in ("out","parent"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
