"""Task 00301. Show how one prediction enters the next input window."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from events_model import NAMES, normalize
from midpoint_model import PERIODS, pages
import readme_images as P
from suffix_media import panel


METHODS = ("Raw","Combined",*NAMES)
COLORS = (TIE,"#6745a5","#965820",GOOD,"#9b436f")
X = (123,248,373,498,623,748,883)


def samples(out,parent):
    """Match identical age-zero through final-age cases on the first open board."""
    views = {}
    with np.load(out/"routes.npz") as routes, np.load(parent/"routes.npz") as original:
        for d in PERIODS:
            for rule in ("A","D"):
                w = f"{rule}{d}"
                past,future = pages(rule,d)
                past,future = cross_data.render(past[:,0]),cross_data.render(future[:,0])
                _,observed,period,age,jumps = normalize(past)
                with np.load(out/f"{w}.npz") as f,np.load(parent/f"{w}.npz") as old:
                    prior,paths = original[w],routes[w]
                    winner = f["loss"].sum(-1).argmin(1)
                    np.testing.assert_array_equal(paths,np.stack((winner,winner,prior)))
                    for k,expected in (("period",period),("age",age)):
                        np.testing.assert_array_equal(f[k][::128],expected)
                    first,new = old["sample"],f["sample"]
                    for array,source in ((first,old),(new,f)):
                        np.testing.assert_array_equal(array[:,:,:,6],source["pixels"][:,::128],strict=True)
                    for a in range(d):
                        choices = np.r_[prior[a*128],prior[a*128],paths[:,a*128]]
                        models = np.stack((first[0,a],first[3,a],new[0,a],new[1,a],new[1,a]))
                        views[d,a,rule] = SimpleNamespace(current=past[a,-1],observed=observed[a],truth=future[a],
                            detected=bool(period[a]),jumps=jumps[a],choices=choices,frames=models[np.arange(5),choices])
    return views


def windows(row):
    """Recover both displayed inputs from saved predictions, without the answer."""
    first = row.frames[3,np.flatnonzero(row.jumps==1)[0]]
    second = row.frames[3,np.flatnonzero(row.jumps==2)[0]]
    return (*row.observed,first),(*row.observed[1:],first,second)


def feedback(row):
    p = Page()
    text = p.text
    text(28,27,"VM 00286    /    EVENTS",13,GOOD,True)
    text(932,27,"First A board    ·    5 frames per display    ·    Age 3",15,NOTE,True,"rm")
    text(28,69,"Use a forecast to predict the next change",24,INK,True)
    text(28,108,"Repeat four observed boards at the training rhythm. Each pass reads the model’s seventh forecast.",15,NOTE)
    for j,images in enumerate(windows(row)):
        y = 176+191*j
        text(28,y-34,("Pass 1   ·   Four observed boards","Pass 2   ·   Drop the oldest board and append the first prediction")[j],16,INK,True)
        for k,image in enumerate(images):
            x = 102+158*k if k<4 else 844
            forecast = k+j>=4
            panel(p,x,y,105,image,GOOD if forecast else None)
            tag = ("6 frames","7 frames","7 frames","4 frames",("First change","Second change")[j])[k]
            text(x,y+129,tag,15,GOOD if forecast else NOTE,True,"mm")
        text(705,y+51,"→",27,GOOD,True,"mm")
    text(28,540,"The same frozen model makes both predictions. Green marks predicted images, including the one fed back.",15,NOTE)
    text(28,575,"On the observed five-frame clock the first change is due at +2 and the second at +7.",16,INK,True)
    return p


def stage(views,d,age,h):
    p = Page()
    text = p.text
    row = views[d,age,"A"]
    text(28,26,"VM 00286    /    FIRST PAIRED BOARD",13,GOOD,True)
    text(932,26,f"{d} frames per display    ·    Age {age}    ·    Target +{h}",15,NOTE,True,"rm")
    labels = ("Keep the last observation","Use the first predicted change","Feed the first prediction back for change two")
    title = labels[row.jumps[h-1]] if row.detected else "Too few changes to infer the timing"
    text(28,66,title,24,INK,True)
    for j,name in enumerate(("Last input",*METHODS,f"Truth +{h}")):
        text(X[j],108,name,14,COLORS[j-1] if 1<=j<=5 else INK,True,"mm")
    for j,rule in enumerate(("A","D")):
        s = views[d,age,rule]
        y = 130+139*j
        text(17,y+45,"Rule "+rule,14,INK,True)
        frames = (s.current,*s.frames[:,h-1],s.truth[h-1])
        for x,image in zip(X,frames,strict=True):
            panel(p,x,y,90,image,GOOD if x==X[4] else None)
        for k,pick in enumerate(s.choices):
            text(X[k+1],y+111,"Model "+"AD"[pick],13,COLORS[k],True,"mm")
    for k,label in enumerate(("Target","Hold","Events")):
        text(28,419+k*33,label,15,INK,True)
    for i,changes in enumerate(row.jumps):
        x = 182+94*i
        text(x,419,f"+{i+1}",14,INK,i+1==h,"mm")
        for j in range(2):
            y = 452+33*j
            if i+1==h:
                p.box(x-46,y-16,x+46,y+16,INK)
            p.box(x-43,y-13,x+43,y+13,COLORS[2+j] if i+1==h else PALE)
            caption = ("Last","First","Second")[min(1+j,changes)] if row.detected else "Raw"
            text(x,y,caption,14,"white" if i+1==h else NOTE,True,"mm")
    text(28,534,"Hold stops at one change. Events chooses on retimed frames. OriginalChoice runs Events but chooses on raw frames.",14,NOTE)
    text(28,571,"Raw reads the direct forecast. Combined adds holds as needed and reads near the middle of a predicted display.",14,NOTE)
    return p


def row_values(r):
    """All ages use their own conflict counts. Only fast ages 3 and 4 change twice."""
    values = []
    for period in ("5","7","9"):
        row = r[period]
        joint = row["joint"]
        values.extend((f"{row['mean']:.2f}%",f"{joint['correct']/joint['total']:.2%}"))
        if period=="5":
            hits = sum(joint["by_age"][3:])
            if sum(joint["denominators"][3:])!=3810:
                raise ValueError("Unexpected number of two-change conflicts")
            values.append(f"{hits/3810:.2%}")
    return (*values,f"{r['Stream']['misses']:,}",f"{sum(r['Stream']['informed']):,}",
            f"{r['Discs']['food']['held']:.2%}",f"{r['Discs']['poison']['held']:.2%}")


def summary(p,rows,top=0):
    text = p.text
    text(28,top+34,"Can the frozen models use a different clock?",24,INK,True)
    text(28,top+75,"Mean covers both rules and all eight horizons. Joint requires both correct where the +7 answers differ.",15,NOTE)
    labels = ("5 frames   ·   Mean","5 frames   ·   Joint","Two changes only","7 frames   ·   Mean","7 frames   ·   Joint",
              "9 frames   ·   Mean","9 frames   ·   Joint","Stream misses","Informed misses","Food +8","Poison +8")
    for i,label in enumerate(labels):
        y = top+146+i*32
        if i in (2,3,4,7,8):
            p.box(24,y-16,936,y+16,PALE)
        text(28,y,label,15,INK,True)
    for k,method in enumerate(METHODS):
        x = 271+148*k
        text(x,top+112,method,15,COLORS[k],True,"mm")
        for j,value in enumerate(row_values(rows[method])):
            text(x,top+146+32*j,value,15,INK,method=="Events","mm")
    text(28,top+505,"At +7, 3,810 conflicts span two changes. The target is 75% joint. Other periods need at most one change at +7.",14,NOTE)
    text(28,top+538,"Stream misses count incorrect letters on draw 1. Informed knows the next action. Food and poison use Discs.",14,NOTE)
    text(28,top+571,"The same 128 starting boards appear at all three speeds. Five and nine frames are new display periods.",14,NOTE)


def scenes(views,rows):
    yield feedback(views[5,3,"A"]),9*FPS
    for h in range(1,9):
        yield stage(views,5,3,h),42 if h in (2,7) else 10
    for d in PERIODS:
        for a in range(d):
            yield stage(views,d,a,7),17
    p = Page()
    summary(p,rows)
    yield p,12*FPS


def render(out,parent):
    views = samples(out,parent)
    rows = json.loads((parent/"summary.json").read_text())["results"]
    rows.update(json.loads((out/"summary.json").read_text())["results"])
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    p.image.paste(feedback(views[5,3,"A"]).image)
    p.image.paste(stage(views,5,3,7).image,(0,1200))
    summary(p,rows,1200)
    for y in (600,1200):
        p.box(28,y,932,y+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(116,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(views,rows):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
