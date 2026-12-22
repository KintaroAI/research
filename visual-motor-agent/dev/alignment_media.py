"""Task 00298. Show the forecast clock and the original target together."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from alignment_run import NAMES, trajectory
import cross_data
import cross_discs
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
import readme_images as P
from suffix_media import panel


COLORS = (TIE,GOOD,"#9b436f")
STEPS = (8,11,12)  # First reversal, return to the underlying rule, and one action later.
X = (200,370,540,710,880)


def example(label,current,truth,models,copies,selected):
    """The first k steps are forecasts of a hold. They consume part of the horizon."""
    methods = models[np.arange(3),selected]
    advance = (0,int(copies),3)
    if not 0<=advance[1]<=3 or methods.shape!=(3,8,64,64):
        raise ValueError("Invalid forecast")
    for row,n in zip(methods,advance,strict=True):
        np.testing.assert_array_equal(row[:n],np.repeat(current[None],n,0))
    return SimpleNamespace(label=label,current=current,truth=truth,advance=advance,
                           selected=selected,pixels=methods)


def samples(out,crossing):
    views = [[] for _ in range(7)]
    with np.load(out/"routes.npz") as route:
        for w,label in (("A","A shifts"),("D","D replaces"),("Discs","Discs")):
            if w=="Discs":
                exam,e,t = cross_discs._recording(cross_discs.OPEN[0])
                clip = exam.frames[e[0],t[0]:t[0]+9]
                last,truth = clip[:1],clip[None,1:]
            else:
                test = cross_data.exam(w)
                last = cross_data.render(test["history"][:,0,-1])
                truth = cross_data.render(test["future"][:,0])
            with np.load(out/f"{w}.npz") as f:
                choices = route[w]
                np.testing.assert_array_equal(choices,f["loss"].sum(-1).argmin(1))
                full = f["sample"]
                h = 7 if w=="Discs" else 6
                np.testing.assert_array_equal(full[:,:,:,h],f["pixels"][:,:len(last)*128:128])
                for age in range(7):
                    j = 0 if w=="Discs" else age
                    views[age].append(example(label,last[j],truth[j],full[:,j],f["copies"][j*128],choices[j*128]))
        boards,actions = trajectory(crossing)
        images = cross_data.render(boards[0])
        stream = []
        with np.load(out/"Stream.npz") as f:
            selected = route["Stream"]
            frames,copies = f["pixels"][:,:max(STEPS)+1],f["copies"]
            for i in STEPS:
                chosen = selected[:,i]  # Age zero, board zero, draw zero.
                stream.append(SimpleNamespace(label=f"Action {i+1}",current=images[4+i],truth=images[5+i],
                              pixels=frames[np.arange(3),i,chosen],selected=chosen,
                              advance=(0,int(copies[i]),3),action="AD"[actions[i]]))
    return views,stream


def clock(step,advance):
    return "Held copy" if step<=advance else f"Model +{step-advance}"


def stage(rows,step,age=None):
    """Same columns for original open histories and the age-zero continuous stream."""
    stream = age is None
    p = Page()
    text = p.text
    text(28,26,"VM 00283    /    TWO FROZEN MODELS",13,GOOD,True)
    caption = "Rapid stream   ·   Draw 0, board 0, age 0" if stream else f"First board, age {age}   ·   First Discs clip"
    text(932,26,caption,15,NOTE,True,"rm")
    title = "The first burst applies D on actions 9–11" if stream else f"Three forecasts for the same target at +{step}"
    text(28,66,title,24,INK,True)
    subtitle = ("Each method uses its own last pixel winner. The labels below each prediction identify the chosen model."
                if stream else "After two equal holds of ≥4 frames, Alignment repeats the latest image to reach four appearances. Fixed adds three.")
    text(28,104,subtitle,15,NOTE)
    for x,title in zip(X,("Last input",*NAMES,f"Truth +{step}"),strict=True):
        text(x,141,title,16,COLORS[NAMES.index(title)] if title in NAMES else INK,True,"mm")
    for j,row in enumerate(rows):
        y = 164+j*129
        text(28,y+29,row.label,16,INK,True)
        left = "Rule "+row.action if stream else "Model "+"AD"[row.selected]
        text(28,y+62,left,14,NOTE)
        frames = row.pixels if stream else row.pixels[:,step-1]
        panel(p,X[0],y,94,row.current)
        panel(p,X[-1],y,94,row.truth if stream else row.truth[step-1])
        for k,frame in enumerate(frames):
            panel(p,X[k+1],y,94,frame,COLORS[k] if k==1 else None)
            label = clock(step,row.advance[k])
            if stream:
                label = "AD"[row.selected[k]]+"  ·  "+label
            elif 0<row.advance[k]<step:
                label = f"{row.advance[k]} held · "+label.lower()
            text(X[k+1],y+112,label,14,COLORS[k],True,"mm")
    footer = ("The rule returns to A at action 12. All three choices use only observations available before the action."
              if stream else "A held copy counts as one predicted frame. Each method uses the same model selected from the original input.")
    text(28,575,footer,15,NOTE)
    return p


def comparison(p,results,top=0):
    text = p.text
    text(28,top+34,"Accuracy at each point in the display cycle",24,INK,True)
    text(28,top+74,"Age 0 is the first frame of a new board. Joint requires both rules correct where their target letters differ.",15,NOTE)
    for i,name in enumerate(("Age","0","1","2","3","4","5","6","All")):
        x = 28 if not i else 105+i*96
        text(x,top+115,name,15,INK,True,"mm" if i else "lm")
    for block,label in enumerate(("Joint accuracy at +7   ·   128 boards","Missed letters at +7   ·   512 steps on each of four continuous boards")):
        start = top+152+143*block
        p.box(24,start-15,936,start+15,PALE)
        text(28,start,label,15,NOTE,True)
        for j,method in enumerate(NAMES):
            y = start+36+31*j
            row = results[method]["Stream" if block else "joint"]
            values = [*row["by_age"],row["misses" if block else "correct"]]
            if sum(values[:7])!=values[7]:
                raise ValueError("Age counts disagree with total")
            text(28,y,method,15,COLORS[j],True)
            for k,v in enumerate(values):
                fmt = f"{v:,}" if block else f"{v*(1 if k==7 else 7)/row['total']:.2%}"
                text(201+96*k,y,fmt,15,INK,j==1,"mm")
    for j,name in enumerate(("A +7","D +7","Food +8","Poison +8","Informed errors")):
        text(220+j*155,top+454,name,15,NOTE,True,"mm")
    for i,method in enumerate(NAMES):
        y = top+484+29*i
        text(28,y,method,15,COLORS[i],True)
        row = results[method]
        rates = [row[w]["correct"]/row[w]["total"] for w in ("A","D")]
        rates.extend(row["Discs"][k]["held"] for k in ("food","poison"))
        for j,v in enumerate(rates):
            text(220+j*155,y,f"{v:.2%}",15,INK,i==1,"mm")
        text(840,y,f"{sum(row['Stream']['informed']):,}",15,INK,i==1,"mm")
    text(28,top+578,"Informed knows the next action. The stream uses one fixed draw. Discs scores require centers within two pixels.",14,NOTE)


def scenes(views,stream,results):
    for age,rows in enumerate(views):
        for step in range(1,9):
            hold = 26 if step==7 else 5
            yield stage(rows,step,age),hold*(2 if age==0 else 1)
    yield stage(stream,7),8*FPS
    p = Page()
    comparison(p,results)
    yield p,12*FPS


def render(out,crossing):
    views,stream = samples(out,crossing)
    results = json.loads((out/"summary.json").read_text())["results"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1200)
    p.image.paste(stage(views[0],7,0).image)
    p.box(28,600,932,601,P.GRID)
    comparison(p,results,600)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1200),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(views,stream,results):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","crossing"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
