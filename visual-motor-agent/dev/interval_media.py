"""Task 00303. Trace one-period inference on fixed and changing display lengths."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from interval_model import NAMES, WORLDS, pages, positions
from priming_scores import _read
import readme_images as P
from shift_check import IDS
from suffix_media import panel


DEMOS = ("Ten","Alternating","Jitter")
COLORS = (TIE,"#6544a0",GOOD)
X = (164,337,510,683,856)


def examples(out,name):
    """The ten saved rows in their original order. Check against scored glyphs."""
    with np.load(out/f"{name}.npz") as f:
        board = f["board"][:10]
        grids = f["starts"][board]
        durations,age = f["intervals"][:10],f["age"][:10]
        steps = positions(durations,age)
        period,jumps,missing = (f["A_"+k][:,:10] for k in ("period","jumps","missing"))
        for k,v in (("period",period),("jumps",jumps),("missing",missing)):
            np.testing.assert_array_equal(f["D_"+k][:,:10],v)
        rows = [SimpleNamespace(name=name,index=i,board=int(board[i]),age=int(age[i]),duration=int(durations[i,6]),
                                offsets=steps[i],period=period[:,i],jumps=jumps[:,i],missing=missing[:,i],rules=[])
                for i in range(10)]
        for w in ("A","D"):
            ids = pages(w,grids,steps)
            frames = cross_data.render(ids)
            models = f[w+"_sample"]
            glyphs = _read(models.reshape(-1,64,64)).reshape(3,10,8,16)
            np.testing.assert_array_equal(glyphs,f[w+"_guesses"][:,:10])
            missed = (glyphs!=IDS[ids[:,24:]][None]).sum(-1)
            for i,row in enumerate(rows):
                row.rules.append((frames[i],models[:,i],missed[:,i]))
    return rows


def history(p,s):
    """Only intervals bounded by two observed changes count as complete."""
    observed = s.rules[0][0][:24]
    starts = np.flatnonzero(np.diff(s.offsets[:24]))+1
    edges = np.r_[0,starts,24]
    p.text(28,100,"Rule A   ·   24 observed frames",14,NOTE,True)
    p.text(932,100,"Lines mark complete intervals",14,NOTE,True,"rm")
    for k,image in enumerate(observed):
        panel(p,43+38*k,119,32,image)
    for j in range(1,len(edges)-2):
        left,right = edges[j:j+2]
        x0,x1 = 27+38*left,59+38*(right-1)
        is_last = j==len(edges)-3
        p.box(x0,157,x1,160,GOOD if is_last else TIE)
        p.text((x0+x1)/2,174,f"{right-left} frames",13,GOOD if is_last else NOTE,is_last,"mm")


def timing(p,s):
    """Only timing accuracy controls cell color. Prediction errors are shown separately."""
    p.text(28,449,"Changes by target",14,INK,True)
    for j,label in enumerate(("Two","One","Actual")):
        p.text(28,475+27*j,label,14,INK,True)
    for k,truth in enumerate(s.offsets[24:]):
        x = 263+88*k
        p.text(x,449,f"+{k+1}",14,INK,k==6,"mm")
        for j,changes in enumerate((s.jumps[1,k],s.jumps[2,k],truth)):
            y = 475+j*27
            if k==6:
                p.box(x-43,y-14,x+43,y+14,INK)
            color = NOTE if j==2 or changes<0 else GOOD if changes==truth else BAD
            p.box(x-40,y-11,x+40,y+11,color)
            p.text(x,y,"Raw" if changes<0 else str(changes),13,"white",True,"mm")


def stage(s):
    p = Page()
    text = p.text
    text(28,25,f"VM 00288    /    {s.name.upper()}    /    ROW {s.index+1}",13,GOOD,True)
    text(932,25,f"Board {s.board}    ·    Age {s.age}    ·    Target +7",15,NOTE,True,"rm")
    estimate = f"One expects {s.period[2]} frames" if s.period[2] else "One uses Raw"
    text(28,64,f"{estimate}    ·    Actual duration {s.duration}",24,INK,True)
    history(p,s)
    for j,label in enumerate(("Last input",*NAMES,"Truth +7")):
        text(X[j],204,label,15,COLORS[j-1] if 1<=j<=3 else INK,True,"mm")
    for j,(frames,models,missed) in enumerate(s.rules):
        y = 222+106*j
        text(28,y+39,("A shifts","D replaces")[j],15,INK,True)
        for x,img in zip(X,(frames[23],*models[:,6],frames[30]),strict=True):
            panel(p,x,y,76,img)
        for k,count in enumerate(missed[:,6]):
            text(X[k+1],y+90,f"{count} / 16 missed",13,NOTE,True,"mm")
    timing(p,s)
    if s.missing[2]:
        caption = "Only three boards are visible. One repeats the earliest to make four inputs. Red marks a wrong change count."
    else:
        caption = "One uses the last complete interval. Two needs two matching intervals. Red marks a wrong change count."
    text(28,573,caption,15,NOTE)
    return p


def scenes(samples,results):
    for name in DEMOS:
        for i,s in enumerate(samples[name]):
            focus = (name,i) in (("Ten",3),("Alternating",0))
            yield stage(s),70 if focus else 18
    p = Page()
    comparison(p,results)
    yield p,12*FPS


def metric(row,key):
    if key=="coverage":
        return 100*row["covered"]/(row["A"]["total"]//16)
    if key=="joint":
        return 100*row["joint"]["correct"]/row["joint"]["total"]
    return row[key]


def comparison(p,results,top=0):
    text = p.text
    text(28,top+34,"Is one complete interval enough?",24,INK,True)
    text(28,top+75,"Coverage is the share of histories using a timing estimate. Without one, each policy uses Raw.",15,NOTE)
    columns = (193,285,391,484,577,680,773,866)
    methods = ("Two","One",*NAMES,*NAMES)
    for x,title in ((239,"Coverage"),(484,"Mean across +1 to +8"),(773,"Joint at +7")):
        text(x,top+116,title,16,INK,True,"mm")
    for x,title in zip(columns,methods,strict=True):
        text(x,top+153,title,15,COLORS[NAMES.index(title)],True,"mm")
    text(28,top+153,"Display",15,NOTE,True)
    for j,name in enumerate(WORLDS):
        y = top+193+39*j
        if j%2==0:
            p.box(22,y-19,938,y+19,PALE)
        text(28,y,name,15,INK,True)
        rows = results[name]
        metrics = ("coverage",)*2+("mean",)*3+("joint",)*3
        for x,method,key in zip(columns,methods,metrics,strict=True):
            val = metric(rows[method],key)
            text(x,y,f"{val:.2f}%",15,INK,method=="One","mm")
    for x in (337,629):
        p.box(x,top+100,x+1,top+407,P.GRID)
    text(28,top+438,"Change in mean accuracy from Two to One",16,INK,True)
    for j,key in enumerate(DEMOS):
        r = results[key]
        gain = r["One"]["mean"]-r["Two"]["mean"]
        text(28+310*j,top+476,f"{key}    {gain:+.2f} points",17,GOOD if gain>0 else BAD if gain<0 else INK,True)
    text(28,top+523,"Mean counts letters across both rules. Joint requires both rules correct where their targets differ. All use 64 fresh boards.",14,NOTE)
    text(28,top+562,"Alternating switches between 6 and 10 frames. Jitter draws each duration from 5, 7 and 9 frames.",15,NOTE)


def render(out):
    samples = {name:examples(out,name) for name in DEMOS}
    results = json.loads((out/"summary.json").read_text())["results"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    p.image.paste(stage(samples["Ten"][3]).image)
    p.image.paste(stage(samples["Alternating"][0]).image,(0,1200))
    comparison(p,results,1200)
    for y in (600,1200):
        p.box(28,y,932,y+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(156,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(samples,results):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
