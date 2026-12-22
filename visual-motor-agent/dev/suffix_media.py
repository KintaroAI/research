"""Task 00294. Show a choice from the last eight observations before the forecast."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
import cross_discs
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from folio_media import tile
from priming_scores import _read
import readme_images as P


MODELS = ("Original","Later")
WORLDS = ("A","D","Discs")
TITLES = {"A":"Letters shift by one position","D":"Letters change in place","Discs":"Discs in motion"}
CASES = (("A",3*128),("D",3*128),("Discs",0))
ARMS = ("Original","Later","Shuffled","Suffix","Informed")
COLORS = ("#3843a3","#9b436f")


def samples(out,source):
    """Always the first board at ages zero and three, plus the first Discs history."""
    samples = {}
    usage = {}
    with np.load(out/"evidence.npz") as evidence, np.load(out/"choices.npz") as choices:
        for name in WORLDS:
            loss,seen = (evidence[name+"_"+k] for k in ("loss","seen"))
            choice = choices["Suffix_"+name]
            n = 1024 if name=="Discs" else 7*128
            if (loss.shape != (2,n,2) or not np.isfinite(loss).all() or (loss<0).any()
                    or seen.shape != (2,n,8,64,64) or seen.dtype != np.uint8):
                raise ValueError("Invalid observed-frame predictions or errors")
            np.testing.assert_array_equal(choice,loss.sum(2).argmin(0))
            usage[name] = np.bincount(choice,minlength=2)
            rows = [0] if name=="Discs" else [0,3*128]
            future = []
            for t in (0,96000):
                with np.load(source/"Reduced"/f"{name}_forecast_{t}.npz") as f:
                    future.append(f["pixels"].reshape(n,8,64,64)[rows])
            if name=="Discs":
                history,truth = (a[rows] for a in cross_discs.cases())
            else:
                ex = cross_data.exam(name)
                history,truth = (cross_data.render(ex[k][[0,3],0]) for k in ("history","future"))
            for j,i in enumerate(rows):
                samples[name,i] = SimpleNamespace(name=name,row=i,history=history[j],truth=truth[j],
                                                  loss=loss[:,i].copy(),selected=int(choice[i]),
                                                  seen=seen[:,i].copy(),future=np.stack([a[j] for a in future]))
    for key in ("A","D"):
        np.testing.assert_array_equal(samples[key,0].truth[6],samples[key,0].truth[7])
        for i in (0,384):
            np.testing.assert_array_equal(samples["A",i].history[-1],samples["D",i].history[-1])
    return samples,usage


def panel(p,x,y,size,image,color=None):
    """Centers and widths are in 960 px layout coordinates."""
    if color:
        p.box(x-size/2-5,y-5,x+size/2+5,y+size+5,color)
    p.image.paste(tile(image,2*size),(round(2*x-size),round(2*y)))


def tag(sample):
    return ("Discs   ·   first recording, first clip" if sample.name=="Discs" else
            f"Rule {sample.name}   ·   first board, age {sample.row//128}")


def stage(sample,step,*,reveal=True):
    """Negative and zero offsets are a check of already observed frames.

    The winner is shown only after frame 24. Hiding the target makes the future
    comparison usable as a separate panel before the outcome is revealed.
    """
    if not -7 <= step <= 8:
        raise ValueError("Expected a checking or future frame")
    seen = step<=0
    p = Page()
    text = p.text
    text(28,27,"VM 00279    /    TWO FROZEN MODELS",13,GOOD,True)
    text(932,27,tag(sample),15,NOTE,True,"rm")
    text(28,69,TITLES[sample.name],26,INK,True)
    text(932,69,f"Frame {24+step} of 32",17,INK,True,"rm")
    text(28,109,"Both models see frames 1–16 and predict frames 17–24." if seen else
         "Both models now use frames 1–24. The selected forecast has a colored border.",16,NOTE)
    for j,frame in enumerate(sample.history[:16]):
        panel(p,60+56*j,135,50,frame)
    for j,title in enumerate(("Observed" if seen else "Actual future",*MODELS)):
        x = 163+j*317
        color = COLORS[j-1] if j else INK
        text(x,225,title,19,color,True,"mm")
        if j:
            image = sample.seen[j-1,step+7] if seen else sample.future[j-1,step-1]
            selected = sample.selected == j-1 and step>=0
            panel(p,x,254,176,image,color if selected else None)
            if step >= 0:
                note = ("Selected" if selected else "Alternative") if step else f"Error   {sample.loss[j-1].sum():.5f}"
                text(x,460,note,16,color,True,"mm")
        else:
            if seen or reveal:
                panel(p,x,254,176,sample.history[23+step] if seen else sample.truth[step-1])
            else:
                p.box(x-88,254,x+88,430,PALE)
                text(x,342,"?",42,NOTE,True,"mm")
            text(x,460,f"Check {step+8} of 8" if seen else f"+{step} frames",16,INK,True,"mm")
    p.box(28,492,932,582,PALE)
    if step < 0:
        headline = "Could each model have predicted what just happened?"
        detail = "We compare both forecasts against all eight observed frames before choosing a model."
    elif step == 0:
        headline = f"{MODELS[sample.selected]} has the smaller error on the observed sequence."
        detail = "The score adds mean squared errors in the compressed representation and in the image."
    else:
        chosen = MODELS[sample.selected]
        if not reveal:
            headline = f"{chosen} is selected. The next eight frames are still hidden."
        elif sample.name=="Discs" and step == 8:
            headline = "At +8 we check whether the predicted disc centers are within two pixels."
        elif sample.name!="Discs" and step == 7:
            values = _read(sample.future[:,6]) == _read(sample.truth[6:7])
            headline = "Letters correct at +7     " + "       ".join(
                f"{name}   {int(v.sum())} / 16" for name,v in zip(MODELS,values,strict=True))
        else:
            headline = f"{chosen} keeps the selection for all eight future frames."
        detail = "The choice uses only this clip’s history. Labels and future outcomes are for the viewer."
    text(47,519,headline,17,INK,True)
    text(47,556,detail,15,NOTE)
    return p


def timing(p,examples,arms,top=0):
    """Compare +7 and +8 against the same correct answer at age zero."""
    text = p.text
    text(28,top+30,"VM 00279    /    FIRST FRAME AFTER A CHANGE",13,GOOD,True)
    text(932,top+30,"First board   ·   age 0",15,NOTE,True,"rm")
    text(28,top+74,"The same answer is due at +7 and +8",25,INK,True)
    text(28,top+113,"The two rules end on the same page. Each requires a different transformation seven frames later.",15,NOTE)
    for j,title in enumerate(("Last observed","Chosen +7","Chosen +8","Actual at both")):
        text(266+j*186,top+154,title,16,INK,True,"mm")
    for i,name in enumerate(("A","D")):
        s = examples[name,0]
        y = top+178+149*i
        text(28,y+30,"Rule "+name,18,INK,True)
        text(28,y+66,MODELS[s.selected],16,COLORS[s.selected],True)
        for j,image in enumerate((s.history[-1],*s.future[s.selected,6:8],s.truth[6])):
            panel(p,266+j*186,y,128,image)
    t = arms["Suffix"]["timing"]
    p.box(28,top+477,932,top+581,PALE)
    text(46,top+507,f"Joint accuracy across {t['total']:,} age-zero conflicts",17,INK,True)
    for j,key in enumerate(("plus7","plus8")):
        text(47+j*465,top+550,f"+{j+7} frames     {t[key]/t['total']:.2%}    ({t[key]:,} cells)",18,INK,True)


def comparison(p,arms,usage,top=0):
    text = p.text
    text(28,top+38,"Can recent observations identify the better model?",24,INK,True)
    text(28,top+80,"Original learned shifts and Discs. Later continued training for 96,000 ticks on substitution.",15,NOTE)
    text(28,top+121,"Choices made from observed frames 17–24",16,INK,True)
    for j,(world,name) in enumerate(zip(WORLDS,("A   ·   shift","D   ·   substitution","Moving Discs"),strict=True)):
        left = 28+309*j
        counts = usage[world]
        text(left,top+157,name,14,NOTE,True)
        for k,color in enumerate(COLORS):
            a,b = np.r_[0,counts.cumsum()][k:k+2]
            if a!=b:
                p.box(left+285*a/counts.sum(),top+177,left+285*b/counts.sum(),top+192,color)
            text(left+139*k,top+215,f"{MODELS[k]}   {counts[k]:,}",14,color,True)
    fields = (("A +7","A",255),("D +7","D",375),("Joint +7","joint",526),("Food +8","Discs",735),
              ("Poison +8","poison",875))
    text(28,top+267,"Accuracy (%)",14,NOTE,True)
    for title,_,x in fields:
        text(x,top+267,title,15,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = top+306+j*36
        color = GOOD if arm=="Suffix" else INK
        if arm == "Suffix":
            p.box(23,y-17,937,y+17,"#dcf2ed")
        elif j%2==0:
            p.box(23,y-17,937,y+17,PALE)
        text(28,y,arm,15,color,True)
        scores = dict(arms[arm]["pct"],poison=100*arms[arm]["Discs"]["poison"]["held"])
        for _,key,x in fields:
            text(x,y,f"{scores[key]:.2f}",16,color,arm=="Suffix","mm")
    text(28,top+491,"Suffix picks the smaller error. Shuffled permutes choices. Informed knows the rule and uses Original for Discs.",14,NOTE)
    text(28,top+525,"Joint requires both +7 letters correct at each of 13,349 conflicts. Discs count centers within two pixels at +8.",14,NOTE)
    text(28,top+560,"The two predictors stay frozen. This tests choosing between retained copies, with no weight updates.",15,INK,True)


def sheet(path,examples,arms,usage):
    p = Page(1140)
    text = p.text
    text(28,35,"VM 00279    /    TWO FROZEN MODELS",13,GOOD,True)
    text(28,79,"Choose using the past, then forecast the future",26,INK,True)
    text(28,118,"Both models predict frames 17–24 from frames 1–16. The lower total error selects one to forecast from all 24.",15,NOTE)
    for j,title in enumerate(("Observed 24","Original 24","Later 24","Selected future","True future")):
        text(246+j*153,161,title,15,INK,True,"mm")
    for j,key in enumerate(CASES):
        s = examples[key]
        y = 186+112*j
        t = 7 if s.name == "Discs" else 6
        text(29,y+20,("Shift","Substitution","Discs")[j],16,INK,True)
        text(29,y+50,MODELS[s.selected]+f"   +{t+1}",15,COLORS[s.selected],True)
        for k,image in enumerate((s.history[-1],*s.seen[:,-1],s.future[s.selected,t],s.truth[t])):
            panel(p,246+153*k,y,86,image,COLORS[s.selected] if k in (1+s.selected,3) else None)
    text(28,521,"First board at age three and first Discs clip. Borders mark the chosen model and its forecast.",14,NOTE)
    p.box(28,539,932,540,P.GRID)
    comparison(p,arms,usage,540)
    p.image.resize((960,1140),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized chart")


def scenes(examples,arms,usage):
    for key in CASES:
        s = examples[key]
        for step in range(-7,1):
            yield stage(s,step), (22 if step==-7 else 5 if step<0 else 38)
        yield stage(s,1,reveal=False),15
        for step in range(1,9):
            yield stage(s,step), (4 if step<7 else 32 if step==(8 if s.name=="Discs" else 7) else 6)
    p = Page()
    timing(p,examples,arms)
    yield p,9*FPS
    p = Page()
    comparison(p,arms,usage)
    yield p,11*FPS


def render(out,source):
    examples,usage = samples(out,source)
    arms = json.loads((out/"summary.json").read_text())["arms"]
    if any(arms["Suffix"]["later"][w] != usage[w][1] for w in WORLDS):
        raise ValueError("Choices disagree with scored counts")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    sheet(out/"images"/"accuracy.png",examples,arms,usage)
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(examples,arms,usage):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","source"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
