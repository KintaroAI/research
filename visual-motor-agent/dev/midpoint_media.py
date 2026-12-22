"""Task 00299. Explain the midpoint lookup and compare familiar and unseen clocks."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from midpoint_model import NAMES, PERIODS, pages, times
import readme_images as P
from suffix_media import panel


COLORS = (TIE,"#965820","#6745a5",GOOD)
X = (144,282,430,578,726,874)


def samples(out):
    """All ages of board zero. The same original choice applies to all methods."""
    view = {}
    with np.load(out/"routes.npz") as routes:
        for d in PERIODS:
            for rule in ("A","D"):
                world = f"{rule}{d}"
                past,future = pages(rule,d)
                past,future = cross_data.render(past[:,0,-1]),cross_data.render(future[:,0])
                with np.load(out/(world+".npz")) as f:
                    choice = routes[world]
                    np.testing.assert_array_equal(choice,f["loss"].sum(-1).argmin(1))
                    full = f["sample"]
                    np.testing.assert_array_equal(full[:,:,:,6],f["pixels"][:,::128],strict=True)
                    period,age,k = (f[key][::128] for key in ("period","age","copies"))
                    for a in range(d):
                        pick = choice[a*128]
                        view[d,a,rule] = SimpleNamespace(last=past[a],actual=future[a],selected=int(pick),
                            frames=full[:,a,pick],period=int(period[a]),age=int(age[a]),copies=int(k[a]))
    return view


def clock(sample,h):
    """Model steps for each method. A held observation is step zero."""
    d,a,k = np.array([[sample.period]*2,[sample.age]*2,[0,sample.copies]],np.uint8)
    mid,combined = times(d,a,k)[:,h-1]
    return h,max(0,h-sample.copies),int(mid),int(combined)


def interval(sample,h):
    if not sample.period:
        return "Too few visible changes to infer the interval"
    if sample.age+h<sample.period:
        return "The target still shows the current board"
    start = (sample.age+h)//sample.period*sample.period-sample.age
    return f"Expected display from +{start} to +{start+sample.period-1}   ·   Middle at +{start+sample.period//2}"


def stage(views,d,age,h):
    p = Page()
    text = p.text
    sample = views[d,age,"A"]
    steps = clock(sample,h)
    text(28,26,"VM 00284    /    FIRST PAIRED BOARD",13,GOOD,True)
    text(932,26,f"{d} frames per display    ·    Age {age}    ·    Target +{h}",15,NOTE,True,"rm")
    text(28,66,interval(sample,h),24,INK,True)
    for j,name in enumerate(("Last input",*NAMES,f"Truth +{h}")):
        text(X[j],110,name,15,COLORS[j-1] if 1<=j<=4 else INK,True,"mm")
    for j,rule in enumerate(("A","D")):
        row = views[d,age,rule]
        if clock(row,h)!=steps or row.copies!=sample.copies:
            raise ValueError("Different timing for paired boards")
        y = 131+111*j
        text(28,y+32,"Rule "+rule,15,INK,True)
        text(28,y+60,"Model "+"AD"[row.selected],13,NOTE)
        frames = (row.last,*row.frames[:,h-1],row.actual[h-1])
        for x,frame in zip(X,frames,strict=True):
            panel(p,x,y,94,frame,GOOD if x==X[4] else None)
    for x,step,color in zip(X[1:5],steps,COLORS,strict=True):
        text(x,358,f"Model +{step}" if step else "Last input",14,color,True,"mm")

    text(28,402,"Future frame",14,NOTE,True)
    for i,name in enumerate(("Raw / Middle","Alignment / Combined")):
        text(28,439+37*i,name,14,INK,True)
    for t in range(1,12):
        x = 244+65*(t-1)
        text(x,402,f"+{t}",14,INK if t==h else NOTE,t==h,"mm")
        for j,delay in enumerate((0,sample.copies)):
            y = 439+j*37
            step = t-delay
            chosen = sample.period>0 and 0<step==steps[2+j]
            if t==h:
                p.box(x-31,y-17,x+31,y+17,INK)
            p.box(x-28,y-14,x+28,y+14,COLORS[2+j] if chosen else PALE)
            label = "Hold" if step<=0 else str(step) if step<=8 else "—"
            text(x,y,label,14,"white" if chosen else NOTE,True,"mm")
    caption = "Color marks the closest available step to the middle."
    if not sample.period:
        caption = "Without a detected interval, all methods use Raw."
    elif not steps[2]:
        caption = "Middle and Combined copy the last observation."
    text(28,525,"The outline marks the target. Numbers are model steps. "+caption,15,NOTE)
    text(28,565,f"Alignment assumes {sample.copies} extra repeats. Combined uses that input for Middle. All four use only 24 observations.",14,NOTE)
    return p


def comparison(p,results,top=0):
    text = p.text
    text(28,top+33,"Does the gain transfer to other display periods?",24,INK,True)
    text(28,top+74,"Mean covers all eight forecast steps for A and D. Joint at +7 requires both correct wherever their letters differ.",15,NOTE)
    for j,name in enumerate(("Display","Measure",*NAMES)):
        x = (28,177,342,505,669,836)[j]
        text(x,top+117,name,16,COLORS[j-2] if j>=2 else INK,True,"lm" if j==0 else "mm")
    for i,d in enumerate((7,5,9)):
        y = top+159+109*i
        p.box(22,y-18,938,y+14,PALE)
        text(28,y,f"{d} frames",15,INK,True)
        for j,name in enumerate(("Joint +7","Age 0 only","Mean")):
            text(177,y+31*j,name,14,NOTE,True,"mm")
        for k,method in enumerate(NAMES):
            scores = results[method][str(d)]
            joint = scores["joint"]
            n = joint["denominators"][0]
            values = (f"{joint['correct']/joint['total']:.2%}",f"{joint['by_age'][0]/n:.2%}" if n else "—",f"{scores['mean']:.2f}%")
            for j,value in enumerate(values):
                text(342+164*k,y+31*j,value,16,INK,j==0,"mm")
        text(28,y+31,f"{joint['total']:,}",14,NOTE)
        text(28,y+62,"conflicts",14,NOTE)
    text(28,top+481,"Age zero is the first visible frame. With nine frames per board, ages 0 and 1 have no conflicts at +7.",15,NOTE)
    text(28,top+521,"Transfer requires a five-point mean gain over Raw with at most one point of joint loss on each new period.",15,NOTE)
    text(28,top+564,"The same 128 initial boards appear in all three tests. Only the timing changes.",16,INK,True)


def detail(p,results,top=0):
    text = p.text
    text(28,top+34,"Where do the errors remain?",24,INK,True)
    text(28,top+75,"Joint mistakes at +7 on conflicting positions, grouped by the number of changes since the last observation.",15,NOTE)
    for j,title in enumerate(("Period","Changes","Conflicts",*NAMES)):
        x = (28,165,295,430,565,700,841)[j]
        text(x,top+117,title,15,COLORS[j-3] if j>=3 else INK,True,"lm" if not j else "mm")
    for i,(d,n) in enumerate(((7,1),(5,1),(5,2),(9,0),(9,1))):
        y = top+155+33*i
        if i%2==0:
            p.box(22,y-16,938,y+15,PALE)
        text(28,y,f"{d} frames",14,INK,True)
        text(165,y,str(n),14,NOTE,True,"mm")
        mask = (np.arange(d)+7)//d==n
        for j,name in enumerate(NAMES):
            joint = results[name][str(d)]["joint"]
            count = np.sum(np.asarray(joint["denominators"])[mask])
            missed = count-np.sum(np.asarray(joint["by_age"])[mask])
            if j==0:
                text(295,y,f"{count:,}",14,NOTE,True,"mm")
            text(430+137*j,y,f"{missed:,}" if count else "—",15,INK,True,"mm")
    text(28,top+334,"Continuous stream   ·   512 actions on four starts at all seven ages",17,INK,True)
    for j,name in enumerate(("Method","Misses +7","Informed","Food +8","Poison +8")):
        text((28,265,460,655,850)[j],top+372,name,15,NOTE,True,"mm" if j else "lm")
    for j,name in enumerate(NAMES):
        r = results[name]
        y = top+407+31*j
        text(28,y,name,15,COLORS[j],True)
        cells = (f"{r['Stream']['misses']:,}",f"{sum(r['Stream']['informed']):,}",
                 *(f"{r['Discs'][k]['held']:.2%}" for k in ("food","poison")))
        for i,value in enumerate(cells):
            text(265+i*195,y,value,15,INK,True,"mm")
    text(28,top+540,"Stream misses count incorrect letters on draw 1. Informed knows each action. The live choice uses the last winner.",14,NOTE)
    text(28,top+575,"Food and poison are separate Discs tests. A hit requires a center within two pixels.",15,NOTE)


def scenes(views,results):
    for h in range(1,9):
        yield stage(views,7,0,h),65 if h==7 else 10
    for d in (7,5,9):
        for a in range(int(d==7),d):
            yield stage(views,d,a,7),19
    for draw in (comparison,detail):
        p = Page()
        draw(p,results)
        yield p,10*FPS


def render(out):
    views = samples(out)
    results = json.loads((out/"summary.json").read_text())["results"]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    p.image.paste(stage(views,7,0,7).image)
    comparison(p,results,600)
    detail(p,results,1200)
    for y in (600,1200):
        p.box(28,y,932,y+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(112,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(views,results):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
