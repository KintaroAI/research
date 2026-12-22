"""Task 00310. Compare three full predictors with three small writable contexts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON
from assignment_train import VISITS
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from packed_train import preferred
import readme_images as P
from suffix_media import WORLDS, panel
from vectors_train import PRIVATE, WIDTH
from writer_media import AFTER, AGE, ARMS, BEFORE, ENDS, RESUME, SAVES, passes
from writer_media import read as writer_results


SIZES = ("Full","Packed")
RUNS = tuple((size,arm) for arm in ARMS for size in SIZES)
COLORS = ("#95562c","#a03555",TIE,GOOD)
REQUIRED = tuple(t for t in SAVES if t>=24000)
FIRST_VISIT = (24000,48000,96000)


def rate_info(out,rates):
    name,lr = preferred(rates)
    for arm in ARMS:
        info = json.loads((out/arm/"info.json").read_text())
        if (info["rate"],info["lr"])!=(name,lr):
            raise ValueError("Private rate changed between experiments")
    return name,lr


def read(out,full,rates):
    rate,lr = rate_info(out,rates)
    data = {k:writer_results(path) for k,path in zip(SIZES,(full,out))}
    for arm in ARMS:
        np.testing.assert_array_equal(data["Full"].writers[arm],data["Packed"].writers[arm])
        for t in SAVES:
            for w in WORLDS:
                if data["Full"].images[arm,t,w][1]!=data["Packed"].images[arm,t,w][1]:
                    raise ValueError("Visual route changed for a displayed sample")
    return SimpleNamespace(rate=rate,lr=lr,items=data,truth=data["Packed"].truth)


def acquisition(data):
    p = Page()
    text = p.text
    text(28,25,"VM 00295    /    FIRST D VISIT",13,GOOD,True)
    text(932,25,"Guard    ·    Visual selection    ·    No replay",15,NOTE,True,"rm")
    text(28,66,"Can small contexts learn D as quickly?",24,INK,True)
    text(28,106,"Three contexts start identical. One gets every D episode. A visual key chooses a context for each test history.",15,NOTE)
    text(28,153,"Full",17,TIE,True)
    text(163,153,f"{WIDTH:,} writable values per context at 0.00003",16,INK)
    text(28,193,"Packed",17,GOOD,True)
    text(163,193,f"{PRIVATE:,} writable values per context at {data.lr:.5f}   ·   {data.rate} from VM 00294",16,INK)
    text(28,234,"Packed shares frozen matrices and position embeddings. Both the writable subset and learning rate change.",15,NOTE)
    labels = ("A","D","Joint","Food","D forced","D suffix")
    text(28,282,"Ticks",14,NOTE,True)
    for i,label in enumerate(labels):
        text(248+126*i,282,label,15,NOTE,True,"mm")
    for i,t in enumerate(FIRST_VISIT):
        y = 319+64*i
        if i!=1:
            p.box(23,y-16,937,y+43,PALE)
        text(28,y+13,f"{t//1000}k",15,INK,True)
        for j,size in enumerate(SIZES):
            text(103,y+27*j,size,15,COLORS[j+2],True)
            row = data.items[size].scores["Guard",t]
            vals = [row["Key"][w] for w in ("A","D","joint","Discs")]+[row[s]["D"] for s in ("First","Auto")]
            for k,v in enumerate(vals):
                text(248+126*k,y+27*j,f"{v:.2f}%",15,INK,k in (1,2),"mm")
    text(28,518,"The first four scores use the visual key. Forced D always uses context 1. Suffix picks by prediction error.",15,NOTE)
    text(28,560,"From 24k onward each reading needs ≥60% joint, ≥80% D and ≥45% food.",16,INK,True)
    return p


def snapshot(data,t):
    p = Page()
    text = p.text
    visit = int(np.searchsorted(ENDS,t))
    label = f"Visit {visit+1}   /   {VISITS[visit][0]} training" if t else "Identical starting predictors"
    title = {BEFORE:"Before A episode 28",AFTER:"After A episode 28",RESUME:"D returns"}
    text(28,25,"VM 00295    /    VISUAL SELECTION",13,GOOD,True)
    text(932,25,f"{t:,} ticks",16,INK,True,"rm")
    text(28,64,title.get(t,label),23,INK,True)
    if t:
        text(430,64,"Last writer",15,NOTE,True)
        for j,arm in enumerate(ARMS):
            writer = data.items["Packed"].writers[arm][t//500-1]
            text(741+191*j,64,f"{arm}    #{writer+1}",16,COLORS[2*j+1],True,"rm")
    xs = (139,286,433,580,727,874)
    text(xs[0],116,"Last input",15,NOTE,True,"mm")
    text(xs[-1],116,"Truth",15,NOTE,True,"mm")
    for i,(size,arm) in enumerate(RUNS):
        text(xs[i+1],116,f"{size} {arm}",15,COLORS[i],True,"mm")
    for j,w in enumerate(WORLDS):
        y = 144+120*j
        now,truth = data.truth[w,0 if w=="Discs" else AGE]
        panel(p,xs[0],y,84,now)
        panel(p,xs[-1],y,84,truth[HORIZON[w]-1])
        text(24,y+24,w,16,INK,True)
        text(24,y+56,f"+{HORIZON[w]}",16,NOTE,True)
        for i,(size,arm) in enumerate(RUNS):
            row = data.items[size]
            frames,choice = row.images[arm,t,w]
            panel(p,xs[i+1],y,84,frames[choice],COLORS[i])
            pct = row.scores[arm,t]["Key"][w]
            text(xs[i+1],y+103,f"#{choice+1}    {pct:.2f}%",14,COLORS[i],True,"mm")
    p.box(28,507,932,508,P.GRID)
    text(28,534,"Joint accuracy",17,INK,True)
    for i,(size,arm) in enumerate(RUNS):
        joint = data.items[size].scores[arm,t]["Key"]["joint"]
        text(xs[i+1],534,f"{joint:.2f}%",17,COLORS[i],True,"mm")
    text(28,577,"Context IDs refer to the first board at age 3 and the first Discs history. Scores cover all histories. Discs uses food.",14,NOTE)
    return p


def forced(data,size,arm,t):
    return data.items[size].scores[arm,t]["First"]["D"]


def retention(data):
    p = Page()
    text = p.text
    text(28,25,"VM 00295    /    CONTEXT 1 ONLY",13,GOOD,True)
    text(932,25,"D at +7    ·    First board, age 3",15,NOTE,True,"rm")
    text(28,63,"How much D survives one A episode?",24,INK,True)
    text(28,100,"Spread trains context 1 on A episode 28. Guard keeps training context 3. Here context 1 predicts every time.",15,NOTE)
    times = (BEFORE,AFTER,ENDS[2],RESUME,ENDS[3])
    for j,(label,t) in enumerate(zip(("Before","After","End of A","D returns","End of D"),times)):
        x = 163+115*j
        text(x,139,label,14,INK,True,"mm")
        text(x,161,f"{t:,}",14,NOTE,True,"mm")
    text(738,151,"Truth +7",14,GOOD,True,"mm")
    text(865,139,"A episode 28",14,INK,True,"mm")
    text(865,161,"D change",14,NOTE,True,"mm")
    for i,(size,arm) in enumerate(RUNS):
        y = 184+89*i
        text(28,y+19,size,15,COLORS[i],True)
        text(28,y+44,arm,15,COLORS[i],True)
        for j,t in enumerate(times):
            x = 163+115*j
            panel(p,x,y,60,data.items[size].images[arm,t,"D"][0][0])
            text(x,y+75,f"{forced(data,size,arm,t):.2f}%",14,INK,True,"mm")
        panel(p,738,y,60,data.truth["D",AGE][1][6])
        diff = forced(data,size,arm,AFTER)-forced(data,size,arm,BEFORE)
        text(865,y+32,f"{diff:+.2f} pts",16,COLORS[i],True,"mm")
    text(28,571,"D accuracy covers all letters. D returns is the first reading after 500 ticks back on D.",15,NOTE)
    return p


def progress(run,arm):
    rows = {t:run.scores[arm,t]["Key"] for t in SAVES}
    first = next((t for t in SAVES if passes(rows[t])),None)
    hits = sum(passes(rows[t]) for t in REQUIRED)
    low = [min(rows[t][w] for t in REQUIRED) for w in ("joint","D","Discs")]
    joint = [rows[t]["joint"] for t in ENDS]
    return SimpleNamespace(first=first,hits=hits,low=low,joint=joint,mean=np.mean(joint))


def endpoints(data):
    p = Page()
    text = p.text
    text(28,34,"Which runs keep all three scores above target?",24,INK,True)
    text(28,76,"Visit ends show joint accuracy. A joint hit needs both answers correct on a +7 conflict. Food uses +8.",15,NOTE)
    reports = [progress(data.items[size],arm) for size,arm in RUNS]
    for j,title in enumerate(("D   96k","Discs   336k","A   576k","D   816k","Mean")):
        text(270+151*j,120,title,15,NOTE,True,"mm")
    for i,((size,arm),row) in enumerate(zip(RUNS,reports)):
        y = 155+31*i
        if i==3:
            p.box(23,y-15,937,y+15,PALE)
        text(28,y,f"{size} {arm}",15,COLORS[i],True)
        for j,v in enumerate((*row.joint,row.mean)):
            text(270+151*j,y,f"{v:.2f}%",15,INK,j==4,"mm")
    text(28,300,"First pass uses all readings. Counts and minima cover every reading from 24k through 816k.",15,NOTE)
    for j,title in enumerate(("First pass","Passed","Min joint","Min D","Min food")):
        text(270+151*j,339,title,15,NOTE,True,"mm")
    for i,((size,arm),row) in enumerate(zip(RUNS,reports)):
        y = 374+31*i
        if i==3:
            p.box(23,y-15,937,y+15,PALE)
        text(28,y,f"{size} {arm}",15,COLORS[i],True)
        vals = ["—" if row.first is None else f"{row.first:,}",f"{row.hits} / {len(REQUIRED)}"]+[f"{v:.2f}%" for v in row.low]
        for j,value in enumerate(vals):
            text(270+151*j,y,value,15,INK,j==1,"mm")
    gap = reports[3].mean-reports[2].mean
    text(28,518,f"Packed Guard minus Full Guard on mean joint    {gap:+.2f} points",17,INK,True)
    text(28,566,"Packed Guard needs all readings to pass from 24k and a mean within five points of Full Guard.",15,NOTE)
    return p


def scenes(data):
    yield acquisition(data),9*FPS
    for t in SAVES:
        extra = 27 if t in (BEFORE,AFTER) else 8 if t in (*ENDS,RESUME,24000,48000) else 0
        yield snapshot(data,t),6+extra
    yield retention(data),10*FPS
    yield endpoints(data),11*FPS


def render(out,full,rates):
    data = read(out,full,rates)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((acquisition(data),retention(data),endpoints(data))):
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
    for key in ("out","full","rates"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
