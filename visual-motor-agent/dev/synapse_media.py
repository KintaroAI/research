"""Task 00337. Compare retention and acquisition under fixed update masks."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import SAMPLES
import competition_inputs as I
from competition_media import CELLS, HUES, RULES, paired
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from folio_eval import decode
from ongoing_media import tick
import readme_images as P
from suffix_media import panel
from synapse_eval import fingerprint, selection
from veto_media import title


DEFAULT = ("Ranked","Shuffled")
COLORS = (NOTE,"#684496","#915425")
FLOORS = dict(joint=60,D=80,E=80,Discs=45)


def passes(pct):
    return all(pct[k]>=v for k,v in FLOORS.items())


def control(base,extra):
    """Put vm-00318 visual, suffix and forced scores on the same scale."""
    rows = {}
    for method,row in extra.items():
        old = base[method]
        if old["D"]["correct"]!=row["D"]:
            raise ValueError("Control D counts disagree")
        rows[method] = dict(pct=dict(old["pct"],E=100*row["E"]/CELLS,DE=100*row["both"]/CELLS),
                            choice=dict(old["choice"],E=row["choice"]),replacement=row["replacement"])
    return rows


def schedule(out,arms,ticks):
    """Reject holes so a missing late result cannot look like a shorter study."""
    if not arms or len(arms)>2 or len(set(arms))!=len(arms):
        raise ValueError("Compare one or two distinct treatments with the control")
    if ticks is None:
        endpoints = []
        for name in arms:
            with np.load(out/name/"training.npz") as f:
                endpoints.append(len(f["chosen"]))
        if len(set(endpoints))!=1 or endpoints[0] not in (6000,I.LENGTH):
            raise ValueError("Require equal training horizons of 6k or 48k")
        ticks = tuple(t for t in I.SAVES if t<=endpoints[0])
    ticks = tuple(ticks)
    if ticks not in (tuple(I.SAVES[:4]),tuple(I.SAVES)):
        raise ValueError("Incomplete reading schedule")
    return ticks


def mask_summary(mask,lengths,before,after):
    if (mask.shape!=before.shape or mask.dtype!=bool or lengths.sum()!=len(mask)
            or (lengths<=0).any() or not np.array_equal(before[mask],after[mask])):
        raise ValueError("Invalid mask or change to a frozen weight")
    return mask,np.count_nonzero(before!=after)


def trial(out,letter,name,ticks,legacy=False):
    root = letter/"Steady" if legacy else out/name
    routes = selection(letter,letter,"Steady") if legacy else selection(out,letter,name)
    with np.load(root/"training.npz") as f:
        writes = f["chosen"][:ticks[-1]]
    scores,clips = {},{}
    for t in ticks:
        with np.load(root/f"{t}.npz") as f:
            values = f["values"]
        if t==0:
            opening = values[1]
        if legacy:
            scores[t] = control(*(json.loads((root/f"{key}_{t}.json").read_text()) for key in ("test","extra")))
        else:
            scores[t] = json.loads((root/f"score_{t}.json").read_text())
        for rule,prefix in zip(RULES,("test","extra"),strict=True):
            route = routes[t][rule]
            np.testing.assert_array_equal(np.bincount(route,minlength=len(values)),scores[t]["Key"]["choice"][rule])
            for j,row in enumerate(SAMPLES["D"]):
                slot = int(route[row])
                path = (root/f"{prefix}_{t}.npz" if legacy else
                        out/"forecasts"/f"{fingerprint(values[slot])}.npz")
                with np.load(path) as f:
                    sample = f[rule+"_sample"]
                clips[t,rule,row//128] = slot,(sample[slot] if legacy else sample)[j,6]
    frozen = np.zeros(len(opening),bool)
    lengths = np.array([len(opening)])
    if (root/"mask.npz").exists():
        with np.load(root/"mask.npz") as f:
            frozen,lengths = f["frozen"],f["lengths"]
    frozen,changed = mask_summary(frozen,lengths,opening,values[1])
    return SimpleNamespace(name=name,n=len(values),scores=scores,clips=clips,writes=writes,frozen=frozen,changed=changed)


def read(out,letter,arms=DEFAULT,ticks=None,*,number=322,same_writes=True):
    ticks = schedule(out,arms,ticks)
    runs = [trial(out,letter,"Full",ticks,True)]+[trial(out,letter,a,ticks) for a in arms]
    pages,truth = paired(cross_data.exam("D"),I.exam())
    for run in runs:
        if same_writes:
            np.testing.assert_array_equal(run.writes,runs[0].writes)
        keys = list(run.clips)
        raw = np.stack([run.clips[k][1] for k in keys]).reshape(-1,2,64,64)
        guesses,_ = decode(raw,np.broadcast_to(np.arange(16),(*raw.shape[:2],16)))
        run.hits = {k:int((g==truth[k[1:]]).sum()) for k,g in zip(keys,guesses.reshape(-1,16),strict=True)}
    return SimpleNamespace(number=number,runs=runs,ticks=ticks,pages=pages,same_writes=same_writes)


def forecast(data,t,age=3):
    p = Page()
    text = p.text
    title(p,data,"VISUAL FORECASTS",f"After {t:,} ticks of E","Same last board, different next letters")
    when = "first" if age==0 else "fourth"
    text(28,103,f"First paired board at its {when} frame. All 16 targets differ at +7. Each slot number is a visual choice.",15,NOTE)
    xs = np.linspace(128,868,3+len(data.runs))
    labels = ("−7","Last input",*(run.name for run in data.runs),"Answer +7")
    for x,label in zip(xs,labels,strict=True):
        text(x,142,label,16,INK,True,"mm")
    for i,rule in enumerate(RULES):
        y = 166+148*i
        text(28,y+50,rule,25,HUES[i],True)
        _,prior,last,right = data.pages[rule,age]
        panel(p,xs[0],y,98,prior)
        panel(p,xs[1],y,98,last)
        panel(p,xs[-1],y,98,right,HUES[i])
        for x,run in zip(xs[2:-1],data.runs,strict=True):
            k = t,rule,age
            slot,frame = run.clips[k]
            panel(p,x,y,98,frame)
            text(x,y+119,f"Slot {slot+1}   ·   {run.hits[k]}/16",14,HUES[i],True,"mm")
    p.box(28,458,932,459,P.GRID)
    text(28,490,"Slot 2 reads",18,INK,True)
    text(28,520,"D histories",15,HUES[0],True)
    text(28,550,"E histories",15,HUES[1],True)
    for x,run in zip(xs[2:-1],data.runs,strict=True):
        text(x,490,run.name,15,INK,True,"mm")
        for i,rule in enumerate(RULES):
            count = run.scores[t]["Key"]["choice"][rule][1]
            text(x,520+30*i,f"{count}/896",15,HUES[i],True,"mm")
    if data.same_writes:
        footer = f"Slot 2 has received {(data.runs[0].writes[:t]==1).sum():,} updates in each run. Predictions always use all weights."
    else:
        footer = "Slot 2 updates so far     "+"      ".join(f"{r.name}  {(r.writes[:t]==1).sum():,}" for r in data.runs)
    text(28,581,footer,14,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    title(p,data,"LEARNING E",f"Visual accuracy (%)    ·    {data.ticks[-1]:,} ticks","How much of rule D survives as E improves?")
    text(28,104,"Full is the unmasked vm-00318 control. D + E counts positions where both forecasts are right at +7.",15,NOTE)
    xs = np.linspace(241,800,len(data.runs))
    text(28,170,"Tick",15,NOTE,True)
    for j,(x,run) in enumerate(zip(xs,data.runs,strict=True)):
        text(x,138,run.name,17,COLORS[j],True,"mm")
        for i,label in enumerate(("D","E","D + E")):
            text(x+(i-1)*86,170,label,15,(*HUES,INK)[i],True,"mm")
    step = 24 if len(data.ticks)>4 else 54
    for i,t in enumerate(data.ticks):
        y = 198+step*i
        if i%2:
            p.box(20,y-step//2+1,940,y+step//2-1,PALE)
        text(28,y,tick(t),15,INK,True)
        for x,run in zip(xs,data.runs,strict=True):
            pct = run.scores[t]["Key"]["pct"]
            for j,key in enumerate(("D","E","DE")):
                text(x+(j-1)*86,y,f"{pct[key]:.2f}",15,(*HUES,INK)[j],True,"mm")
    if len(data.ticks)==4:
        text(28,415,"At 6k",17,INK,True)
        for x,run in zip(xs,data.runs,strict=True):
            pct = run.scores[6000]["Key"]["pct"]
            labels = dict(joint="A+D",D="D",E="E",Discs="food")
            missed = ", ".join(labels[k] for k,v in FLOORS.items() if pct[k]<v)
            text(x,415,"All floors met" if passes(pct) else "Below target   "+missed,14,BAD if missed else GOOD,True,"mm")
    if len(data.runs)>=2:
        a,b = data.runs[1:] if len(data.runs)==3 else data.runs[::-1]
        delta = {k:a.scores[6000]["Key"]["pct"][k]-b.scores[6000]["Key"]["pct"][k] for k in RULES}
        text(28,502,f"6k difference    {a.name} minus {b.name}     D  {delta['D']:+.2f} points     E  {delta['E']:+.2f} points",17,INK,True)
    text(28,541,"Visual floors    A + D joint ≥60%, D ≥80%, E ≥80%, food ≥45%. D + E is diagnostic.",15,NOTE)
    late = [t for t in data.ticks if t>=24000]
    caption = ("Late checks meeting all four floors    "+"     ".join(
        f"{r.name}  {sum(passes(r.scores[t]['Key']['pct']) for t in late)}/{len(late)}" for r in data.runs)
        if late else "Only the first 6,000 ticks are shown. Sustained retention requires all seven checks from 24k to 48k.")
    text(28,575,caption,15,NOTE,True)
    return p


def detail(data):
    p = Page()
    text = p.text
    t = data.ticks[-1]
    title(p,data,"SLOT 2",f"After {t:,} ticks of E","Which coordinates can still learn?")
    ranking = tuple(r.name for r in data.runs[1:])==DEFAULT
    caption = ("Ranked freezes the top half per vector by |weight change| × √Adam second moment. Shuffled picks half at random."
               if ranking else "Dark marks show weights protected against updates in slot 2. All weights still contribute to the forecast.")
    text(28,102,caption,14,NOTE)
    text(157,142,"First 96 coordinates    ·    dark = frozen",14,NOTE,True)
    for x,label in ((707,"Frozen"),(865,"Changed")):
        text(x,142,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        y = 174+j*34
        text(28,y,run.name,15,COLORS[j],True)
        for i,b in enumerate(run.frozen[:96]):
            x = 157+4.7*i
            p.box(x,y-10,x+3.6,y+10,INK if b else "#dbe3ec")
        text(707,y,f"{run.frozen.sum():,}",16,INK,True,"mm")
        text(865,y,f"{run.changed:,}",16,INK,True,"mm")
    text(28,278,f"Counts cover all {len(data.runs[0].frozen):,} private weights in slot 2. Changed compares final and opening values.",15,NOTE)
    p.box(28,301,932,302,P.GRID)
    text(28,336,"Visual scores",17,INK,True)
    text(594,336,"Forced slot 2",15,NOTE,True,"mm")
    text(764,336,"Suffix",15,NOTE,True,"mm")
    xs = (165,242,315,393,474,557,633,726,801,897)
    for x,label in zip(xs,("A","D","E","A + D","Food","D","E","D","E","D → E"),strict=True):
        text(x,368,label,14,NOTE,True,"mm")
    for j,run in enumerate(data.runs):
        row = run.scores[t]
        y = 403+35*j
        text(28,y,run.name,15,COLORS[j],True)
        values = [row["Key"]["pct"][k] for k in ("A","D","E","joint","Discs")]
        values += [row[m]["pct"][k] for m in ("Second","Auto") for k in RULES]
        values.append(100*row["Key"]["replacement"]/CELLS)
        for i,(x,v) in enumerate(zip(xs,values,strict=True)):
            text(x,y,f"{v:.2f}",15,INK,i<5,"mm")
    text(28,521,"All scores are percentages. D → E counts visual forecasts for D that give the matching E answer.",15,NOTE)
    text(28,551,"Forcing slot 2 tests the original D predictor. Suffix selects the slot with least error on eight seen frames.",15,NOTE)
    text(28,580,"A + D requires both letters correct where their targets disagree. Food is scored eight frames ahead.",14,NOTE)
    return p


def scenes(data):
    yield detail(data),7*FPS
    for t in data.ticks:
        yield forecast(data,t),int(FPS*(4 if len(data.ticks)==4 else 1.75))
    yield forecast(data,data.ticks[-1],0),5*FPS
    yield trajectory(data),11*FPS
    yield detail(data),9*FPS


def render(out,letter,arms=DEFAULT,ticks=None):
    data = read(out,letter,arms,ticks)
    save(out,(trajectory(data),detail(data),forecast(data,data.ticks[-1])),scenes(data))


def save(out,pages,movie):
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(600*len(pages))
    for i,page in enumerate(pages):
        chart.image.paste(page.image,(0,1200*i))
        if i:
            chart.box(28,600*i,932,600*i+1,P.GRID)
    image = chart.image.resize((960,600*len(pages)),Image.Resampling.LANCZOS)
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
        for page,hold in movie:
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--letter",type=Path,required=True)
    parser.add_argument("--arms",nargs="+",default=DEFAULT)
    parser.add_argument("--ticks",nargs="+",type=int)
    render(**vars(parser.parse_args()))
