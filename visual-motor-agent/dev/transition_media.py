"""Task 00312. Identify which windows update each context and test skill retention."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON
from assignment_media import boards, example
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from handoff_media import COLORS as SLOT_COLORS, SLOTS, window
import readme_images as P
from suffix_media import WORLDS, panel
from transition_inputs import ARMS, FILMS, SAVES


COLORS = ("#a04037",GOOD,TIE)
DISPLAY = range(-12,32)


def inventory(labels,choices):
    """Count updates within each film, keeping skips and mixed destinations separate."""
    mixed = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)!=0
    if choices.shape!=(3,len(mixed)) or choices.max()>3 or (choices[0]==3).any():
        raise ValueError("Wrong update schedule")
    np.testing.assert_array_equal(choices[1],np.where(mixed,3,choices[0]))
    keep = choices[2]!=3
    if keep.sum()!=(~mixed).sum() or (choices[2,keep]!=choices[0,keep]).any():
        raise ValueError("Invalid matched control")
    return np.array([[np.bincount(path[mask],minlength=4) for mask in (~mixed,mixed)] for path in choices])


def training(out):
    counts = np.zeros((3,2,4),int)
    for i in range(FILMS):
        with np.load(out/"inputs"/f"{i}.npz") as f:
            labels,choices = f["labels"],f["choices"]
            counts += inventory(labels,choices)
            if i==0:
                index = (np.arange(len(labels))+int(f["phase"]))//7
                frames = cross_data.render(f["pages"])[index]
                np.testing.assert_array_equal(labels,np.where(np.r_[f["actions"][0],f["actions"]][index],0,2))
                onset = int(np.flatnonzero(np.diff(labels))[0]+1)
                demo = SimpleNamespace(labels=labels,choices=choices,scores=f["scores"],frames=frames,onset=onset)
    return demo,counts


def read(out,full):
    demo,counts = training(out)
    with np.load(full/"Guard"/"selection.npz") as f:
        routes = {w:f[w+"_route"][-1] for w in WORLDS}
    scores,images = {},{}
    for arm in ARMS:
        for t in SAVES:
            row = json.loads((out/arm/f"test_{t}.json").read_text())
            scores[arm,t] = row["Key"]["pct"]
            clips = example(out/arm,t,3)
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w],minlength=3),row["Key"]["choice"][w])
                for age in ((0,) if w=="Discs" else (0,3)):
                    candidates,_ = clips[w,age]
                    choice = routes[w][age*128]
                    images[arm,t,w,age] = candidates[choice,HORIZON[w]-1].copy()
                    if not t:
                        np.testing.assert_array_equal(images[arm,t,w,age],images["All",t,w,age])
    return SimpleNamespace(demo=demo,counts=counts,scores=scores,images=images,truth=boards(),routes=routes)


def event(demo,d):
    p = Page()
    text = p.text
    frame = demo.onset+d
    row = window(demo,frame)
    text(28,26,"VM 00297    /    FIRST TRAINING FILM",13,GOOD,True)
    text(932,26,f"Decision frame {d:+d} relative to the first rule change",15,NOTE,True,"rm")
    text(28,64,"Which examples become updates?",24,INK,True)
    text(932,64,"Mixed rules" if row.labels[0]!=row.labels[-1] else "Single rule",17,INK,True,"rm")
    for j,image in enumerate(demo.frames[frame-20:frame+9:4]):
        x = 78+112*j+(18 if j>=6 else 0)
        panel(p,x,100,83,image)
        text(x,204,"Now" if j==5 else f"{4*j-20:+d}",14,NOTE,True,"mm")
    text(28,245,"24 inputs    ·    Guard chooses the writer",15,INK,True)
    text(932,245,"8 later targets",15,INK,True,"rm")
    for i,label in enumerate(row.labels):
        x = 42+i*28+(8 if i>=24 else 0)
        c = SLOT_COLORS[label]
        p.box(x-12,268,x+12,294,c if i<24 else PALE)
        text(x,281,SLOTS[label],15,"white" if i<24 else c,True,"mm")
    text(28,328,"Rules and actual targets are shown for review. Guard sees only the 24 input frames when choosing a writer.",15,NOTE)
    text(28,375,"Relative frame",14,NOTE,True)
    text(910,375,"Update",14,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 410+39*j
        text(28,y,arm,16,COLORS[j],True)
        for k,delay in enumerate(DISPLAY):
            x = 165+15*k
            if not j and delay%10==0:
                text(x,375,f"{delay:+d}",13,NOTE,True,"mm")
            c = PALE if delay>d else SLOT_COLORS[demo.choices[j,demo.onset+delay-23]]
            p.box(x-6,y-13,x+6,y+13,c)
        choice = row.choices[j]
        text(910,y,SLOTS[choice],17,SLOT_COLORS[choice],True,"mm")
    x0 = 165-15*DISPLAY.start-7
    p.box(x0-1,391,x0+1,507,INK)
    text(28,540,"Each colored mark shows where training goes eight frames after the decision. Gray marks skips.",15,NOTE)
    text(28,574,"Pure skips every mixed window. Matched skips the same number at random in each film.",16,INK,True)
    return p


def forecasts(data,t,age=3):
    p = Page()
    text = p.text
    text(28,25,"VM 00297    /    OPEN TEST",13,GOOD,True)
    text(932,25,f"First board, age {age}    ·    First Discs history",15,NOTE,True,"rm")
    text(28,65,f"After {t:,} training ticks",24,INK,True)
    text(28,104,"All three policies use the same frozen visual keys on these independent histories. Only training differs.",15,NOTE)
    for j,title in enumerate(("Last input",*ARMS,"Answer")):
        text(188+166*j,144,title,16,COLORS[j-1] if 1<=j<=3 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 166+119*j
        a = age if w!="Discs" else 0
        last,future = data.truth[w,a]
        text(28,y+16,"Food" if w=="Discs" else w,16,INK,True)
        text(28,y+43,f"+{HORIZON[w]}",15,NOTE,True)
        text(28,y+70,"Slot "+SLOTS[data.routes[w][a*128]],15,NOTE,True)
        panel(p,188,y,84,last)
        panel(p,852,y,84,future[HORIZON[w]-1])
        for k,arm in enumerate(ARMS):
            x = 354+k*166
            panel(p,x,y,84,data.images[arm,t,w,a],COLORS[k])
            text(x,y+103,f"{data.scores[arm,t][w]:.2f}%",15,COLORS[k],True,"mm")
    p.box(28,523,932,524,P.GRID)
    text(28,559,"Joint across all conflicts",16,INK,True)
    for k,arm in enumerate(ARMS):
        text(354+k*166,559,f'{data.scores[arm,t]["joint"]:.2f}%',18,COLORS[k],True,"mm")
    return p


def passes(row):
    return row["joint"]>=60 and row["D"]>=80 and row["Discs"]>=45


def effects(scores,arm):
    rows = [scores[arm,t] for t in SAVES]
    gap = [scores[arm,t]["joint"]-scores["Pure",t]["joint"] for t in SAVES[-3:]]
    return SimpleNamespace(hits=sum(map(passes,rows)),gap=gap,mean=np.mean(gap),
                           joint=np.mean([r["joint"] for r in rows[-3:]]),
                           change=rows[-1]["joint"]-rows[0]["joint"])


def trajectory(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00297    /    OPEN SKILL TESTS",13,GOOD,True)
    text(932,26,"32 training films   ·   3,000 frames each",15,NOTE,True,"rm")
    text(28,66,"Do updates near a switch affect later accuracy?",24,INK,True)
    text(28,106,"Percent correct on independent histories. Joint requires both +7 answers on conflicts. Food uses +8.",15,NOTE)
    text(28,181,"Ticks",15,INK,True)
    for k,arm in enumerate(ARMS):
        x = 234+283*k
        text(x,148,arm,17,COLORS[k],True,"mm")
        for j,label in enumerate(("A","D","Joint","Food")):
            text(x-99+66*j,181,label,14,NOTE,True,"mm")
        if k:
            p.box(x-141,138,x-140,478,P.GRID)
    for i,t in enumerate(SAVES):
        y = 215+34*i
        if i in (0,5,6,7):
            p.box(23,y-16,937,y+16,PALE)
        text(28,y,f"{t//1000}k" if t>=1000 else str(t),15,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            for j,metric in enumerate(("A","D","joint","Discs")):
                text(135+283*k+66*j,y,f"{row[metric]:.2f}",14,COLORS[k] if j==2 else INK,j==2,"mm")
    text(28,497,"Final change in joint",15,INK,True)
    for k,arm in enumerate(ARMS):
        row = effects(data.scores,arm)
        text(310+246*k,497,f"{arm}  {row.change:+.2f} pts",16,COLORS[k],True,"mm")
    text(28,541,"The shaded readings show the common start and the three late tests. A, D and Discs contexts are available.",14,NOTE)
    text(28,575,"All readings use the nearest visual key. Testing never changes the weights or keys.",16,INK,True)
    return p


def comparison(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00297    /    TRAINING EXPOSURE",13,GOOD,True)
    text(932,26,"One 96,000-frame stream   ·   No replay",15,NOTE,True,"rm")
    text(28,66,"How many mixed examples reached each context?",23,INK,True)
    text(28,104,"An example is mixed if the rule changes anywhere in its 32 frames, even at the first target.",15,NOTE)
    for i,title in enumerate(("Pure updates","Mixed to A","Mixed to D","Mixed to Discs","Total updates","Skipped")):
        text(190+135*i,144,title,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        pure,mixed = data.counts[k]
        values = (pure[:3].sum(),mixed[2],mixed[0],mixed[1],data.counts[k,:,:3].sum(),pure[3]+mixed[3])
        y = 180+33*k
        text(28,y,arm,15,COLORS[k],True)
        for i,value in enumerate(values):
            text(190+135*i,y,f"{value:,}",15,INK,i==4,"mm")
    text(28,285,"Pure knows the switch times. Matched knows the number of windows to omit in each film and skips at random.",14,NOTE)
    p.box(28,310,932,311,P.GRID)
    text(28,344,"Joint accuracy relative to Pure",19,INK,True)
    for i,title in enumerate(("24k gap","48k gap","96k gap","Mean gap","Mean joint","Passes")):
        text(190+135*i,382,title,14,NOTE,True,"mm")
    for k,arm in enumerate(ARMS):
        row = effects(data.scores,arm)
        y = 414+32*k
        text(28,y,arm,15,COLORS[k],True)
        values = [f"{d:+.2f}" for d in (*row.gap,row.mean)]+[f"{row.joint:.2f}%",f"{row.hits}/{len(SAVES)}"]
        for i,value in enumerate(values):
            text(190+135*i,y,value,15,INK,i==3,"mm")
    text(28,525,"Gaps show changes in percentage points. Each pass needs ≥60% joint, ≥80% D and ≥45% food together.",15,NOTE)
    text(28,565,"All must pass every reading and trail Pure by at most two points at each late test.",16,INK,True)
    return p


def scenes(data):
    for d in DISPLAY:
        yield event(data.demo,d),4+(20 if d in (-1,0,23) else 0)
    for t in SAVES:
        yield forecasts(data,t),2*FPS
    yield forecasts(data,SAVES[-1],0),2*FPS
    yield trajectory(data),10*FPS
    yield comparison(data),11*FPS


def render(out,full):
    data = read(out,full)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((event(data.demo,-1),trajectory(data),comparison(data))):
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
    for key in ("out","full"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
