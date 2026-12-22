"""Task 00311. Show which context would receive each moving window."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from handoff_scores import PACES, POLICIES
import readme_images as P
from suffix_media import panel


SLOTS = ("D","Discs","A","Skip")
COLORS = ("#93406b","#874f00","#3151a3","#8b99a7")
PAST,FUTURE = 24,8
MIXED = np.arange(-8,23)
DISPLAY = range(-12,36)


def mixed(labels,choices):
    """Count by switch offset in the 32-frame window and separately by decision delay."""
    onset = np.flatnonzero(np.diff(labels))+1
    if (np.diff(onset)<PAST+FUTURE).any():
        raise ValueError("Ambiguous mixed window")
    raw = np.zeros((4,31,4),int)
    relative = np.zeros_like(raw)
    for t in onset:
        columns = t+MIXED-(PAST-1)
        keep = (columns>=0)&(columns<choices.shape[1])
        routes = choices[:,columns[keep]]
        # Sort destinations as previous rule, new rule, motion, skip.
        rank = np.argsort([labels[t-1],labels[t],1,3])
        rows = np.arange(4)[:,None]
        raw[rows,(22-MIXED[keep])[None,:],routes] += 1
        relative[rows,np.flatnonzero(keep)[None,:],rank[routes]] += 1
    return raw,relative


def read(out):
    report = json.loads((out/"summary.json").read_text())
    totals = {}
    for pace in PACES:
        totals[pace] = np.zeros((4,31,4),int)
        for board in range(8):
            with np.load(out/f"{pace}_{board}.npz") as f:
                labels,choices = f["labels"],f["choices"]
                raw,relative = mixed(labels,choices)
                totals[pace] += relative
                for j,method in enumerate(POLICIES):
                    np.testing.assert_array_equal(raw[j],report["boards"][pace][method][board]["mixed"])
                if pace=="Rapid" and board==0:
                    pages = f["pages"]
                    phase = int(f["phase"])
                    ids = (np.arange(len(labels))+phase)//7
                    demo = SimpleNamespace(labels=labels,choices=choices,scores=f["scores"],
                                           frames=cross_data.render(pages)[ids],
                                           onset=np.flatnonzero(np.diff(labels))+1)
                    np.testing.assert_array_equal(demo.scores.argmax(1),choices[0])
                    np.testing.assert_array_equal(labels,np.where(np.r_[f["actions"][0],f["actions"]][ids],0,2))
    return demo,totals,report["results"]


def window(demo,frame):
    """Return the labels, images and decisions associated with this exact end of history."""
    start = frame-PAST+1
    if start<0 or start>=demo.choices.shape[1]:
        raise ValueError("Incomplete history or outcome")
    return SimpleNamespace(history=demo.frames[start:frame+1],labels=demo.labels[start:frame+1+FUTURE],
                           scores=demo.scores[start],choices=demo.choices[:,start])


def event(demo,index,delay):
    onset = demo.onset[index]
    frame = onset+delay
    before,after = (SLOTS[demo.labels[t]] for t in (onset-1,onset))
    row = window(demo,frame)
    p = Page()
    text = p.text
    text(28,26,"VM 00296    /    FIRST RAPID BOARD",13,GOOD,True)
    text(932,26,f"Switch {index+1}    ·    {before} → {after}    ·    Frame {delay:+d} relative to onset",15,NOTE,True,"rm")
    text(28,67,"Which slot gets the current window?",23,INK,True)
    mixed_here = row.labels[0]!=row.labels[-1]
    text(932,67,"Mixed rules" if mixed_here else "Single rule",17,"#a34d22" if mixed_here else GOOD,True,"rm")
    for j,image in enumerate(row.history[3::4]):
        x = 103+151*j
        panel(p,x,102,95,image)
        text(x,217,("Now" if j==5 else f"{20-4*j} frames ago"),14,NOTE,True,"mm")
    text(28,252,"24 input frames   ·   true rules shown for review",15,INK,True)
    text(932,252,"8 later labels for scoring",14,NOTE,True,"rm")
    for i,label in enumerate(row.labels):
        x = 42+i*28+(8 if i>=PAST else 0)
        c = COLORS[label]
        p.box(x-12,271,x+12,297,c if i<PAST else PALE)
        text(x,284,SLOTS[label],15,"white" if i<PAST else c,True,"mm")
    text(28,327,"Key matches",15,INK,True)
    for j,score in enumerate(row.scores):
        text(293+246*j,327,f"{SLOTS[j]}   {score:.4f}",16,COLORS[j],True,"mm")
    text(28,367,"Relative frame",14,NOTE,True)
    text(930,367,"Now",14,NOTE,True,"rm")
    for j,title in enumerate(("True rule",*POLICIES)):
        y = 398+31*j
        text(28,y,title,15,INK,True)
        for k,delta in enumerate(DISPLAY):
            x = 161+14*k
            if j==0 and delta%10==0:
                text(x,367,f"{delta:+d}",13,NOTE,True,"mm")
            if delta<=delay:
                t = onset+delta
                slot = demo.labels[t] if j==0 else demo.choices[j-1,t-PAST+1]
                c = COLORS[slot]
            else:
                c = PALE
            p.box(x-6,y-11,x+6,y+11,c)
        current = row.labels[PAST-1] if j==0 else row.choices[j-1]
        text(930,y,SLOTS[current],16,COLORS[current],True,"rm")
    x0 = 161-14*DISPLAY.start-7
    p.box(x0-1,381,x0+1,538,INK)
    text(28,569,"Guard keeps its previous slot within 0.05 of the best match. Only Signalled knows when to skip mixed windows.",14,NOTE)
    return p


def composition(totals):
    p = Page()
    text = p.text
    text(28,26,"VM 00296    /    MIXED WINDOWS",13,GOOD,True)
    text(932,26,"Eight boards per pace    ·    Counts by destination",15,NOTE,True,"rm")
    text(28,65,"Where do examples that cross a switch go?",24,INK,True)
    text(28,102,"Each example spans 24 observed and eight later frames. A switch anywhere inside makes it mixed.",15,NOTE)
    for k,pace in enumerate(("Stable","Rapid")):
        x = 28+468*k
        text(x,147,pace,16,INK,True)
        for j,name in enumerate(("Old rule","New rule","Discs","Skip")):
            text(x+143+86*j,147,name,14,NOTE,True,"mm")
        for j,method in enumerate(POLICIES):
            y = 183+30*j
            text(x,y,method,15,GOOD if method=="Guard" else INK,True)
            for i,n in enumerate(totals[pace][j].sum(0)):
                text(x+143+86*i,y,f"{n:,}",15,INK,method=="Guard","mm")
    p.box(28,306,932,307,P.GRID)
    text(28,342,"Guard on Rapid    ·    Which part of the input has changed?",18,INK,True)
    for j,title in enumerate(("Relative frame","New frames seen","Old rule","New rule","Discs","New share")):
        text(98+153*j,384,title,14,NOTE,True,"mm")
    for i,(lo,hi) in enumerate(((-8,-1),(0,7),(8,15),(16,22))):
        y = 419+30*i
        if i%2==0:
            p.box(22,y-15,938,y+15,PALE)
        selector = (lo<=MIXED)&(MIXED<=hi)
        old,new,disc,skip = totals["Rapid"][1,selector].sum(0)
        if skip:
            raise ValueError("Guard cannot skip")
        labels = [f"{lo:+d} to {hi:+d}",f"{lo+1} to {hi+1}" if lo>=0 else "0",
                  f"{old:,}",f"{new:,}",f"{disc:,}",f"{100*new/(old+new+disc):.1f}%"]
        for j,value in enumerate(labels):
            text(98+153*j,y,value,15,GOOD if j==5 else INK,j==5,"mm")
    text(28,562,"Frame 0 is the first changed image. At +23 all 24 visible frames follow the new rule.",15,NOTE)
    return p


def results(rows):
    p = Page()
    text = p.text
    text(28,25,"VM 00296    /    ROUTING ONLY",13,GOOD,True)
    text(932,25,"Eight boards   ·   512 actions each   ·   Seven frames per board",14,NOTE,True,"rm")
    text(28,65,"How quickly does each selector follow a change?",24,INK,True)
    text(28,104,"A and D accuracy and the longest error streak use only single-rule windows. Flips count adjacent slot changes.",14,NOTE)
    xs = (265,360,455,535,642,761,883)
    for x,name in zip(xs,("A","D","Streak","Flips","By +31","By +100","Unresolved")):
        text(x,143,name,14,NOTE,True,"mm")
    for j,pace in enumerate(PACES):
        y = 173+117*j
        text(28,y,pace,15,INK,True)
        for i,method in enumerate(POLICIES):
            row = rows[pace][method]
            dy = y+26*i
            if method=="Guard":
                p.box(22,dy-13,938,dy+13,PALE)
            text(119,dy,method,14,GOOD if method=="Guard" else INK,True)
            scores = [f'{100*row["correct"][k]/row["total"][k]:.2f}%' for k in (1,0)]
            values = scores+[str(row["longest"]),f'{row["changes"]:,}']
            n = row["switches"]
            values += ([f'{row[k]}/{n}' for k in ("within31","within100")]+[str(row["unresolved"])]) if n else ["—"]*3
            for x,value in zip(xs,values):
                text(x,dy,value,14,INK,method=="Guard","mm")
    text(28,520,"Recovery starts at the first of eight correct decisions in a row. Both deadlines include unresolved switches.",14,NOTE)
    text(28,549,"Guard needs ≥99% on both rules, at most eight errors in a row and ≥95% of switches recovered by +31.",14,NOTE)
    text(28,578,"Keys are frozen. Neither learning nor forecast accuracy is tested here.",15,INK,True)
    return p


def scenes(demo,totals,rows):
    for i in range(2):
        for d in DISPLAY:
            extra = 18 if d in (-8,0,23) else 0
            yield event(demo,i,d),4+extra
    yield composition(totals),11*FPS
    yield results(rows),12*FPS


def render(out):
    demo,totals,rows = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((results(rows),composition(totals),event(demo,0,23))):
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
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"route.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(demo,totals,rows):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
