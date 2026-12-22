"""Task 00316. Align the recorded probe windows on one 32-frame history."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from envelope_inputs import VISITS
from envelope_media import totals
from familiarity_media import ORDER
import readme_images as P
from spread_media import LENGTH, ORDERS, WORLDS, order_label, source_indices
from suffix_media import panel
from window_inputs import METHODS


# Start of context, start of target and stop, all zero-based and half-open.
WINDOWS = ((0,16,24),(8,24,32),(0,24,32))
HISTORY,TARGET = "#3151a3","#a34d22"
A_START,A_END = 672,1152


def first_examples(offset):
    """First A at each starting phase of the seven-frame clock, then the first D."""
    for start in range(7):
        rows = np.flatnonzero(offset[A_START:A_END]==start)
        if not len(rows):
            raise ValueError("Missing A start frame")
        yield A_START+int(rows[0])
    yield 0


def example(i,start,digest):
    block,local = (2,i-A_START) if A_START<=i<A_END else (0,i)
    world,first,n = VISITS[block]
    if not 0<=local<n:
        raise ValueError("Expected an A or initial D example")
    frames = cross_data.render(cross_data.episode(world,first+local)[start:start+32])
    np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),digest)
    return frames,world,local


def changed(flags):
    """For paired A errors, count gained and lost unfamiliar marks separately."""
    old,new = flags[:,:-1],flags[:,1:]
    return np.stack(((~old & new).sum(0),(old & ~new).sum(0)),axis=1)


def mark_rows(flags,offset):
    """A by start frame, then all A, both D visits and the motion histories."""
    a = flags[A_START:A_END]
    for j in range(7):
        yield f"A   ·   start {j+1}",a[offset[A_START:A_END]==j]
    yield "All A",a
    yield "All D",np.concatenate((flags[:192],flags[A_END:]))
    yield "All Discs",flags[192:A_START]


def read(out,cal):
    report = json.loads((out/"summary.json").read_text())
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(cal/"fresh.npz") as f,np.load(out/"timing.npz") as g:
        offset,loss,digests = f["offset"],g["loss"][2],g["sha256"][2]
        np.testing.assert_array_equal(loss[:,0],f["loss"][:,0],strict=True)
    with np.load(out/"routes.npz") as f:
        paths = f["chosen"][2,ORDERS.index(ORDER)]
    index = np.argsort(source_indices(ORDER))
    costs = loss.sum(-1)
    flags = costs>limit
    views = []
    for i in first_examples(offset):
        start = int(offset[i])
        images,world,local = example(i,start,digests[i])
        views.append(SimpleNamespace(images=images,world=world,local=local,start=start,error=costs[i],
                                     limit=limit,marks=flags[i],slots=paths[:,index[i]]))
    return report,list(mark_rows(flags,offset)),views


def live(view):
    p = Page()
    text = p.text
    selection = "FIRST A AT EACH START FRAME" if view.world=="A" else "FIRST D IN THIS ORDER"
    text(28,26,"VM 00301    /    "+selection,13,GOOD,True)
    text(932,26,"Seed 315    ·    "+order_label(ORDER),15,NOTE,True,"rm")
    text(28,66,f"{view.world}   ·   Episode {view.local+1} of this visit   ·   Start frame {view.start+1}",22,INK,True)
    text(932,66,f"Unfamiliar if error > {view.limit:.5f}",16,INK,True,"rm")
    for j,img in enumerate(view.images[3::4]):
        x = 84+113*j
        panel(p,x,99,88,img)
        text(x,211,f"Frame {4*(j+1)}",14,NOTE,False,"mm")
    for x,c,s in ((133,HISTORY,"Predict from"),(309,TARGET,"Check against")):
        p.box(x,250,x+18,264,c)
        text(x+28,257,s,15,INK,True)
    for x,s in zip((650,778,894),("Error","Mark","Slot")):
        text(x,257,s,15,NOTE,True,"mm")
    for i,(name,(start,split,stop)) in enumerate(zip(METHODS,WINDOWS)):
        y = 301+52*i
        text(28,y,name,16,INK,True)
        p.box(132,y-17,580,y+17,PALE)
        for a,b,c in ((start,split,HISTORY),(split,stop,TARGET)):
            p.box(132+14*a,y-17,131+14*b,y+17,c)
            text(132+7*(a+b),y,f"{a+1}–{b}",15,"#ffffff",True,"mm")
        text(650,y,f"{view.error[i]:.5f}",15,INK,True,"mm")
        text(778,y,"Unfamiliar" if view.marks[i] else "Familiar",15,INK,False,"mm")
        text(894,y,str(view.slots[i]+1),16,INK,True,"mm")
    text(28,462,"Early and Short use 16 frames each. Shifting by eight frames changes the target.",15,NOTE)
    text(28,494,"Full and Short check the same eight images. Full includes the first eight frames as extra context.",15,NOTE)
    text(28,527,"Each method has its own slots. All use the same visual key from frames 1–24.",15,NOTE)
    text(28,566,"Only completed examples are assigned to slots. Open decisions never see the targets or marks.",15,INK,True)
    return p


def distribution(rows):
    p = Page()
    text = p.text
    text(28,26,"VM 00301    /    UNFAMILIAR MARKS",13,GOOD,True)
    text(932,26,"Seed 315    ·    1,632 histories counted once each",15,NOTE,True,"rm")
    text(28,65,"Does the mark depend on when the episode starts?",23,INK,True)
    text(28,104,"Each bar is the fraction marked unfamiliar. Both D visits are pooled. All three methods use the same cutoff.",15,NOTE)
    xs = (281,551,821)
    for x,title in zip(xs,("Early    1–16 → 17–24","Short    9–24 → 25–32","Full    1–24 → 25–32")):
        text(x,143,title,15,INK,True,"mm")
    for i,(label,data) in enumerate(rows):
        y = 179+31*i+(13 if i>=7 else 0)
        text(28,y,label,15,INK,i>=7)
        for j,(x,n) in enumerate(zip(xs,data.sum(0))):
            p.box(x-105,y-8,x+16,y+8,PALE)
            if n:
                p.box(x-105,y-8,x-105+121*n/len(data),y+8,GOOD if j==2 else NOTE)
            text(x+105,y,f"{n}/{len(data)}",15,INK,i>=7,"rm")
    p.box(28,497,932,498,P.GRID)
    shift,extend = changed(dict(rows)["All A"])
    text(28,530,f"Moving the 16-frame history forward adds {shift[0]} unfamiliar marks on A and removes {shift[1]}.",15,NOTE)
    text(28,565,f"At the same target, adding eight earlier frames adds {extend[0]} unfamiliar marks on A and removes {extend[1]}.",15,INK,True)
    return p


def summary(report):
    p = Page()
    text = p.text
    text(28,26,"VM 00301    /    ASSIGNMENTS AND OPEN IDENTIFICATION",13,GOOD,True)
    text(932,26,"Six orders per test    ·    No weight updates",15,NOTE,True,"rm")
    text(28,65,"Can 24 frames of context recover the right assignments?",23,INK,True)
    text(28,106,"Passes",15,INK,True)
    xs = (229,382,531,680,856)
    for x,s in zip(xs,("First","Offset","Seed 315","Total","Perfect on 315")):
        text(x,106,s,15,NOTE,True,"mm")
    for k,method in enumerate(METHODS):
        y = 141+31*k
        if k==2:
            p.box(24,y-15,936,y+15,PALE)
        text(28,y,method,15,INK,True)
        counts,perfect = totals(report,k)
        values = [f"{n}/6" for n in counts]+[f'{report["passes"][method]}/18',f"{perfect}/6"]
        for x,s in zip(xs,values):
            text(x,y,s,15,INK,True,"mm")
    text(28,245,"Seed 315",15,INK,True)
    text(932,245,"Assignment errors / longest error streak / lowest open accuracy",15,NOTE,True,"rm")
    for k,m in enumerate(METHODS):
        text(336+235*k,281,m,15,INK,True,"mm")
    for j,order in enumerate(report["results"][2]):
        y = 312+29*j
        text(28,y,order_label(ORDERS[j]),15,INK,True)
        for k,row in enumerate(order):
            x = 336+235*k
            low = min(row["open"][w][-1]/(1024 if w=="Discs" else 896) for w in WORLDS)
            if row["passed"]:
                p.box(x-111,y-14,x+111,y+14,"#d7efe9")
            label = f'{LENGTH-row["correct"]}  /  {row["longest"]}  /  {low:.1%}'
            text(x,y,label,15,GOOD if row["passed"] else INK,row["passed"],"mm")
    text(28,497,"A pass needs ≥99% correct, at most two errors in a row and ≥95% open accuracy in every world.",14,NOTE)
    text(28,524,"Perfect means zero assignment errors. Open identification uses only the first 24 visible frames.",14,NOTE)
    text(28,551,"First and Offset share recordings. Seed 315 and both earlier tests have all been seen in prior experiments.",14,NOTE)
    decision = "advances" if report["advance"] else "does not advance"
    text(28,579,f"Full {decision}. It needs 18 passes, more than Short, and at most two mistakes per seed 315 order.",15,INK,True)
    return p


def scenes(report,rows,views):
    for view in views:
        yield live(view),7*FPS//2
    yield distribution(rows),12*FPS
    yield summary(report),12*FPS


def render(out,cal):
    report,rows,views = read(out,cal)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    # Start frame three replays vm-00300's first A episode opening slot three.
    for i,page in enumerate((summary(report),distribution(rows),live(views[2]))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (220,160,116,96,72,48):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size<200000:
            break
    else:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"route.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(report,rows,views):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","cal"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
