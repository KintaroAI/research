"""Task 00307. Replay Spread on three representations of the same visual history."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from centering_model import METHODS
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from spread_inputs import VISITS, WORLDS
from spread_media import COLORS, LABELS, LENGTH, assignment, column_labels, decision
from spread_media import history, order_label, source_indices, strip
from spread_run import ORDERS



ORIGINAL = ORDERS.index((0,1,2,3))
A_FIRST = ORDERS.index((2,0,1,3))
STOPS = {ORIGINAL:(0,192,193,672,699,1152), A_FIRST:(0,1,3,479,480,672,1152)}


def actions(keys,paths,ids,t):
    """The representation changes, but all three cutoffs follow Spread."""
    return [decision("Spread",x[ids[:t+1]],p[:t],p[t]) for x,p in zip(keys,paths,strict=True)]


def samples(out,tape,rows):
    views = {}
    frames = np.load(tape,mmap_mode="r")
    with np.load(out/"keys.npz") as f,np.load(out/"routes.npz") as r:
        keys,offset,paths = f["features"][0],f["offset"][0],r["chosen"][0]
        np.testing.assert_array_equal(offset,np.zeros(LENGTH))
        for k,stops in STOPS.items():
            order = ORDERS[k]
            ids = source_indices(order)
            bounds = np.cumsum([VISITS[j][2] for j in order])
            for m,path in enumerate(paths[k]):
                counts = [np.bincount(b,minlength=3) for b in np.split(path,bounds[:-1])]
                np.testing.assert_array_equal(counts,rows[0][k][m]["matrix"])
            for t in stops:
                inputs,caption = history(frames,ids[t],0)
                views[k,t] = SimpleNamespace(frames=inputs,caption=caption,order=order,bounds=bounds,t=t,
                                           actions=actions(keys,paths[k],ids,t),paths=paths[k,:,:t+1])
    for u,v in ((0,480),(192,672),(672,0),(1152,1152)):
        np.testing.assert_array_equal(views[ORIGINAL,u].frames,views[A_FIRST,v].frames)
    return views


def intro(view):
    p = Page()
    text = p.text
    text(28,26,"VM 00292    /    REPRESENTATION",13,GOOD,True)
    text(932,26,"Same first D input in both orders",16,NOTE,True,"rm")
    text(28,68,"Which changes distinguish one rule from another?",24,INK,True)
    strip(p,view.frames)
    text(28,269,"Encode 24 frames as six clips. At each location, subtract a baseline from every visual channel.",16,INK,True)
    for j,detail in enumerate(("Subtract its mean across the six clips and all 16 locations.",
                              "Subtract its six-clip mean at this location.",
                              "Subtract its previous value at this location.")):
        text(28,324+j*52,METHODS[j],18,GOOD,True)
        text(170,324+j*52,detail,17,INK)
    p.box(28,469,932,470,P.GRID)
    text(28,509,"Compare adjacent clips after subtraction. Each episode updates the most similar slot or starts a new one.",15,NOTE)
    text(28,560,"All three methods use the same Spread rule. No predictor is trained in this test.",17,INK,True)
    return p


def live(view):
    p = Page()
    text = p.text
    text(28,26,"VM 00292    /    EPISODE ALLOCATION",13,GOOD,True)
    text(932,26,order_label(view.order),16,NOTE,True,"rm")
    text(28,68,view.caption,23,INK,True)
    text(932,68,f"Episode {view.t+1:,} of {LENGTH:,}",17,NOTE,True,"rm")
    strip(p,view.frames)
    column_labels(p)
    for j,action in enumerate(view.actions):
        assignment(p,302+36*j,METHODS[j],action)
    text(28,415,"Cells show cosine similarity and prior count. Open an empty slot if the best match falls below the cutoff.",15,NOTE)
    for a,b,j in zip(np.r_[0,view.bounds[:-1]],view.bounds,view.order):
        text(116+(a+b)/4,457,LABELS[j],14,NOTE,True,"mm")
    for j,path in enumerate(view.paths):
        y = 490+34*j
        text(28,y,METHODS[j],15,INK,True)
        p.box(116,y-9,932,y+9,PALE)
        edges = np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
        for a,b in zip(edges,edges[1:]):
            p.box(116+a/2,y-9,116+(b-1)/2,y+9,COLORS[path[a]])
    for mark in view.bounds[:-1]:
        p.box(116+mark/2,470,116+mark/2,580,P.SURFACE)
    return p


def occupancy(rows):
    p = Page()
    text = p.text
    text(28,26,"VM 00292    /    SLOT USE",13,GOOD,True)
    text(932,26,"First 24 frames   ·   1,632 episodes",15,NOTE,True,"rm")
    text(28,67,"How many slots does one world occupy?",24,INK,True)
    text(28,108,"Each group shows episodes in slots 1, 2 and 3. Changes count switches within visits.",15,NOTE)
    for i,k in enumerate((ORIGINAL,A_FIRST)):
        top = 148+218*i
        text(28,top,order_label(ORDERS[k]),16,INK,True)
        for j,v in enumerate(ORDERS[k]):
            text(205+152*j,top+31,LABELS[v],15,NOTE,True,"mm")
        text(859,top+31,"Changes",15,NOTE,True,"mm")
        for m,name in enumerate(METHODS):
            row = rows[0][k][m]
            y = top+64+33*m
            if name=="Local":
                p.box(24,y-16,936,y+16,PALE)
            text(28,y,name,15,INK,True)
            for j,counts in enumerate(row["matrix"]):
                for slot,n in enumerate(counts):
                    text(163+152*j+42*slot,y,str(n),15,COLORS[slot] if n else NOTE,bool(n),"mm")
            text(859,y,str(sum(row["changes"])),15,INK,True,"mm")
    text(28,322,"Local and Delta open slot 3 on the second Discs episode. Both then assign every A episode to the D slot.",15,NOTE)
    text(28,540,"With A first, Global puts A and D together. Local fills all three slots by A episode four.",15,NOTE)
    text(28,574,"Delta sends 479 of 480 A episodes to slot 2, then assigns every D episode there.",15,INK,True)
    return p


def lowest_open(row):
    return min(100*row["open"][w][-1]/(1024 if w=="Discs" else 896) for w in WORLDS)


def summary(rows):
    p = Page()
    text = p.text
    text(28,25,"VM 00292    /    ALL SCHEDULES",13,GOOD,True)
    text(932,25,"Six orders   ·   Two slices of the same episodes",15,NOTE,True,"rm")
    text(28,66,"Does a new baseline recover the A-first orders?",24,INK,True)
    text(28,104,"Each cell shows total errors, longest error streak and the lowest final open accuracy across A, D and Discs.",15,NOTE)
    text(28,141,"Start",15,INK,True)
    text(136,141,"Visit order",15,INK,True)
    for k,m in enumerate(METHODS):
        passed = sum(order[k]["passed"] for phase in rows for order in phase)
        text(427+200*k,141,f"{m}    {passed}/12",16,INK,True,"mm")
    for i,phase in enumerate(rows):
        for j,order in enumerate(phase):
            y = 173+30*j+191*i
            text(28,y,("Frame 1","Frame 1–7")[i],14,NOTE)
            text(136,y,order_label(ORDERS[j]),14,INK,True)
            for k,row in enumerate(order):
                x = 427+200*k
                if row["passed"]:
                    p.box(x-98,y-14,x+98,y+14,"#d7efe9")
                label = f'{LENGTH-row["correct"]}  /  {row["longest"]}  /  {lowest_open(row):.1f}%'
                text(x,y,label,15,GOOD if row["passed"] else INK,row["passed"],"mm")
    text(28,551,"Green requires ≥99% correct, a streak of at most two errors and ≥95% open accuracy in every world.",15,NOTE)
    text(28,581,"A single slot per world is matched after the run. The second slice starts at a random frame per episode.",15,NOTE)
    return p


def scenes(views,rows):
    yield intro(views[ORIGINAL,0]),8*FPS
    for k,stops in STOPS.items():
        for t in stops:
            yield live(views[k,t]),2*FPS
    yield occupancy(rows),10*FPS
    yield summary(rows),10*FPS


def render(out,tape):
    rows = json.loads((out/"summary.json").read_text())["results"]
    views = samples(out,tape,rows)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,card in enumerate((summary(rows),occupancy(rows),live(views[A_FIRST,480]))):
        p.image.paste(card.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(116,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"route.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for page,hold in scenes(views,rows):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","tape"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
