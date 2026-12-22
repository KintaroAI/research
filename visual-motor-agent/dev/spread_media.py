"""Task 00305. Replay the routing decisions on two orders of the same episodes."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from spread_inputs import VISITS, WORLDS
from spread_run import METHODS, ORDERS
from suffix_media import panel


COLORS = ("#3843a3",GOOD,"#9b436f")
LABELS = [VISITS[j][0] for j in range(4)]
ENDS = np.cumsum([v[2] for v in VISITS])
LENGTH = int(ENDS[-1])
# Zero-based episode numbers in each order. Include first uses and the same A example.
STOPS = ((0,192,376,672,699,1152),(192,193,219,672,1152))


def order_label(order):
    return " → ".join(LABELS[j] for j in order)


def source_indices(order):
    blocks = np.split(np.arange(LENGTH),ENDS[:-1])
    return np.concatenate([blocks[j] for j in order])


def history(tape,i,start):
    block = int(np.searchsorted(ENDS,i,side="right"))
    world,first,n = VISITS[block]
    local = i+n-ENDS[block]
    number = int(first+local)
    if world=="Discs":
        j = number*500+start
        frames = tape[j:j+24]
    else:
        frames = cross_data.render(cross_data.episode(world,number)[start:start+24])
    return frames,f"{world}   ·   Episode {local+1} of this visit"


def decision(method,keys,previous,chosen):
    """Explain a recorded choice with the sums immediately before that episode."""
    counts = np.bincount(previous,minlength=3)
    norms = np.zeros(3)
    scores = np.full(3,-np.inf)
    for j in np.flatnonzero(counts):
        total = keys[:-1][previous==j].sum(0)
        norms[j] = np.linalg.norm(total)
        scores[j] = keys[-1]@total/norms[j]
    best = int(scores.argmax())
    used = int((counts>0).sum())
    threshold = .75 if method=="High" else .5
    if method=="Spread" and counts[best]>=8:
        threshold = norms[best]/counts[best]-.2
    allocate = used<3 and scores[best]<threshold
    if chosen!=(used if allocate else best):
        raise ValueError("Displayed scores and stored route disagree")
    return SimpleNamespace(counts=counts,scores=scores,cutoff=threshold if 0<used<3 else None,
                           new=allocate,chosen=chosen)


def samples(out,tape,rows):
    views = {}
    frames = np.load(tape,mmap_mode="r")
    with np.load(out/"keys.npz") as f,np.load(out/"routes.npz") as r:
        keys,offset,paths = f["features"][0],f["offset"][0],r["chosen"][0]
        for k,stops in enumerate(STOPS):
            order = ORDERS[k]
            ids = source_indices(order)
            data = keys[ids]
            bounds = np.cumsum([VISITS[j][2] for j in order])
            for m,path in enumerate(paths[k]):
                counts = [np.bincount(b,minlength=3) for b in np.split(path,bounds[:-1])]
                np.testing.assert_array_equal(counts,rows[0][k][m]["matrix"])
            for t in stops:
                inputs,caption = history(frames,ids[t],int(offset[ids[t]]))
                actions = [decision(m,data[:t+1],path[:t],path[t]) for m,path in zip(METHODS,paths[k])]
                views[k,t] = SimpleNamespace(frames=inputs,caption=caption,order=order,bounds=bounds,t=t,
                                           actions=actions,paths=paths[k,:,:t+1])
    a,b = views[0,699],views[1,219]
    np.testing.assert_array_equal(a.frames,b.frames)
    np.testing.assert_allclose(a.actions[2].scores[[0,2]],b.actions[2].scores[:2])
    return views


def strip(p,frames):
    for i,img in enumerate(frames[3::4]):
        panel(p,104+150*i,108,98,img)
        p.text(104+150*i,224,f"Frame {4*(i+1)}",14,NOTE,False,"mm")


def assignment(p,y,title,action):
    p.text(29,y,title,15,INK,True)
    for j,n in enumerate(action.counts):
        s = f"{action.scores[j]:.4f}  ({n})" if n else "Empty"
        p.text(233+157*j,y,s,15,COLORS[j] if n else NOTE,False,"mm")
    s = f"{action.cutoff:.4f}" if action.cutoff is not None else "—"
    p.text(708,y,s,15,NOTE,False,"mm")
    p.text(932,y,("Open" if action.new else "Use")+f" slot {action.chosen+1}",16,COLORS[action.chosen],True,"rm")


def column_labels(p):
    for j,c in enumerate(COLORS):
        p.text(233+157*j,266,f"Slot {j+1}",15,c,True,"mm")
    p.text(708,266,"Cutoff",15,INK,True,"mm")
    p.text(932,266,"Assignment",15,INK,True,"rm")


def live(view):
    p = Page()
    text = p.text
    text(28,26,"VM 00290    /    EPISODE ALLOCATION",13,GOOD,True)
    text(932,26,order_label(view.order),16,NOTE,True,"rm")
    text(28,68,view.caption,23,INK,True)
    text(932,68,f"Episode {view.t+1:,} of {LENGTH:,}",17,NOTE,True,"rm")
    strip(p,view.frames)
    column_labels(p)
    for j,action in enumerate(view.actions):
        assignment(p,302+36*j,METHODS[j],action)
    text(28,415,"Cells show cosine similarity and prior count. Open an empty slot if the best match falls below the cutoff.",15,NOTE)
    for l,r,j in zip(np.r_[0,view.bounds[:-1]],view.bounds,view.order):
        text(116+(l+r)/4,457,LABELS[j],14,NOTE,True,"mm")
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


def collision(views):
    p = Page()
    text = p.text
    text(28,26,"VM 00290    /    SPREAD",13,GOOD,True)
    text(932,26,"Same 28th A episode   ·   Both orders start with D",15,NOTE,True,"rm")
    text(28,68,"One close match, two different assignments",24,INK,True)
    strip(p,views[0,699].frames)
    column_labels(p)
    for i,(view,name) in enumerate(((views[0,699],"Discs before A"),(views[1,219],"A before Discs"))):
        assignment(p,307+42*i,name,view.actions[2])
    text(28,397,"Slots show similarity and prior episode count. D in slot 1 narrowly beats the 27 earlier A episodes in both orders.",14,NOTE)
    p.box(28,425,932,426,P.GRID)
    text(28,462,"Discs first",16,GOOD,True)
    text(175,462,"All three slots are full. This is the only A episode assigned to D.",16,INK)
    text(28,506,"A first",16,GOOD,True)
    text(175,506,"Spread opens slot 3. The two A slots then compete for the rest of the visit.",16,INK)
    text(28,557,"All 480 later Discs episodes go to slot 2, which already contains 372 A episodes.",17,INK,True)
    return p


def occupancy(rows):
    p = Page()
    text = p.text
    text(28,28,"VM 00290    /    ORDER COMPARISON",13,GOOD,True)
    text(932,28,"First 24 frames   ·   1,632 episodes",15,NOTE,True,"rm")
    text(28,71,"Swapping two visits changes which slot is free",24,INK,True)
    text(28,109,"Counts in each cell give episodes assigned to slots 1, 2 and 3. Changes count switches within visits.",15,NOTE)
    for k in (0,1):
        top = 151+186*k
        text(28,top,order_label(ORDERS[k]),15,INK,True)
        for j,v in enumerate(ORDERS[k]):
            text(205+152*j,top+31,LABELS[v],15,NOTE,True,"mm")
        text(859,top+31,"Changes",15,NOTE,True,"mm")
        for i,m in enumerate(METHODS):
            row = rows[0][k][i]
            y = top+65+34*i
            if m=="Spread":
                p.box(24,y-16,936,y+16,PALE)
            text(28,y,m,15,INK,True)
            for j,counts in enumerate(row["matrix"]):
                for s,n in enumerate(counts):
                    text(163+152*j+42*s,y,str(n),15,COLORS[s] if n else NOTE,bool(n),"mm")
            text(859,y,str(sum(row["changes"])),15,INK,True,"mm")
    text(28,535,"Half reuses slot 1 for both letter rules. High spends two slots on Discs when it arrives before A.",15,NOTE)
    text(28,572,"These are assignments only. No predictor receives weight updates or makes forecasts here.",16,INK,True)
    return p


def summary(rows):
    p = Page()
    text = p.text
    text(28,25,"VM 00290    /    ALL SCHEDULES",13,GOOD,True)
    text(932,25,"Six orders   ·   Two slices of the same episodes",15,NOTE,True,"rm")
    text(28,66,"Does a consistent assignment survive every order?",24,INK,True)
    text(28,104,"Each cell shows total errors, longest error streak and the lowest final open accuracy across A, D and Discs.",15,NOTE)
    text(28,141,"Start",15,INK,True)
    text(136,141,"Visit order",15,INK,True)
    for k,m in enumerate(METHODS):
        text(427+200*k,141,m,16,INK,True,"mm")
    for i,phase in enumerate(rows):
        for j,order in enumerate(phase):
            y = 173+30*j+191*i
            text(28,y,("Frame 1","Frame 1–7")[i],14,NOTE)
            text(136,y,order_label(ORDERS[j]),14,INK,True)
            for k,row in enumerate(order):
                x = 427+200*k
                lowest = min(row["open"][w][-1]/(1024 if w=="Discs" else 896) for w in WORLDS)
                if row["passed"]:
                    p.box(x-98,y-14,x+98,y+14,"#d7efe9")
                label = f'{LENGTH-row["correct"]}  /  {row["longest"]}  /  {100*lowest:.1f}%'
                text(x,y,label,15,GOOD if row["passed"] else INK,row["passed"],"mm")
    text(28,551,"Green requires ≥99% correct, a streak of at most two errors and ≥95% open accuracy in every world.",15,NOTE)
    text(28,581,"A single slot per world is matched after the run. The second slice starts at a random frame per episode.",15,NOTE)
    return p


def scenes(views,rows):
    for k,stops in enumerate(STOPS):
        for t in stops:
            yield live(views[k,t]),2*FPS
    yield collision(views),10*FPS
    yield occupancy(rows),10*FPS
    yield summary(rows),12*FPS


def render(out,tape):
    rows = json.loads((out/"summary.json").read_text())["results"]
    views = samples(out,tape,rows)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,card in enumerate((summary(rows),occupancy(rows),collision(views))):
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
