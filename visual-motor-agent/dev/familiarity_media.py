"""Task 00314. Replay the familiarity marks from a frozen predictor."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from familiarity_run import METHODS
import readme_images as P
from spread_media import COLORS, LABELS, LENGTH, ORDERS, VISITS, WORLDS, history, order_label, source_indices
from suffix_media import panel


ORDER = (2,0,1,3)  # A before D, then motion and the D return.
SLICES = ("Frame 1","Frames 1–7","Open")


def errors(loss):
    if loss.dtype!=np.float32 or loss.shape[-2:]!=(2,2) or not np.isfinite(loss).all():
        raise ValueError("Invalid probe losses")
    return loss.sum(-1)


def marks(scores):
    original,repeat = np.moveaxis(scores,-1,0)
    return np.stack((original>=repeat,original>.125),axis=-1)


def grouped(probes):
    """Count each history once per phase irrespective of the six presentation orders."""
    labels = np.concatenate([np.full(n,w) for w,_,n in VISITS])
    for phase,source in enumerate(SLICES):
        for world in WORLDS:
            block = probes[world] if phase==2 else probes["features"][phase,labels==world]
            yield source,world,errors(block)


def stops(bounds,flags):
    """Visit endpoints and the first D episode the relative mark calls familiar."""
    times = np.column_stack((np.r_[0,bounds[:-1]],bounds-1)).ravel()
    is_d = np.repeat([LABELS[i]=="D" for i in ORDER],np.diff(np.r_[0,bounds]))
    special = np.flatnonzero(is_d & ~flags[:,0])
    focus = int(special[0]) if len(special) else None
    return [(t,t==focus) for t in np.union1d(times,special[:1])]


def read(out,tape):
    report = json.loads((out/"summary.json").read_text())
    with np.load(out/"probe.npz") as f:
        probes = dict(f)
    with np.load(out/"routes.npz") as f:
        paths = f["chosen"]
    views = []
    frames = np.load(tape,mmap_mode="r")
    ids = source_indices(ORDER)
    bounds = np.cumsum([VISITS[j][2] for j in ORDER])
    k = ORDERS.index(ORDER)
    data = errors(probes["features"][0,ids])
    flags = marks(data)
    for j,path in enumerate(paths[0,k]):
        counts = [np.bincount(b,minlength=3) for b in np.split(path,bounds[:-1])]
        np.testing.assert_array_equal(counts,report["results"][0][k][j]["matrix"])
    for t,focus in stops(bounds,flags):
        images,label = history(frames,ids[t],0)
        views.append(SimpleNamespace(images=images,label=label,t=t,focus=focus,bounds=bounds,scores=data[t],
                                     flags=flags[:t+1],paths=paths[0,k,:,:t+1]))
    return report,list(grouped(probes)),views


def slots(path,flags):
    """Counts and unfamiliar counts strictly before the visible assignment."""
    seen = np.bincount(path[:-1],minlength=3)
    marked = np.bincount(path[:-1][flags[:-1]],minlength=3) if flags is not None else None
    return seen,marked


def live(view):
    p = Page()
    text = p.text
    title = "FIRST D MARKED FAMILIAR BY RELATIVE" if view.focus else "FIRST AND LAST EPISODES OF EACH VISIT"
    text(28,26,"VM 00299    /    "+title,13,GOOD,True)
    text(932,26,order_label(ORDER)+"    ·    From frame 1",15,NOTE,True,"rm")
    text(28,65,view.label,23,INK,True)
    text(932,65,f"Episode {view.t+1:,} of {LENGTH:,}",17,NOTE,True,"rm")
    for i,img in enumerate(view.images[3::4]):
        x = 104+150*i
        panel(p,x,97,94,img)
        text(x,212,f"Frame {4*(i+1)}",14,NOTE,False,"mm")
    p.box(622,91,623,221,P.GRID)
    model,repeat = view.scores
    text(28,247,"Forecast from frames 1–16",15,INK,True)
    text(284,247,f"Error {model:.4f}",15,INK,True)
    text(932,247,f"Repeat the encoding of frames 13–16 twice     Error {repeat:.4f}",15,INK,True,"rm")
    text(180,290,"Mark",15,NOTE,True,"mm")
    for j,color in enumerate(COLORS):
        text(348+155*j,290,f"Slot {j+1}",15,color,True,"mm")
    text(932,290,"Assignment",15,NOTE,True,"rm")
    for i,(name,path) in enumerate(zip(METHODS,view.paths)):
        y = 322+33*i
        if name=="Relative":
            p.box(24,y-15,936,y+15,PALE)
        flags = view.flags[:,i-1] if i else None
        seen,unfamiliar = slots(path,flags)
        text(28,y,name,15,INK,True)
        text(180,y,"Ignored" if not i else ("Unfamiliar" if flags[-1] else "Familiar"),15,INK,True,"mm")
        for j,n in enumerate(seen):
            s = (f"{unfamiliar[j]}/{n}" if i else f"{n} total") if n else "Empty"
            text(348+155*j,y,s,15,COLORS[j] if n else NOTE,True,"mm")
        chosen = path[-1]
        verb = "Use" if seen[chosen] else "Open"
        text(932,y,f"{verb} slot {chosen+1}",16,COLORS[chosen],True,"rm")
    text(28,427,"Slots show unfamiliar / total before this episode. A matching majority gets priority. Ties count as familiar.",15,NOTE)
    text(28,465,"●  Current",14,NOTE,False)
    for l,r,j in zip(np.r_[0,view.bounds[:-1]],view.bounds,ORDER):
        text(116+(l+r)/4,465,LABELS[j],14,NOTE,True,"mm")
    for j,path in enumerate(view.paths):
        y = 495+34*j
        text(28,y,METHODS[j],15,INK,True)
        p.box(116,y-9,932,y+9,PALE)
        edges = np.r_[0,np.flatnonzero(np.diff(path))+1,len(path)]
        for a,b in zip(edges,edges[1:]):
            p.box(116+a/2,y-9,116+(b-1)/2,y+9,COLORS[path[a]])
    for mark in view.bounds[:-1]:
        p.box(116+mark/2,480,116+mark/2,579,P.SURFACE)
    for j,path in enumerate(view.paths):
        x,y = 2*116+view.t,2*(495+34*j)
        p.draw.ellipse((x-15,y-15,x+15,y+15),fill=COLORS[path[-1]],outline=P.SURFACE,width=4)
    return p


def frequency(groups):
    p = Page()
    text = p.text
    text(28,26,"VM 00299    /    UNFAMILIAR HISTORIES",13,GOOD,True)
    text(932,26,"Frozen vm-00241   ·   Frames 1–16 predict observed frames 17–24",15,NOTE,True,"rm")
    text(28,65,"How often does each test mark a history unfamiliar?",23,INK,True)
    text(28,105,"Relative marks a forecast if it fails to beat a repeat. Absolute marks any forecast with error above 0.125.",15,NOTE)
    text(28,150,"Start",15,INK,True)
    for x,title in zip((177,320,493,660,851),("World","Forecast error","Mean repeat error","Relative","Absolute")):
        text(x,150,title,15,INK,True,"mm")
    for i,(phase,world,data) in enumerate(groups):
        y = 185+32*i+15*(i//3)
        forecast,repeat = data.T
        if world=="D":
            p.box(23,y-15,937,y+15,PALE)
        if not i%3:
            text(28,y,phase,15,NOTE,True)
        text(177,y,world,15,INK,True,"mm")
        text(320,y,f"{forecast.min():.3f} – {forecast.max():.3f}",15,INK,False,"mm")
        text(493,y,f"{repeat.mean():.3f}",15,INK,False,"mm")
        for x,n in zip((660,851),marks(data).sum(0)):
            text(x,y,f"{n}/{len(data)}   ·   {n/len(data):.1%}",14,INK,world=="D","mm")
    text(28,515,"Error adds latent and pixel mean squared errors. The repeat baseline decodes the latest four-frame clip twice.",14,NOTE)
    text(28,545,"Each start counts the same episodes once, with both D visits combined. Open histories are scored separately.",14,NOTE)
    text(28,575,"The Absolute threshold was chosen after seeing the open A and D ranges. It is a development control.",15,INK,True)
    return p


def summary(report):
    p = Page()
    text = p.text
    text(28,26,"VM 00299    /    ROUTING WITH A FROZEN PREDICTOR",13,GOOD,True)
    text(932,26,"Six orders   ·   Two starts per episode   ·   No weight updates",14,NOTE,True,"rm")
    text(28,67,"Schedules passed",23,INK,True)
    for k,m in enumerate(METHODS):
        text(426+200*k,67,f'{m}  {report["passes"][m]}/12',19,INK,True,"mm")
    text(28,105,"Each cell shows total assignment errors / longest error streak / lowest final open accuracy among the three worlds.",14,NOTE)
    text(28,141,"Start",15,INK,True)
    text(138,141,"Visit order",15,INK,True)
    for k,m in enumerate(METHODS):
        text(426+200*k,141,m,15,INK,True,"mm")
    for i,phase in enumerate(report["results"]):
        for j,order in enumerate(phase):
            y = 170+28*j+180*i
            text(28,y,SLICES[i],14,NOTE)
            text(138,y,order_label(ORDERS[j]),14,INK,True)
            for k,row in enumerate(order):
                x = 426+200*k
                lowest = min(row["open"][w][-1]/(1024 if w=="Discs" else 896) for w in WORLDS)
                if row["passed"]:
                    p.box(x-98,y-13,x+98,y+13,"#d7efe9")
                label = f'{LENGTH-row["correct"]}  /  {row["longest"]}  /  {lowest:.1%}'
                text(x,y,label,15,GOOD if row["passed"] else INK,row["passed"],"mm")
    text(28,521,"Green requires ≥99% correct, at most two errors in a row and ≥95% open accuracy in every world.",14,NOTE)
    text(28,549,"Slots are matched to worlds once per run. The second start uses a random offset per episode shared across orders.",14,NOTE)
    decision = "advances" if report["advance"] else "does not advance"
    text(28,578,f"Relative {decision} to training. Absolute uses a threshold chosen from the open letter histories.",15,INK,True)
    return p


def scenes(report,groups,views):
    yield frequency(groups),12*FPS
    for v in views:
        yield live(v),(5 if v.focus else 3)*FPS
    yield summary(report),12*FPS


def render(out,tape):
    report,groups,views = read(out,tape)
    selected = next((v for v in views if v.focus),views[2])
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((summary(report),frequency(groups),live(selected))):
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
        for page,hold in scenes(report,groups,views):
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
