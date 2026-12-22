"""Task 00328. Compare writer activity under two clocks on the same recording."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from entry_run import STARTS as ENTRY
from patience_media import legend
import readme_images as P
from suffix_media import panel
from unbroken_media import COLORS, FIRST, ordered, timely
from unbroken_run import LENGTH, PACES, WORLDS


CLOCKS = ("Regular","Jitter")
METHODS = ("Live","Probe","Aligned")
STARTS = ENTRY[:3]
TRAIL = 100
BAD = "#a33a1d"


def observed(start,loss,view_ids,cost):
    """A 38-frame window starts six frames before the original probe input."""
    indices = (start+np.arange(len(view_ids)-FIRST+1))%len(view_ids)
    ids = view_ids[indices]
    raw = loss[(indices+6)%len(loss)]
    retimed = raw.copy()
    eligible = ids>=0
    retimed[eligible] = cost[ids[eligible]]
    return ids,raw,retimed


def table(labels,pure,assigned):
    truth = labels[FIRST-1:]
    return np.bincount(3*truth[pure]+assigned[pure],minlength=9).reshape(3,3)


def read(out,prior):
    summary = json.loads((out/"summary.json").read_text())
    orders,usage = {},{}
    for name in CLOCKS:
        folder = out/name
        source = prior if name=="Regular" else folder
        frames = np.load(source/"frames.npy",mmap_mode="r")
        loss = np.load(source/"loss.npy").sum(-1)
        with np.load(folder/"views.npz") as views:
            ids,probe = views["id"],views["loss"].sum(-1)
        used = []
        with np.load(source/"stream.npz") as raw,np.load(folder/"routes.npz") as routes:
            sizes = np.array([routes[w].shape[-1] for w in WORLDS])
            choices,temporary = routes["chosen"],routes["held"]
            for i,start in enumerate(STARTS):
                labels,_,pure = ordered(raw,start)
                full = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,38),axis=1)==0
                view,old,new = observed(start,loss,ids,probe)
                used.append(view[view>=0])
                rows = [summary[name][i][k] for k in METHODS]
                assigned = np.take_along_axis(np.argsort([r["mapping"] for r in rows]),choices[i],axis=1)
                for k,row in enumerate(rows):
                    for field,mask in (("pure",pure),("mixed",~pure),("pure38",full)):
                        np.testing.assert_array_equal(table(labels,mask,assigned[k]),row[field])
                orders[name,i] = SimpleNamespace(start=start,labels=labels,pure=pure,full=full,frames=frames,
                                                 view=view,old=old,new=new,rows=rows,sizes=sizes,
                                                 chosen=choices[i],temporary=temporary[i],assigned=assigned)
        joined = np.concatenate(used)
        usage[name] = len(joined),len(np.unique(joined))
    return SimpleNamespace(orders=orders,usage=usage,preferred=summary["preferred"])


def trail(p,x,y,values):
    """Show consecutive decisions, including every tick in each short visit."""
    left = x+3.32*(TRAIL-len(values))
    p.box(x,y-8,x+3.32*TRAIL,y+8,PALE)
    cuts = np.r_[0,np.flatnonzero(np.diff(values))+1,len(values)]
    for a,b in zip(cuts[:-1],cuts[1:],strict=True):
        p.box(left+3.32*a,y-8,left+3.32*b,y+8,COLORS[values[a]])


def side(p,x,name,data,tick):
    text = p.text
    j = tick-FIRST
    world = data.labels[tick-1]
    text(x,75,name+("   ·   7 ticks" if name=="Regular" else "   ·   5 / 7 / 9 ticks"),18,INK,True)
    text(x+432,75,"Source    "+WORLDS[world],17,COLORS[world],True,"rm")
    panel(p,x+79,111,158,data.frames[(data.start+tick-1)%LENGTH])
    for k,policy in enumerate(METHODS):
        y = 137+k*53
        text(x+172,y,policy,15,INK,True)
        w = data.assigned[k,j]
        for slot in range(3):
            active = slot==data.chosen[k,j]
            mid = x+269+40*slot
            p.box(mid-16,y-16,mid+16,y+16,COLORS[w] if active else "#d9e2e9")
            text(mid,y,str(slot+1),16,"white" if active else NOTE,True,"mm")
            if active and data.temporary[k,j]:
                p.box(mid-16,y+19,mid+16,y+23,INK)
        text(x+433,y,WORLDS[w],16,COLORS[w],True,"rm")
    text(x,297,f"Live error   {data.old[j]:.4f}",14,INK,True)
    status = f"Retimed error   {data.new[j]:.4f}" if data.view[j]>=0 else "Fallback to Live"
    text(x+432,297,status,14,NOTE,True,"rm")
    state = "Pure" if data.pure[j] else "Mixed"
    text(x,327,f"{state} over 32    ·    "+("Pure" if data.full[j] else "Mixed")+" over 38",14,NOTE)
    text(x+432,327,f"Ticks {max(FIRST,tick-TRAIL+1):,}–{tick:,}",14,NOTE,True,"rm")
    part = slice(max(0,j-TRAIL+1),j+1)
    for k,label in enumerate(("Source",*METHODS)):
        y = 362+k*33
        text(x,y,label,15,INK,True)
        trail(p,x+100,y,data.labels[FIRST-1:][part] if k==0 else data.assigned[k-1,part])


def sample(data,i,tick,title):
    p = Page()
    text = p.text
    first = WORLDS[data.orders["Regular",i].labels[0]]
    text(28,30,f"VM 00313    /    {first.upper()} FIRST    /    {title.upper()}",14,GOOD,True)
    text(932,30,f"Tick {tick:,}   /   {LENGTH:,}",17,INK,True,"rm")
    for x,name in zip((28,500),CLOCKS,strict=True):
        side(p,x,name,data.orders[name,i],tick)
    p.box(480,55,481,482,P.GRID)
    text(28,504,"Number = active writer slot    ·    Underline = provisional",15,INK,True)
    legend(p,504)
    text(28,542,"Slot colors come from one final match to worlds. The two clocks show the same actions at different speeds.",15,NOTE)
    text(28,573,"Probe retimes the error check. Aligned also retimes the key. All choices use completed observations.",15,NOTE)
    return p


def misses(matrix):
    a = np.array(matrix)
    return a.sum(1)-np.diag(a)


def summarize(orders,k):
    rows = [order.rows[k] for order in orders]
    by_world = np.stack([misses(row["pure"]) for row in rows])
    n = np.stack([np.array(row["pure"]).sum(1) for row in rows])
    pace = [sum((row["pace"][j] for row in rows),[]) for j in range(3)]
    return SimpleNamespace(by_start=by_world.sum(1),by_world=by_world.sum(0),
                           mixed=sum(misses(row["mixed"]).sum() for row in rows),
                           full=sum(misses(row["pure38"]).sum() for row in rows),
                           pure_floor=(1-by_world/n).min(),streak=max(row["longest"] for row in rows),
                           opened=(np.array([row["open"] for row in rows])/orders[0].sizes).min(),
                           passed=[row["passed"] for row in rows],
                           false=sum(row["false_recovery"] for row in rows),pace=pace)


def table_page(data,detail):
    p = Page()
    text = p.text
    text(28,26,"VM 00313    /    CONTINUOUS ROUTING",14,GOOD,True)
    text(932,26,"Three starts   ·   47,963 decisions per start",15,NOTE,True,"rm")
    if detail:
        text(28,67,"Which examples still go to the wrong slot?",25,INK,True)
        groups = ((263,"Pure errors by world"),(461,"Other errors"),(739,"Recovery within 31 ticks"))
        heads = (*WORLDS,"Mixed","Pure 38",*PACES)
        xs = (181,263,345,425,501,622,747,868)
        divides = (385,548)
    else:
        text(28,67,"Can the writer follow a changing display clock?",25,INK,True)
        groups = ((258,"Pure errors by start"),(495,"Lowest accuracy %"),(753,"Across three starts"))
        heads = ("A","D","Discs","Pure","Open","Streak","False","Passed")
        xs = (171,258,345,448,541,651,759,871)
        divides = (395,596)
    for x,s in groups:
        text(x,109,s,15,GOOD,True,"mm")
    for x,s in zip(xs,heads,strict=True):
        text(x,136,s,14,NOTE,True,"mm")
    for i,name in enumerate(CLOCKS):
        y = 164+132*i
        text(28,y,name.upper(),14,GOOD,True)
        p.box(120,y,932,y+1,P.GRID)
        orders = [data.orders[name,j] for j in range(3)]
        for k,method in enumerate(METHODS):
            r = summarize(orders,k)
            yy = y+29+34*k
            if k%2==0:
                p.box(26,yy-16,934,yy+16,PALE)
            text(32,yy,method,16,INK,True)
            if detail:
                values = [f"{n:,}" for n in (*r.by_world,r.mixed,r.full)]+[timely(lags) for lags in r.pace]
            else:
                values = [f"{n:,}" for n in r.by_start]+[f"{100*r.pure_floor:.2f}",f"{100*r.opened:.2f}",
                          f"{r.streak:,}",f"{r.false:,}",f"{sum(r.passed)}/3"]
            for j,(x,s) in enumerate(zip(xs,values,strict=True)):
                color = (GOOD if r.passed[j] else BAD) if not detail and j<3 else INK
                text(x,yy,s,15,color,j<3,"mm")
    for x in divides:
        p.box(x,99,x+1,412,P.GRID)
    if detail:
        text(28,445,"Counts pool the three rotations. Mixed uses the world at the last frame. Pure 38 requires all 38 to agree.",14,NOTE)
        text(28,471,"Recovery counts switches that start an eight-hit streak by +31. The columns use the new pace.",14,NOTE)
        text(28,505,"Eligible windows   /   distinct groups of five source frames",16,INK,True)
        for j,name in enumerate(CLOCKS):
            total,unique = data.usage[name]
            text(28+j*450,536,f"{name}    {total:,}   /   {unique:,}",16,INK,True)
        text(28,572,"Repeated decisions share probe results. Rotations overlap. These are assignments with frozen predictors.",15,NOTE)
    else:
        text(28,445,"Pure means one world across 32 frames. Green marks passing starts. Minima cover all starts and worlds.",14,NOTE)
        text(28,471,"A pass needs ≥99% pure, ≤8 consecutive pure errors, ≥95% open lookup and ≥95% recovery within 31 ticks.",14,NOTE)
        text(28,497,"False counts quick recoveries followed by no correct pure choice on visits that have pure examples. None may occur.",14,NOTE)
        text(28,530,"A candidate must pass all six starts and reduce pure errors on Jitter by at least 50% compared with Live.",14,NOTE)
        verdict = "Preferred method    "+data.preferred if data.preferred else "Neither retiming method advances."
        text(28,569,verdict,17,INK,True)
    return p


def excerpts(orders):
    """Pair the clocks by absolute tick. Select transitions only from the regular source."""
    def switches(i):
        return np.flatnonzero(np.diff(orders["Regular",i].labels))+2
    a = switches(0)
    yield 0,"Opening",range(FIRST,FIRST+76)
    yield 0,"First two changes",range(a[0]-17,a[1]+52)
    for i,t,title in ((0,2501,"First motion"),(0,3001,"Return to letters"),
                      (1,switches(1)[0],"First change"),(2,switches(2)[0],"First change"),
                      (0,47501,"Last motion")):
        yield i,title,range(t-10,t+54)


def scenes(data):
    for i,title,ticks in excerpts(data.orders):
        for t in ticks:
            yield sample(data,i,t,title),1
    yield table_page(data,True),10*FPS
    yield table_page(data,False),10*FPS


def render(out,prior):
    data = read(out,prior)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    change = int(np.flatnonzero(np.diff(data.orders["Regular",0].labels))[0]+2)
    for i,page in enumerate((table_page(data,False),sample(data,0,change,"First regular change"),table_page(data,True))):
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
        for page,hold in scenes(data):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior",type=Path,required=True)
    render(**vars(parser.parse_args()))
