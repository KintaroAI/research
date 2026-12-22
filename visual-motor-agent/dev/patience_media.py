"""Task 00322. Show waiting, first use and sustained motion assignments separately."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from patience_run import DELAYS
import readme_images as P
from suffix_media import panel
from unbroken_media import COLORS, FIRST, TRAIL, ordered, ribbon, timely
from unbroken_run import LENGTH, STARTS, WORLDS


NAMES = tuple(DELAYS)
WAIT = tuple(DELAYS.values())


def streaks(mask):
    """Run lengths through the present tick, with zeros outside each run."""
    t = np.arange(1,len(mask)+1)
    return t-np.maximum.accumulate(np.where(mask,0,t))


def motion(truth,assigned,pure):
    """How often did eight decisions agree while the window was still mixed?"""
    ends = np.flatnonzero(np.diff(np.r_[False,truth==1,False])).reshape(-1,2)
    runs = streaks((truth==1)&(assigned==1))
    clean = streaks((truth==1)&(assigned==1)&pure)
    lags = []
    early = sustained = transient = 0
    for a,b in ends:
        ready = np.flatnonzero(runs[a:b]>=8)
        lag = int(ready[0])-7 if len(ready) else -1
        lags.append(lag)
        mixed = bool(len(ready) and not pure[a+ready[0]])
        later = bool((clean[a:b]>=8).any())
        early += mixed
        sustained += later
        transient += mixed and not later
    a,b = ends[0]
    first = np.flatnonzero(runs[a:b]>0)
    span = 0 if not len(first) else int(np.argmax(np.r_[runs[a+first[0]:b]==0,True]))
    return SimpleNamespace(lags=lags,early=early,sustained=sustained,transient=transient,
                           span=span,longest=int(runs.max()),hits=int((clean>0).sum()))


def read(out,prior):
    summary = json.loads((out/"summary.json").read_text())
    frames = np.load(prior/"frames.npy",mmap_mode="r")
    with np.load(prior/"routes.npz") as original:
        flags,baseline = original["flags"][:,2],original["chosen"][:,2]
    orders = []
    with np.load(prior/"stream.npz") as raw, np.load(out/"routes.npz") as routes:
        np.testing.assert_array_equal(routes["chosen"][:,0],baseline)
        sizes = np.array([routes[k].shape[-1] for k in WORLDS])
        for i,start in enumerate(STARTS):
            labels,_,pure = ordered(raw,start)
            truth = labels[FIRST-1:]
            rows = [summary["results"][i][name] for name in NAMES]
            chosen,request,held = (routes[key][i] for key in ("chosen","request","held"))
            slots = np.array([row["mapping"] for row in rows])
            assigned = np.take_along_axis(np.argsort(slots),chosen,axis=1)
            histories = []
            for k,row in enumerate(rows):
                stats = motion(truth,assigned[k],pure)
                np.testing.assert_equal(row["pace"][2],stats.lags)
                np.testing.assert_equal(row["pure"][1][1],stats.hits)
                np.testing.assert_equal(row["held"],held[k].sum())
                openings = np.flatnonzero(request[k]&~held[k])+FIRST
                np.testing.assert_array_equal(openings,row["first"])
                histories.append(stats)
            orders.append(SimpleNamespace(start=start,labels=labels,truth=truth,pure=pure,rows=rows,
                                          frames=frames,sizes=sizes,chosen=chosen,flags=flags[i],
                                          held=held,count=np.array([streaks(h) for h in held]),
                                          request=request,assigned=assigned,stats=histories,
                                          runs=np.array([streaks((truth==1)&(a==1)) for a in assigned]),
                                          title=WORLDS[labels[0]]+" first"))
    return orders,summary["advance"]


def status(data,k,j):
    if data.held[k,j]:
        return f"Wait  {data.count[k,j]}/{WAIT[k]}"
    return "Open" if data.request[k,j] else "Use"


def legend(p,y):
    for x,w in zip((669,771,883),(2,1,0),strict=True):
        p.box(x,y-9,x+17,y+8,COLORS[w])
        p.text(x+25,y,WORLDS[w],15,COLORS[w],True)


def live(data,tick,caption):
    p = Page()
    text = p.text
    j = tick-FIRST
    world = data.truth[j]
    text(28,29,f"VM 00307    /    {data.title.upper()}    /    {caption.upper()}",14,GOOD,True)
    text(932,29,f"Tick {tick:,}   /   {LENGTH:,}",17,INK,True,"rm")
    text(28,68,f"Source    {WORLDS[world]}",18,COLORS[world],True)
    panel(p,132,88,208,data.frames[(data.start+tick-1)%len(data.frames)])
    for x,s in ((322,"Requests"),(457,"Raw slot"),(610,"Decision"),(747,"Scored as"),(874,"Discs run")):
        text(x,69,s,15,NOTE,True,"mm")
    for k,n in enumerate(WAIT):
        y = 111+54*k
        if k%2==0:
            p.box(268,y-25,932,y+25,PALE)
        text(322,y,str(n),18,INK,True,"mm")
        for slot in range(3):
            x = 405+52*slot
            active = data.chosen[k,j]==slot
            p.box(x-19,y-19,x+19,y+19,INK if active else "#d8e1ea")
            text(x,y,str(slot+1),18,P.SURFACE if active else NOTE,True,"mm")
        state = status(data,k,j)
        text(610,y,state,16,GOOD if state=="Open" else INK,True,"mm")
        w = data.assigned[k,j]
        text(747,y,WORLDS[w],18,COLORS[w],True,"mm")
        text(874,y,str(data.runs[k,j]) if world==1 else "—",18,INK,True,"mm")
    state = "Pure" if data.pure[j] else "Mixed"
    text(28,323,f"{state} 32-frame example",15,INK,True)
    text(281,323,"Latest mark",15,NOTE)
    text(393,323,"Unfamiliar" if data.flags[j] else "Familiar",15,INK,True)
    text(932,323,"Dark square = actual slot selected",15,NOTE,True,"rm")
    text(28,365,f"Scoring labels    /    ticks {max(FIRST,tick-TRAIL+1):,}–{tick:,}",16,INK,True)
    legend(p,365)
    part = slice(max(0,j-TRAIL+1),j+1)
    for k,label in enumerate(("Source",*[f"Need {n}" for n in WAIT])):
        y = 400+k*27
        text(28,y,label,15,INK,True)
        ribbon(p,y,data.truth[part] if not k else data.assigned[k-1,part])
    text(28,547,"A wait sends this completed example to an existing slot. Open starts a new slot. Model weights stay fixed.",15,NOTE)
    text(28,574,"Colors use one match after the stream. Discs run counts consecutive correct choices during motion.",15,NOTE)
    return p


def opening(orders):
    p = Page()
    text = p.text
    text(28,29,"VM 00307    /    FIRST MOTION VISIT",14,GOOD,True)
    legend(p,29)
    text(28,73,"How long does the new motion slot stay active?",26,INK,True)
    text(28,108,"At tick 2,501 the source switches to Discs. At 2,532 all 32 frames belong to Discs.",16,NOTE)
    start,stop = 2493,2553
    x = lambda t: 119+(t-start)*10
    part = slice(start-FIRST,stop-FIRST)
    for i,data in enumerate(orders):
        y = 147+173*i
        text(28,y,data.title.upper(),14,GOOD,True)
        for tick in (2501,2532):
            text(x(tick),y,f"{tick:,}",14,NOTE,True,"mm")
        text(775,y,"Opens",14,NOTE,True,"mm")
        text(880,y,"First run",14,NOTE,True,"mm")
        for k,n in enumerate((0,*WAIT)):
            yy = y+27+k*28
            text(28,yy,f"Need {n}" if k else "Source",15,INK,True)
            w = (data.assigned[k-1] if k else data.truth)[part]
            for j,world in enumerate(w):
                xx = x(start+j)
                p.box(xx,yy-9,xx+10,yy+9,COLORS[world])
                if k and data.held[k-1,part][j]:
                    p.box(xx+3,yy-2,xx+7,yy+2,P.SURFACE)
            if k:
                row = data.rows[k-1]
                t = row["first"][row["mapping"][1]]
                text(775,yy,f"{t:,}",15,INK,False,"mm")
                text(880,yy,str(data.stats[k-1].span),16,INK,n==16,"mm")
        for tick in (2501,2532):
            p.box(x(tick)-1,y+13,x(tick)+1,y+151,INK)
    text(28,495,"Each strip spans ticks 2,493–2,552. White dots mark fallback assignments while the writer waits.",15,NOTE)
    text(28,522,"Color follows the final match of slots to worlds. The opening tick refers to the slot matched to Discs.",15,NOTE)
    text(28,549,"First run counts consecutive motion hits from the first match until the slot changes or the visit ends.",15,NOTE)
    spans = [data.stats[WAIT.index(16)].span for data in orders]
    text(28,576,f"With 16 requests, the first run lasts {spans[0]} tick starting with A and {spans[1]} ticks starting with D.",16,INK,True)
    return p


def metrics(data,k,detail):
    row = data.rows[k]
    if detail:
        stats = data.stats[k]
        classes = "  ".join("U" if 2*h>n else "F" for h,n in zip(row["high"],row["counts"],strict=True))
        return (*[f"{t:,}" for t in row["first"][1:]],str(row["held"]),classes,
                str(stats.early),str(stats.transient),str(stats.sustained),str(stats.longest))
    pure = np.array(row["pure"])
    scores = [f"{100*v:.2f}" for v in np.diag(pure)/pure.sum(1)]
    return (*scores,str(row["longest"]),str(row["changes"]),timely(row["lags"]),
            timely(row["lags"],100),f'{100*np.min(row["open"]/data.sizes):.2f}')


def table(orders,advance,detail):
    p = Page()
    text = p.text
    text(28,29,"VM 00307    /    CONSECUTIVE REQUESTS",14,GOOD,True)
    text(932,29,"Two orders of the same 48,000 frames",15,NOTE,True,"rm")
    if detail:
        text(28,71,"Can eight quick hits hide a failure to stay on Discs?",26,INK,True)
        groups = ((207,"First use · tick"),(426,"Full stream"),(730,"Motion · 16 visits"))
        heads = ("Slot 2","Slot 3","Waits","Final marks","Early","Only early","Pure 8","Best run")
        xs = (160,254,357,467,580,683,777,882)
        dividers = (306,530)
    else:
        text(28,71,"Does waiting help every world in both orders?",26,INK,True)
        groups = ((280,"Pure accuracy · %"),(516,"Routing"),(716,"Recovered by"),(869,"Open"))
        heads = (*WORLDS,"Streak","Changes","+31","+100","Min %")
        xs = (191,280,369,470,561,666,764,869)
        dividers = (419,612,814)
    for x,s in groups:
        text(x,114,s,15,GOOD,True,"mm")
    for x,s in zip(xs,heads,strict=True):
        text(x,143,s,14,NOTE,True,"mm")
    for i,data in enumerate(orders):
        y = 167+160*i
        text(28,y,data.title.upper(),14,GOOD,True)
        p.box(120,y,932,y+1,P.GRID)
        for k,n in enumerate(WAIT):
            yy = y+30+31*k
            if k%2==0:
                p.box(28,yy-15,932,yy+15,PALE)
            text(34,yy,f"Need {n}",15,INK,True)
            for x,s in zip(xs,metrics(data,k,detail),strict=True):
                text(x,yy,s,15,INK,n==16,"mm")
    for x in dividers:
        p.box(x,101,x+1,466,P.GRID)
    if detail:
        text(28,492,"Slot 1 opens at tick 38. Waits count fallback assignments. F and U mark familiar and unfamiliar slots in order 1–3.",14,NOTE)
        text(28,519,"Early counts visits with eight consecutive hits while all eight examples still contain letters. Pure 8 requires eight",14,NOTE)
        text(28,543,"consecutive hits on motion alone. Only early counts early successes that never reach Pure 8 during that visit.",14,NOTE)
        text(28,572,"Best run is the longest streak of correct Discs choices within any motion visit, including mixed examples.",14,NOTE)
    else:
        text(28,492,"Streak counts consecutive pure errors. Changes count slot switches. Recovery needs eight hits starting by +31 or +100.",14,NOTE)
        text(28,519,"Passing needs ≥99% for each world, streak ≤8, ≥95% by +31 and ≥95% on final open lookup for every world.",14,NOTE)
        verdict = "16 passes both orders and improves on 1." if advance else "16 does not advance."
        passing = [f"{n} ({data.title})" for data in orders for n,row in zip(WAIT,data.rows,strict=True) if row["passed"]]
        text(28,548,"Passing settings    "+(", ".join(passing) or "None"),15,INK,True)
        text(28,575,verdict+"   This test assigns completed examples with frozen model weights.",15,NOTE,True)
    return p


def excerpts(labels):
    first = np.flatnonzero(np.diff(labels))[0]+2
    yield "First letter change",range(first-6,first+42)
    yield "First motion",range(2488,2580)
    yield "Return to letters",range(2991,3034,2)
    yield "Second motion",range(5491,5556,2)
    yield "Final motion",range(47491,47556,2)


def scenes(orders,cards):
    for data in orders:
        for title,ticks in excerpts(data.labels):
            for t in ticks:
                yield live(data,t,title),1
    for page in cards:
        yield page,8*FPS


def render(out,prior):
    orders,advance = read(out,prior)
    cards = (opening(orders),table(orders,advance,True),table(orders,advance,False))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate(cards):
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
        for page,hold in scenes(orders,cards):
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
