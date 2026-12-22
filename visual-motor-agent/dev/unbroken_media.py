"""Task 00321. Replay the selected slot and separately show its scoring label."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from suffix_media import panel
from unbroken_inputs import LENGTH, STARTS
from unbroken_run import PACES, POLICIES, WORLDS


COLORS = ("#a33263","#a75000","#265bb7")
FIRST = 38
TRAIL = 120


def ordered(raw,start):
    """Move the new beginning to frame one, keeping only complete histories."""
    labels,pace = [np.roll(raw[key],-start) for key in ("labels","pace")]
    windows = np.lib.stride_tricks.sliding_window_view(labels,32)
    pure = np.ptp(windows[FIRST-32:],axis=1)==0
    return labels,pace,pure


def destinations(rows,chosen):
    """The archive maps world to slot. Invert it for the scoring overlay only."""
    slots = np.array([rows[k]["mapping"] for k in POLICIES])
    np.testing.assert_array_equal(np.sort(slots),np.tile(np.arange(3),(len(POLICIES),1)))
    return np.take_along_axis(np.argsort(slots),chosen,axis=1)


def read(out):
    summary = json.loads((out/"summary.json").read_text())
    frames = np.load(out/"frames.npy",mmap_mode="r")
    orders = []
    with np.load(out/"stream.npz") as raw, np.load(out/"routes.npz") as routes:
        sizes = [routes[k].shape[-1] for k in WORLDS]
        for i,start in enumerate(STARTS):
            labels,pace,pure = ordered(raw,start)
            rows = summary["results"][i]
            chosen,flags = routes["chosen"][i],routes["flags"][i]
            assigned = destinations(rows,chosen)
            truth = labels[FIRST-1:]
            for k,name in enumerate(POLICIES):
                for mask,field in ((pure,"pure"),(~pure,"mixed")):
                    table = np.bincount(3*truth[mask]+assigned[k,mask],minlength=9).reshape(3,3)
                    np.testing.assert_array_equal(rows[name][field],table)
            orders.append(SimpleNamespace(start=start,labels=labels,pace=pace,pure=pure,rows=rows,
                                          frames=frames,sizes=sizes,chosen=chosen,flags=flags,
                                          assigned=assigned,truth=truth,title=WORLDS[labels[0]]+" first"))
    return orders,summary["preferred"]


def ribbon(p,y,values):
    """Every recorded tick in the last 120, right-aligned at the frame on screen."""
    left = 932-len(values)*6.5
    p.box(152,y-8,932,y+8,PALE)
    edges = np.r_[0,np.flatnonzero(np.diff(values))+1,len(values)]
    for a,b in zip(edges[:-1],edges[1:],strict=True):
        p.box(left+6.5*a,y-8,left+6.5*b,y+8,COLORS[values[a]])


def live(data,tick,caption):
    p = Page()
    text = p.text
    j = tick-FIRST
    world = data.truth[j]
    text(28,29,f"VM 00306    /    {data.title.upper()}    /    {caption.upper()}",14,GOOD,True)
    text(932,29,f"Tick {tick:,}   /   {LENGTH:,}",17,INK,True,"rm")
    text(28,68,f"Source    {WORLDS[world]}",18,COLORS[world],True)
    if world!=1:
        text(236,68,PACES[data.pace[tick-1]],15,NOTE,True,"rm")
    panel(p,132,88,208,data.frames[(data.start+tick-1)%len(data.frames)])
    for x,s in ((286,"Method"),(443,"Raw slot"),(643,"Scored as"),(807,"Unfamiliar?")):
        text(x,69,s,15,NOTE,True)
    for k,name in enumerate(POLICIES):
        y = 111+54*k
        if k%2==0:
            p.box(274,y-25,932,y+25,PALE)
        text(286,y,name,18,INK,True)
        for slot in range(3):
            x = 451+55*slot
            active = data.chosen[k,j]==slot
            p.box(x-19,y-19,x+19,y+19,INK if active else "#d8e1ea")
            text(x,y,str(slot+1),18,P.SURFACE if active else NOTE,True,"mm")
        w = data.assigned[k,j]
        text(678,y,WORLDS[w],19,COLORS[w],True,"mm")
        answer = "—" if k<2 else ("Yes" if data.flags[k,j] else "No")
        text(857,y,answer,17,INK,False,"mm")
    state = "Pure" if data.pure[j] else "Mixed"
    text(28,323,f"{state} 32-frame example",15,INK,True)
    text(286,323,"Each dark square marks the slot selected for the completed example.",15,NOTE)
    text(28,365,f"Scoring labels    /    ticks {max(FIRST,tick-TRAIL+1):,}–{tick:,}",16,INK,True)
    for x,w in zip((669,771,883),(2,1,0),strict=True):
        p.box(x,356,x+17,373,COLORS[w])
        text(x+25,365,WORLDS[w],15,COLORS[w],True)
    part = slice(max(0,j-TRAIL+1),j+1)
    for k,name in enumerate(("Source",*POLICIES)):
        y = 400+k*27
        text(28,y,name,15,INK,True)
        ribbon(p,y,data.truth[part] if not k else data.assigned[k-1,part])
    text(28,547,"The source is the current world. Each initially empty slot receives a scoring label once, after 48,000 frames.",15,NOTE)
    text(28,574,"Radius uses prior centers. Last checks one error. Seven takes a majority of seven. Model weights stay fixed.",15,NOTE)
    return p


def timely(lags,limit=31):
    return f"{sum(0<=x<=limit for x in lags)}/{len(lags)}"


def metrics(data,k,detail):
    row = data.rows[POLICIES[k]]
    table = np.array(row["pure"])
    if detail:
        used = [f"{n:,}" if n>=0 else "—" for n in row["first"]]
        errors = (data.assigned[k]!=data.truth)&data.pure
        early = errors[:3001-FIRST].sum()
        return (*used,f"{early:,}",f"{errors.sum()-early:,}",*(timely(x) for x in row["pace"]))
    pure = [f"{100*v:.2f}" for v in np.diag(table)/table.sum(1)]
    return (*pure,str(row["longest"]),f'{row["changes"]:,}',timely(row["lags"]),
            timely(row["lags"],100),f'{100*np.min(row["open"]/np.array(data.sizes)):.2f}')


def table(orders,preferred,detail):
    p = Page()
    text = p.text
    text(28,29,"VM 00306    /    CONTINUOUS ASSIGNMENT",14,GOOD,True)
    text(932,29,"One stream   ·   two starts   ·   47,963 decisions each",15,NOTE,True,"rm")
    if detail:
        text(28,71,"How soon does each slot see its first example?",26,INK,True)
        groups = ("First use · tick","Pure errors · ticks","Recovered by +31")
        heads = ("Slot 1","Slot 2","Slot 3","1–3k",">3k",*PACES)
    else:
        text(28,71,"Which methods keep sending examples to the right slot?",25,INK,True)
        groups = ("Pure accuracy · %","Routing","Recovered by","Open")
        heads = (*WORLDS,"Streak","Changes","+31","+100","Min %")
    xs = (191,280,369,470,561,666,764,869)
    for x,s in zip((280,516,764) if detail else (280,516,716,869),groups,strict=True):
        text(x,114,s,15,GOOD,True,"mm")
    for x,s in zip(xs,heads,strict=True):
        text(x,143,s,14,NOTE,True,"mm")
    for i,data in enumerate(orders):
        y = 167+160*i
        text(28,y,data.title.upper(),14,GOOD,True)
        p.box(120,y,932,y+1,P.GRID)
        for k,name in enumerate(POLICIES):
            yy = y+30+31*k
            if k%2==0:
                p.box(28,yy-15,932,yy+15,PALE)
            text(40,yy,name,16,INK,True)
            for x,s in zip(xs,metrics(data,k,detail),strict=True):
                text(x,yy,s,15,INK,False,"mm")
    for x in ((419,612) if detail else (419,612,814)):
        p.box(x,101,x+1,466,P.GRID)
    if detail:
        text(28,492,"First use refers to raw slot numbers. Radius starts with frozen centers. The other methods begin empty.",15,NOTE)
        text(28,519,"The first 3,000 ticks include the first sequence of letters and 500 Discs frames. The rest span 15 more sequences.",15,NOTE)
        text(28,546,"Recovery requires eight correct assignments in a row. Columns group switches by the pace after the change.",15,NOTE)
        text(28,573,"Even a short visit counts. All eight hits can come from mixed windows before the writer switches away again.",15,NOTE)
    else:
        text(28,492,"Pure means one world across all 32 frames. Streak is the longest pure error run. Changes count raw slot switches.",14,NOTE)
        text(28,519,"Recovery counts switches followed by eight correct choices starting within the stated delay. Open uses final keys.",14,NOTE)
        text(28,546,"Each start requires ≥99% per world, streak ≤8, ≥95% recovery by +31 and ≥95% open accuracy per world.",14,NOTE)
        verdict = f"{preferred} is the preferred cold method." if preferred else "No cold method passes both starts."
        text(28,574,verdict+"   These are writer decisions with frozen predictors.",16,INK,True)
    return p


def excerpts(labels):
    """Predetermined transitions from the source alone. Ticks are one-based."""
    switches = np.flatnonzero(np.diff(labels))+2
    motion = switches[labels[switches-1]==1][0]
    yield "Opening",range(FIRST,FIRST+40)
    yield "First two changes",range(switches[0]-30,switches[1]+51,2)
    yield "First motion",range(motion-30,motion+51)
    for title,t in (("Return to letters",motion+500),("Last letter change",switches[-2])):
        yield title,range(t-30,t+51,2)


def scenes(orders,summary,detail):
    for data in orders:
        for title,ticks in excerpts(data.labels):
            for t in ticks:
                yield live(data,t,title),1
    yield detail,8*FPS
    yield summary,9*FPS


def render(out):
    orders,preferred = read(out)
    summary,detail = [table(orders,preferred,d) for d in (False,True)]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((summary,live(orders[0],2532,"First motion"),detail)):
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
        for page,hold in scenes(orders,summary,detail):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
