"""Task 00324. Compare fresh starting points and a one-action interruption."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from entry_run import METHODS as NAMES, STARTS
from patience_media import legend, metrics, streaks
from probation_media import activity, state, timing
import readme_images as P
from suffix_media import panel
from unbroken_media import COLORS, FIRST, TRAIL, ordered, ribbon
from unbroken_run import LENGTH, WORLDS


LABELS = ("One","Wait 24","Provisional")
TITLES = ("A first","D first","Discs first","D pulse")


def abandoned(held,request):
    """Count temporary uses whose request sequence ended without a commitment."""
    mask = np.zeros_like(held)
    for a,b in np.flatnonzero(np.diff(np.r_[False,held,False])).reshape(-1,2):
        if b==len(held) or not request[b]:
            mask[a:b] = True
    return mask


def frame(data,tick):
    if data.patch is not None and tick<=len(data.patch):
        return data.patch[tick-1]
    return data.frames[(data.start+tick-1)%len(data.frames)]


def read(out):
    summary = json.loads((out/"summary.json").read_text())
    frames = np.load(out/"frames.npy",mmap_mode="r")
    orders = []
    with np.load(out/"stream.npz") as raw, np.load(out/"pulse.npz") as pulse, np.load(out/"routes.npz") as routes:
        sizes = np.array([routes[k].shape[-1] for k in WORLDS])
        shifted = {k:np.r_[pulse[k],raw[k][len(pulse[k]):]] for k in ("labels","pace")}
        for i,start in enumerate(STARTS):
            labels,_,pure = ordered(shifted if i==3 else raw,start)
            truth = labels[FIRST-1:]
            rows = [summary["results"][i][name] for name in NAMES]
            chosen,request,held = (routes[key][i] for key in ("chosen","request","held"))
            assigned = np.take_along_axis(np.argsort([row["mapping"] for row in rows]),chosen,axis=1)
            dropped = abandoned(held[2],request[2])
            np.testing.assert_equal(dropped.sum(),rows[2]["abandoned"])
            for k,row in enumerate(rows):
                np.testing.assert_equal(row["held"],held[k].sum())
                np.testing.assert_array_equal(timing(chosen[k],request[k],held[k]),
                                              [row["first"],row["committed"]])
                for field,mask in (("pure",pure),("mixed",~pure)):
                    table = np.bincount(3*truth[mask]+assigned[k,mask],minlength=9).reshape(3,3)
                    np.testing.assert_array_equal(row[field],table)
            orders.append(SimpleNamespace(start=start,labels=labels,truth=truth,pure=pure,rows=rows,
                                          frames=frames,patch=pulse["frames"] if i==3 else None,
                                          sizes=sizes,chosen=chosen,held=held,dropped=dropped,
                                          count=np.array([streaks(h) for h in held]),request=request,
                                          assigned=assigned,title=TITLES[i]))
    return orders,summary


def live(data,tick,caption):
    p = Page()
    text = p.text
    j = tick-FIRST
    world = data.truth[j]
    text(28,29,f"VM 00309    /    {data.title.upper()}    /    {caption.upper()}",14,GOOD,True)
    text(932,29,f"Tick {tick:,}   /   {LENGTH:,}",17,INK,True,"rm")
    text(28,68,f"Source    {WORLDS[world]}",18,COLORS[world],True)
    panel(p,132,88,208,frame(data,tick))
    text(286,69,"Method",15,NOTE,True)
    for x,s in ((512,"Raw slot"),(678,"Decision"),(858,"Scored as")):
        text(x,69,s,15,NOTE,True,"mm")
    for k,label in enumerate(LABELS):
        y = 120+70*k
        if k%2==0:
            p.box(270,y-33,932,y+33,PALE)
        text(286,y,label,18,INK,True)
        action,committed = state(data,k,j)
        for slot in range(3):
            x = 454+58*slot
            active = data.chosen[k,j]==slot
            p.box(x-20,y-24,x+20,y+16,INK if active else "#d8e1ea")
            text(x,y-4,str(slot+1),18,P.SURFACE if active else NOTE,True,"mm")
            if committed[slot]:
                p.box(x-20,y+19,x+20,y+24,GOOD)
        text(678,y,action,17,GOOD if action=="Commit" else INK,True,"mm")
        w = data.assigned[k,j]
        text(858,y,WORLDS[w],19,COLORS[w],True,"mm")
    example = "Pure" if data.pure[j] else "Mixed"
    text(28,323,f"{example} 32-frame example",15,INK,True)
    p.box(286,314,304,332,INK)
    text(315,323,"Proposed writer",15,INK,True)
    p.box(560,321,590,326,GOOD)
    text(601,323,"Committed routing key",15,GOOD,True)
    text(28,365,f"Scoring labels    /    ticks {max(FIRST,tick-TRAIL+1):,}–{tick:,}",16,INK,True)
    legend(p,365)
    part = slice(max(0,j-TRAIL+1),j+1)
    for k,label in enumerate(("Source",*LABELS)):
        y = 406+k*32
        text(28,y,label,15,INK,True)
        ribbon(p,y,data.truth[part] if not k else data.assigned[k-1,part])
    if data.patch is None:
        text(28,545,"Wait uses an existing slot. Try uses the new slot while its key is empty. One commits on the first request.",15,NOTE)
    else:
        text(28,545,"One D action interrupts A for seven frames. A then resumes on the changed board. The router gets no alert.",15,NOTE)
    text(28,573,"Colors use the final match of slots to worlds. These are assignments with frozen model weights.",15,NOTE)
    return p


def pulse_range(labels):
    start,stop = np.flatnonzero(np.diff(labels))[:2]+2
    if stop-start!=7 or labels[start-1]!=0 or labels[stop-1]!=2:
        raise ValueError("Expected a seven-tick D interruption in A")
    return start,stop


def compare(orders):
    base,data = orders[0],orders[3]
    start,stop = pulse_range(data.labels)
    p = Page()
    text = p.text
    text(28,29,"VM 00309    /    ONE EXTRA D ACTION",14,GOOD,True)
    for x,w in ((775,2),(875,0)):
        p.box(x,20,x+17,37,COLORS[w])
        text(x+25,29,WORLDS[w],15,COLORS[w],True)
    text(28,72,"What happens when D interrupts A for just seven ticks?",25,INK,True)
    text(28,106,"Only action 21 changes. When A resumes, it continues from the board produced by D.",15,NOTE)
    for i,tick in enumerate(range(start-7,stop+21,7)):
        x = 237+154*i
        text(x,141,f"Tick {tick}",15,NOTE,True,"mm")
        for k,order in enumerate((base,data)):
            y = 163+103*k
            if not i:
                text(28,y+46,order.title,16,INK,True)
            w = order.labels[tick-1]
            panel(p,x,y,88,frame(order,tick),COLORS[w])
    left,right = start-13,start-13+TRAIL
    part = slice(left-FIRST,right-FIRST)
    text(28,383,"Pulse order",15,INK,True)
    text(153,383,f"Ticks {left}–{right-1}     /     D at {start}–{stop-1}     /     dots mark abandoned temporary assignments",15,NOTE)
    for k,label in enumerate(("Source",*LABELS)):
        y = 410+k*26
        text(28,y,label,15,INK,True)
        ribbon(p,y,data.truth[part] if not k else data.assigned[k-1,part])
    for i in np.flatnonzero(data.dropped[part]):
        x = 152+6.5*i
        p.box(x+1.5,486,x+5,490,P.SURFACE)
    text(28,530,"The interruption adds two switches. Seven ticks allow neither a pure 32-frame window nor eight correct choices.",14,NOTE)
    dropped = int(data.dropped[part].sum())
    text(28,564,f"Provisional makes {dropped} temporary assignments here that end without a commitment.",16,INK,True)
    return p


def winners(result):
    return ", ".join(label for k,label in zip(NAMES,LABELS,strict=True) if result[k]) or "None"


def table(orders,summary,detail):
    p = Page()
    text = p.text
    text(28,25,"VM 00309    /    FRESH STREAM",14,GOOD,True)
    text(932,25,"47,963 decisions per start",15,NOTE,True,"rm")
    if detail:
        text(28,62,"Which early assignments lead to permanent keys?",25,INK,True)
        groups = ((227,"Slot 2 · tick"),(400,"Slot 3 · tick"),(615,"Pending requests"),(836,"Errors"))
        heads = ("Active","Commit","Active","Commit","Wait","Try","Dropped","Mixed","False")
        xs = (188,268,361,441,535,606,690,797,886)
        dividers = (315,489,746)
    else:
        text(28,62,"Does routing transfer to three starts on a new stream?",25,INK,True)
        groups = ((280,"Pure accuracy · %"),(516,"Routing"),(716,"Recovered by"),(869,"Open"))
        heads = (*WORLDS,"Streak","Changes","+31","+100","Min %")
        xs = (191,280,369,470,561,666,764,869)
        dividers = (419,612,814)
    for x,s in groups:
        text(x,100,s,15,GOOD,True,"mm")
    for x,s in zip(xs,heads,strict=True):
        text(x,124,s,14,NOTE,True,"mm")
    for i,data in enumerate(orders):
        y = 147+95*i
        color = GOOD if i<3 else COLORS[0]
        text(28,y,data.title.upper(),13,color,True)
        p.box(134,y,932,y+1,P.GRID)
        for k,name in enumerate(LABELS):
            yy = y+22+24*k
            if k%2==0:
                p.box(28,yy-11,932,yy+11,PALE)
            text(34,yy,name,14,INK,True)
            values = activity(data.rows[k],k==2) if detail else metrics(data,k,False)
            for x,s in zip(xs,values,strict=True):
                text(x,yy,s if s!="-1" else "—",14,INK,k==2,"mm")
    for x in dividers:
        p.box(x,89,x+1,514,P.GRID)
    if detail:
        text(28,535,"Slot 1 opens at tick 38. Wait uses existing slots. Try uses a free slot. Dropped counts trials that never commit.",14,NOTE)
        text(28,558,"Mixed counts wrong choices on windows spanning switches, by final frame. False counts fast recoveries",14,NOTE)
        text(28,579,"followed by no hits on any pure example in that visit, for visits with pure examples. Model weights stay fixed.",14,NOTE)
    else:
        text(28,533,"Streak counts consecutive pure errors. Changes count slot switches. Recovery needs eight hits starting by +31 or +100.",14,NOTE)
        text(28,557,f"Passed all three starts    {winners(summary['transfer'])}",15,GOOD,True)
        text(28,580,f"Passed the separate D pulse    {winners(summary['stress'])}",15,COLORS[0],True)
        text(932,579,"The three starts share one recording.",14,NOTE,False,"rm")
    return p


def excerpts(orders):
    """Select the first two new worlds in each order and contrast the pulse."""
    for data in orders[:3]:
        first = sorted(np.unique(data.labels,return_index=True)[1])[1:]
        for tick in first:
            yield data,"First switch to "+WORLDS[data.labels[tick]],range(tick-7,tick+43)
    data = orders[3]
    start,_ = pulse_range(data.labels)
    yield data,"Action 21",range(start-13,start+63)
    changes = np.flatnonzero(np.diff(data.labels))+2
    yield data,"Next D visit",range(changes[2]-8,changes[2]+42)
    yield data,"First motion",range(2491,2551,2)


def scenes(orders,cards):
    for data,title,ticks in excerpts(orders):
        for t in ticks:
            yield live(data,t,title),1
    for page in cards:
        yield page,8*FPS


def render(out):
    orders,summary = read(out)
    cards = (compare(orders),table(orders,summary,True),table(orders,summary,False))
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
    render(**vars(parser.parse_args()))
