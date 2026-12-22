"""Task 00323. Separate a proposed write from the commitment of its routing key."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from patience_media import excerpts, legend, metrics, motion, streaks
from probation_run import METHODS
import readme_images as P
from suffix_media import panel
from unbroken_media import COLORS, FIRST, TRAIL, ordered, ribbon
from unbroken_run import LENGTH, STARTS, WORLDS


LABELS = ("Wait 32","Wait 24","Provisional")


def timing(chosen,request,held):
    """Derive first proposed use and confirmation independently in raw slot order."""
    def ticks(mask):
        return np.where(mask.any(1),FIRST+mask.argmax(1),-1)
    used = chosen==np.arange(3)[:,None]
    return ticks(used),ticks(used&request&~held)


def read(out,prior):
    summary = json.loads((out/"summary.json").read_text())
    frames = np.load(prior/"frames.npy",mmap_mode="r")
    orders = []
    with np.load(prior/"stream.npz") as raw, np.load(out/"routes.npz") as routes:
        sizes = np.array([routes[k].shape[-1] for k in WORLDS])
        for i,start in enumerate(STARTS):
            labels,_,pure = ordered(raw,start)
            truth = labels[FIRST-1:]
            rows = [summary["results"][i][name] for name in METHODS]
            chosen,request,held = (routes[key][i] for key in ("chosen","request","held"))
            assigned = np.take_along_axis(np.argsort([row["mapping"] for row in rows]),chosen,axis=1)
            histories = []
            for k,row in enumerate(rows):
                stats = motion(truth,assigned[k],pure)
                np.testing.assert_equal(row["pace"][2],stats.lags)
                np.testing.assert_equal(row["pure"][1][1],stats.hits)
                np.testing.assert_equal(row["held"],held[k].sum())
                np.testing.assert_array_equal(timing(chosen[k],request[k],held[k]),
                                              [row["first"],row["committed"]])
                recorded = ~held[k] if METHODS[k]=="Provisional" else np.ones_like(pure)
                np.testing.assert_array_equal(row["counts"],np.bincount(chosen[k,recorded],minlength=3))
                histories.append(stats)
            orders.append(SimpleNamespace(start=start,labels=labels,truth=truth,pure=pure,rows=rows,
                                          frames=frames,sizes=sizes,chosen=chosen,held=held,
                                          count=np.array([streaks(h) for h in held]),request=request,
                                          assigned=assigned,stats=histories,title=WORLDS[labels[0]]+" first"))
    return orders,summary["advance"]


def state(data,k,j):
    """Display the slot actually used and all committed centers at the same tick."""
    t = np.array(data.rows[k]["committed"])
    if data.held[k,j]:
        mode = "Try" if METHODS[k]=="Provisional" else "Wait"
        limit = 24 if METHODS[k]=="Wait24" else 32
        action = f"{mode}  {data.count[k,j]}/{limit}"
    else:
        action = "Commit" if data.request[k,j] else "Use"
    return action,(t>0)&(t<=j+FIRST)


def live(data,tick,caption):
    p = Page()
    text = p.text
    j = tick-FIRST
    world = data.truth[j]
    text(28,29,f"VM 00308    /    {data.title.upper()}    /    {caption.upper()}",14,GOOD,True)
    text(932,29,f"Tick {tick:,}   /   {LENGTH:,}",17,INK,True,"rm")
    text(28,68,f"Source    {WORLDS[world]}",18,COLORS[world],True)
    panel(p,132,88,208,data.frames[(data.start+tick-1)%len(data.frames)])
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
    text(28,545,"Wait assigns this example to an existing slot. Try uses a new slot while leaving its routing key empty.",15,NOTE)
    text(28,573,"Colors use the final match of slots to worlds. The test records assignments without updating model weights.",15,NOTE)
    return p


def opening(orders):
    p = Page()
    text = p.text
    text(28,29,"VM 00308    /    FIRST MOTION VISIT",14,GOOD,True)
    legend(p,29)
    text(28,73,"Can a slot start work before it has a routing key?",26,INK,True)
    text(28,108,"Discs starts at tick 2,501. The first example made entirely of motion ends at 2,532.",16,NOTE)
    start,stop = 2493,2553
    x = lambda t: 147+(t-start)*8.5
    part = slice(start-FIRST,stop-FIRST)
    for i,data in enumerate(orders):
        y = 149+162*i
        text(28,y,data.title.upper(),14,GOOD,True)
        for tick in (2501,2532):
            text(x(tick),y,f"{tick:,}",14,NOTE,True,"mm")
        for xx,s in ((707,"Active"),(792,"Commit"),(888,"First run")):
            text(xx,y,s,14,NOTE,True,"mm")
        for k,label in enumerate(("Source",*LABELS)):
            yy = y+30+31*k
            text(28,yy,label,15,INK,True)
            w = (data.assigned[k-1] if k else data.truth)[part]
            for j,world in enumerate(w):
                xx = x(start+j)
                p.box(xx,yy-10,xx+8.5,yy+10,COLORS[world])
                if k and data.held[k-1,part][j]:
                    p.box(xx+2.5,yy-2,xx+6,yy+2,P.SURFACE)
            if k:
                row = data.rows[k-1]
                slot = row["mapping"][1]
                values = (row["first"][slot],row["committed"][slot],data.stats[k-1].span)
                for xx,n in zip((707,792,888),values,strict=True):
                    text(xx,yy,f"{n:,}",15,INK,k==3,"mm")
        for tick in (2501,2532):
            p.box(x(tick)-1,y+15,x(tick)+1,y+138,INK)
    text(28,478,"Colors track assignments using the final slot labels. Dots mark requests before the new key is committed.",15,NOTE)
    text(28,505,"The two waits send those examples to existing slots. Provisional tries the new slot immediately.",15,NOTE)
    text(28,532,"Active and Commit are ticks for the Discs slot. First run counts consecutive correct choices in this visit.",15,NOTE)
    spans = [data.stats[2].span for data in orders]
    text(28,570,f"Provisional stays on Discs for {spans[0]} ticks starting with A and {spans[1]} ticks starting with D.",16,INK,True)
    return p


def activity(row,temporary):
    mixed = np.array(row["mixed"])
    wait = int(row["held"])
    return (*(f'{row[key][slot]:,}' for slot in (1,2) for key in ("first","committed")),
            str(0 if temporary else wait),str(wait if temporary else 0),str(row["abandoned"]),
            f"{mixed.sum()-mixed.trace():,}",str(row["false_recovery"]))


def table(orders,advance,detail):
    p = Page()
    text = p.text
    text(28,29,"VM 00308    /    USE BEFORE COMMITMENT",14,GOOD,True)
    text(932,29,"47,963 decisions per order",15,NOTE,True,"rm")
    if detail:
        text(28,71,"Where do examples go while a new key is pending?",26,INK,True)
        groups = ((227,"Slot 2 · tick"),(400,"Slot 3 · tick"),(615,"Pending requests"),(836,"Errors"))
        heads = ("Active","Commit","Active","Commit","Wait","Try","Dropped","Mixed","False")
        xs = (188,268,361,441,535,606,690,797,886)
        dividers = (315,489,746)
    else:
        text(28,71,"Do early assignments hold up on pure examples?",26,INK,True)
        groups = ((280,"Pure accuracy · %"),(516,"Routing"),(716,"Recovered by"),(869,"Open"))
        heads = (*WORLDS,"Streak","Changes","+31","+100","Min %")
        xs = (191,280,369,470,561,666,764,869)
        dividers = (419,612,814)
    for x,s in groups:
        text(x,114,s,15,GOOD,True,"mm")
    for x,s in zip(xs,heads,strict=True):
        text(x,143,s,14,NOTE,True,"mm")
    for i,data in enumerate(orders):
        y = 171+145*i
        text(28,y,data.title.upper(),14,GOOD,True)
        p.box(120,y,932,y+1,P.GRID)
        for k,name in enumerate(LABELS):
            yy = y+35+37*k
            if k%2==0:
                p.box(28,yy-18,932,yy+18,PALE)
            text(34,yy,name,15,INK,True)
            values = activity(data.rows[k],k==2) if detail else metrics(data,k,False)
            for x,s in zip(xs,values,strict=True):
                text(x,yy,s,15,INK,k==2,"mm")
    for x in dividers:
        p.box(x,101,x+1,444,P.GRID)
    if detail:
        total = int((~orders[0].pure).sum())
        text(28,473,"Slot 1 opens at tick 38. Wait counts assignments to existing slots. Try counts temporary uses of the new slot.",14,NOTE)
        text(28,499,"Dropped counts temporary assignments whose requests ended before commitment. No examples are replayed.",14,NOTE)
        text(28,525,f"Mixed counts wrong assignments among {total:,} windows spanning a switch, judged by the last frame.",14,NOTE)
        text(28,551,"False counts quick recoveries followed by zero correct pure examples in that visit, where pure examples exist.",14,NOTE)
        text(28,577,"Only routing statistics change. The test makes no updates to the prediction models.",15,INK,True)
    else:
        text(28,473,"Streak is the longest pure error run. Changes count slot switches. Recovery needs eight hits starting by +31 or +100.",14,NOTE)
        text(28,499,"Passing needs ≥99% per world, streak ≤8, ≥95% by +31, no false recoveries and ≥95% open accuracy per world.",14,NOTE)
        passing = [name for k,name in enumerate(LABELS) if all(d.rows[k]["passed"] for d in orders)]
        text(28,527,"Passing both orders    "+(", ".join(passing) or "None"),16,INK,True)
        verdict = "Provisional advances to fresh streams." if advance else "Provisional does not advance."
        text(28,554,verdict+"   These two starts reuse the same observations.",15,NOTE,True)
        text(28,579,"Wait 24 was chosen after seeing prior performance on this sequence.",14,NOTE)
    return p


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
