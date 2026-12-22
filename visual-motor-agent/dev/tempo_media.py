"""Task 00320. Compare one forecast with voting under paired display schedules."""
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
import readme_images as P
from suffix_media import panel
from tempo_inputs import CONDITIONS, N
from tempo_run import BLOCKS, METHODS, ORDERS, WORLDS


GROUPS = (("Seven frames",range(8)),("Six frames",range(8,14)),
          ("Eight frames",range(14,22)),("Jitter",range(22,29)))
BAD = "#a33a1d"
HEADS = (*map(str,range(7)),"Vote")


def mark_counts(flags):
    """Count pre-routing mistakes separately by world, once per schedule."""
    a,d,motion = np.split(flags,3,axis=-1)
    return np.stack((a.sum(-1),(~d).sum(-1),motion.sum(-1)),axis=-1)


def example(board,durations,age,digest):
    """Replay the same first A board. Validate all 38 frames before sampling."""
    steps = np.searchsorted(np.cumsum(durations)-int(age),np.arange(38),side="right")
    frames = cross_data.render(board[(np.arange(16)-steps[:,None])%16])
    np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),digest)
    return frames,steps


def outcomes(report,writers):
    """Use the single best reported mapping per schedule and order for every visit."""
    results = report["results"]
    errors = np.zeros((len(CONDITIONS),len(METHODS)),int)
    passes = np.zeros_like(errors)
    views = np.empty_like(errors)
    for i,cond in enumerate(results):
        for j,order in enumerate(ORDERS):
            ids = np.concatenate([BLOCKS[k] for k in order])
            labels = ids//N
            for k,row in enumerate(cond[j]):
                mapping = np.array(row["mapping"])
                ok = writers[i,j,k]==mapping[labels]
                np.testing.assert_array_equal(np.bincount(labels[ok],minlength=3),row["correct"])
                errors[i,k] += (~ok).sum()
                passes[i,k] += row["passed"]
                if j==0:
                    slot = writers[i,j,k,np.flatnonzero(ids==0)[0]]
                    views[i,k] = int(np.argsort(mapping)[slot])
    for k,m in enumerate(METHODS):
        for name,values in (("passes",passes),("errors",errors)):
            np.testing.assert_array_equal([values[:8,k].sum(),values[8:,k].sum()],report[name][m])
    return errors,passes,views


def read(out,cal):
    report = json.loads((out/"summary.json").read_text())
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(out/"inputs.npz") as f:
        cost = f["loss"].sum(-1)
        board,duration,age,digest = f["boards"][0],f["durations"][:,0],f["age"][:,0],f["sha256"][:,0]
    with np.load(out/"routes.npz") as f:
        flags,writers = f["flags"],f["chosen"]
    v = cost>limit
    np.testing.assert_array_equal(v.swapaxes(1,2),flags[:,:7])
    np.testing.assert_array_equal(v.sum(-1)>=4,flags[:,7])
    errors,passes,views = outcomes(report,writers)
    examples = [example(board,*row) for row in zip(duration,age,digest)]
    return SimpleNamespace(limit=limit,cost=cost[:,0],flags=flags[:,:,0],counts=mark_counts(flags),
                           random=random_orders(writers[0,:,-1],report['results'][0]),
                           errors=errors,passes=passes,views=views,examples=examples,age=age,
                           advance=report["advance"])


def live(data,i):
    p = Page()
    text = p.text
    frames,steps = data.examples[i]
    text(28,26,"VM 00305    /    FIRST A BOARD IN EVERY SCHEDULE",13,GOOD,True)
    text(932,26,"D → Discs → A → D    ·    First of six orders",15,NOTE,True,"rm")
    clock = CONDITIONS[i] if i>=22 else f"{CONDITIONS[i][0]}-frame display" if i else "Random 7"
    text(28,66,f"{clock}    ·    Starting age {data.age[i]}",23,INK,True)
    text(932,66,f"Unfamiliar if error > {data.limit:.5f}",16,NOTE,True,"rm")
    for j,t in enumerate((4,9,14,19,24,29,34,38)):
        x = 84+113*j
        panel(p,x,99,88,frames[t-1])
        text(x,208,f"Frame {t}",14,NOTE,False,"mm")
    text(28,247,"Display",15,INK,True)
    for j,step in enumerate(steps):
        x = 140+21*j
        p.box(x,236,x+18,258,NOTE if step%2 else "#a2b3c3")
    text(28,289,"Each color change marks a page turn. Every forecast uses 24 frames to predict the next eight.",15,NOTE)
    for j,s in enumerate(("Offset","Error","Unfamiliar","Writer fit")):
        text(28,331+43*j,s,15,NOTE,True)
    for k,head in enumerate(HEADS):
        x = 191+99*k
        flagged = data.flags[i,k]
        if k==7:
            p.box(x-49,311,x+49,481,PALE)
        text(x,331,head,16,INK,True,"mm")
        val = f"{data.cost[i,k]:.4f}" if k<7 else f"{data.flags[i,:7].sum()}/7"
        text(x,374,val,15,INK,k==7,"mm")
        text(x,417,"Yes" if flagged else "No",15,BAD if flagged else GOOD,True,"mm")
        name = WORLDS[data.views[i,k]]
        text(x,460,name,16,GOOD if name=="A" else BAD,True,"mm")
    text(28,510,"Offset zero ends at frame 32. Offset six ends at 38. All decisions wait for frame 38.",15,NOTE)
    text(28,542,"Vote requires four unfamiliar marks. The seven forecasts overlap. A should be familiar.",15,NOTE)
    text(28,573,"Writer fit names the world matched to the chosen slot after the run. No predictor weights change.",15,INK,True)
    return p


def random_orders(paths,rows):
    """Describe the same random-age A examples in each ordering under Seven."""
    result = []
    for j,order in enumerate(ORDERS):
        ids = np.concatenate([BLOCKS[k] for k in order])
        path = paths[j]
        visits = " → ".join(("D","Discs","A","D")[k] for k in order)
        counts = [np.bincount(path[ids//N==w],minlength=3) for w in range(3)]
        early = path[ids<N][:3]+1
        result.append((visits,counts,early,rows[j][-1]))
    return result


def orders(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00305    /    RANDOM AGE, SEVEN-FRAME DISPLAY",13,GOOD,True)
    text(932,26,"Seven    ·    All six orders",15,NOTE,True,"rm")
    text(28,66,"Can correct familiarity marks still lead to a wrong writer?",22,INK,True)
    text(28,109,f"Wrong marks in these 336 histories    {data.counts[0,7].sum()}     ·     Assignment errors over six orders    {data.errors[0,7]}",16,INK,True)
    text(28,150,"Each world column counts writes to slots 1 / 2 / 3. First A shows the slots used by the first three A histories.",14,NOTE)
    text(28,195,"Visit order",15,NOTE,True)
    for x,title in zip((278,412,554,696,852),("First A","A","D","Discs","A correct")):
        text(x,195,title,15,NOTE,True,"mm")
    for j,(name,counts,first,row) in enumerate(data.random):
        y = 233+43*j
        p.box(23,y-18,937,y+18,"#d9eee9" if row["passed"] else PALE)
        text(28,y,name,15,INK,True)
        text(278,y," → ".join(map(str,first)),15,INK,True,"mm")
        for x,values in zip((412,554,696),counts):
            text(x,y," / ".join(map(str,values)),14,INK,False,"mm")
        text(852,y,f'{row["correct"][0]}/{N}',16,GOOD if row["passed"] else BAD,True,"mm")
    text(28,498,"Green orders pass. Each run starts with three empty slots and uses one final matching of slots to worlds.",14,NOTE)
    for order,(_,counts,early,_) in zip(ORDERS,data.random):
        if order.index(2)==2:
            np.testing.assert_array_equal(counts[0],[0,0,N])
        else:
            if early[0]!=early[2] or early[1]==early[0]:
                raise ValueError("Unexpected opening choices")
            main = int(early[0])-1
            last = 1 if order[2]==0 else 2
            if counts[0][main]!=N-1 or counts[last][main]!=N:
                raise ValueError("Unexpected slot sharing")
    text(28,535,"With A first or second, its second history uses a spare slot. A later world then shares A’s main slot.",15,INK,True)
    text(28,571,"With A third, all 112 A histories go to slot 3. This comparison reuses the same histories.",15,NOTE)
    return p


def cell(n,peak):
    """Use a green zero, then increasing intensity on a square-root scale."""
    if not n:
        return "#d9eee9",GOOD
    fraction = np.sqrt(n/peak)
    start,end = np.array([250,238,224]),np.array([158,53,26])
    color = tuple(np.rint(start+fraction*(end-start)).astype(int))
    return color,"white" if fraction>.61 else INK


def grid(data,assignment):
    p = Page()
    text = p.text
    values = data.errors if assignment else data.counts.sum(2)
    peak = int(values.max())
    text(28,25,"VM 00305    /    "+("AFTER ROUTING" if assignment else "BEFORE ROUTING"),13,GOOD,True)
    denom = 3*N*(len(ORDERS) if assignment else 1)
    text(932,25,f"Counts out of {denom:,}    ·    Green means zero    ·    Darker means more",14,NOTE,True,"rm")
    title = "How many histories went to the wrong slot?" if assignment else "How many familiarity marks were wrong?"
    text(28,61,title,23,INK,True)
    for j,(heading,indices) in enumerate(GROUPS):
        x0,y0 = 28+463*(j%2),98+226*(j//2)
        text(x0,y0,heading,16,INK,True)
        text(x0+438,y0,"Offset from first window",13,NOTE,False,"rm")
        for k,head in enumerate(HEADS):
            text(x0+94+46*k,y0+24,head,14,NOTE,True,"mm")
        for r,i in enumerate(indices):
            y = y0+47+21*r
            label = "Random" if i==0 else f"Draw {r+1}" if j==3 else f"Age {r-int(j==0)}"
            text(x0,y,label,13,NOTE,True)
            for k,n in enumerate(values[i]):
                x = x0+94+46*k
                bg,fg = cell(n,peak)
                p.box(x-22,y-10,x+22,y+9,bg)
                text(x,y,str(n),14,fg,k==7,"mm")
    if assignment:
        line = "Each cell pools six orders. Slots are matched to worlds once per run, using the best one-to-one assignment."
    else:
        line = "Each history counts once. A and Discs should look familiar. D should be unfamiliar."
    text(28,548,line,14,INK,True)
    text(28,577,"Age counts frames since the last page turn. Jitter draws durations from 5, 7 and 9. Vote uses all seven offsets.",14,NOTE)
    return p


def overview(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00305    /    WRITER RELIABILITY",13,GOOD,True)
    text(932,26,"112 examples per world   ·   Same boards and clips reused",15,NOTE,True,"rm")
    text(28,63,"Do seven votes beat waiting for a single forecast?",22,INK,True)
    text(932,63,"Pass" if data.advance else "No transfer gain",16,GOOD if data.advance else BAD,True,"rm")
    text(28,99,"Every method chooses at frame 38. Transfer covers six-frame and eight-frame displays plus jitter.",15,NOTE)
    text(377,140,"Seven-frame displays",15,INK,True,"mm")
    text(749,140,"Transfer",15,INK,True,"mm")
    xs = (65,140,255,377,499,624,749,874)
    labels = ("Offset","Method","Passes","A alarms","Errors","Passes","A alarms","Errors")
    for x,label in zip(xs,labels):
        text(x,170,label,14,NOTE,True,"mm")
    for k,method in enumerate(METHODS):
        y = 202+31*k
        if k in (1,6,7):
            p.box(23,y-15,937,y+15,PALE)
        values = [str(k) if k<7 else "All",method]
        for part,total in ((slice(0,8),48),(slice(8,None),126)):
            values.extend([f"{data.passes[part,k].sum()}/{total}",f"{data.counts[part,k,0].sum():,}",
                           f"{data.errors[part,k].sum():,}"])
        for x,s in zip(xs,values):
            text(x,y,s,15,INK,k==7,"mm")
    for x in (193,561):
        p.box(x,124,x+1,435,P.GRID)
    text(28,457,"Errors pool wrong assignments over six orders. A alarms count familiar A histories marked unfamiliar once per schedule.",14,NOTE)
    text(28,482,f"Across all methods and schedules, D misses total {data.counts[:,:,1].sum()} and false Discs marks total {data.counts[:,:,2].sum()}.",14,NOTE)
    text(28,506,"A pass needs ≥99% assignments per world, ≤2 consecutive errors and ≥95% open accuracy in each world.",14,NOTE)
    text(28,530,"Seven needs all 48 seven-frame passes and at least 120 of 126 on transfer. No model weights change.",14,NOTE)
    text(28,555,"Transfer errors must also fall by half against Second and Last. A zero-error tie earns no gain.",15,INK,True)
    text(28,579,"Offsets 0–6 use one check each. Seven takes the majority of those overlapping checks.",14,NOTE)
    return p


def scenes(data):
    for i in range(len(CONDITIONS)):
        yield live(data,i),3*FPS if not i else 12
    yield grid(data,False),7*FPS
    yield grid(data,True),7*FPS
    yield orders(data),7*FPS
    yield overview(data),9*FPS


def render(out,cal):
    data = read(out,cal)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((overview(data),grid(data,False),grid(data,True))):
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
    parser.add_argument("--cal",type=Path,required=True)
    render(**vars(parser.parse_args()))
