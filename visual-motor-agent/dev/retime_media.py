"""Task 00326. Separate a change in exposure from a change in commitment."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from retime_run import METHODS
from suffix_media import panel
from tempo_inputs import CONDITIONS, N
from tempo_media import BAD, GROUPS, cell, example, mark_counts
from tempo_run import BLOCKS, ORDERS


CODES = ("L1","L2","R1","R2")
CHANGES = ((0,1),(2,3),(0,2),(1,3))
SHADES = ("#325ca3","#8d3b72","#05766c","#a25019","#5e49a2","#366f89","#95454a","#586a2b","#8a5923")


def exposures(steps,representatives):
    """Return indices into the 38 observed frames, including the Last fallback."""
    last = np.arange(6,38)
    turns = np.flatnonzero(np.diff(steps))+1
    if len(turns)<4 or np.min(np.diff(turns[-4:]))<4:
        np.testing.assert_array_equal(representatives,np.full(5,-1))
        return last,last.copy()
    np.testing.assert_array_equal(representatives,np.r_[turns[-4]-1,turns[-4:]])
    return last,np.repeat(representatives,[6,7,7,7,5])


def outcomes(report,writers,temporary):
    shape = (len(CONDITIONS),len(ORDERS),len(METHODS))
    errors,passed,abandoned = np.zeros((3,*shape),int)
    early = np.empty((*shape,3),np.uint8)
    pending = np.empty_like(early,bool)
    for j,order in enumerate(ORDERS):
        ids = np.concatenate([BLOCKS[k] for k in order])
        labels = ids//N
        first = np.flatnonzero(labels==0)[:3]
        for i,rows in enumerate(report["results"]):
            for k,row in enumerate(rows[j]):
                path = writers[i,j,k]
                ok = path==np.array(row["mapping"])[labels]
                np.testing.assert_array_equal(np.bincount(labels[ok],minlength=3),row["correct"])
                np.testing.assert_array_equal(path[first],row["first_a"])
                early[i,j,k] = path[first]
                pending[i,j,k] = temporary[i,j,k,first]
                errors[i,j,k],passed[i,j,k] = (~ok).sum(),row["passed"]
                abandoned[i,j,k] = row["abandoned"]
    for k,name in enumerate(METHODS):
        for field,table in (("passes",passed),("errors",errors)):
            np.testing.assert_array_equal(report[field][name],[table[:8,:,k].sum(),table[8:,:,k].sum()])
    return SimpleNamespace(errors=errors,passes=passed,first=early,pending=pending,
                           temporary=temporary.sum(-1),abandoned=abandoned)


def read(out,prior,cal):
    report = json.loads((out/"summary.json").read_text())
    limit = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(prior/"inputs.npz") as f:
        old = f["loss"][:,:,-1]
        board,durations,age,digests = f["boards"][0],f["durations"][:,0],f["age"][:,0],f["sha256"][:,0]
    with np.load(out/"inputs.npz") as f:
        new,eligible,runs = f["loss"],f["eligible"],f["runs"]
    np.testing.assert_array_equal(eligible,runs[:,:,0]>=0)
    np.testing.assert_array_equal(old[~eligible],new[~eligible])
    cost = np.stack((old.sum(-1),new.sum(-1)),axis=1)
    with np.load(out/"routes.npz") as f:
        flags = f["flags"]
        np.testing.assert_array_equal(flags,cost>limit)
        data = outcomes(report,f["chosen"],f["temporary"])
    data.cost,data.limit,data.counts = cost[:,:,0],limit,mark_counts(flags)
    data.advance = report["advance"]
    data.cover = eligible.reshape(len(CONDITIONS),3,N).sum(-1)
    data.eligible,data.age = eligible[:,0],age
    data.cases = []
    for i in range(len(CONDITIONS)):
        frames,steps = example(board,durations[i],age[i],digests[i])
        data.cases.append((frames,steps,exposures(steps,runs[i,0])))
    return data


def live(data,i):
    p = Page()
    text = p.text
    frames,steps,indices = data.cases[i]
    text(28,27,"VM 00311    /    FIRST A BOARD",14,GOOD,True)
    text(932,27,f"Schedule {i+1} of 29    ·    Starting age {data.age[i]}",15,NOTE,True,"rm")
    schedule = f"{CONDITIONS[i][0]} frames per display" if 0<i<22 else CONDITIONS[i]
    text(28,66,schedule,24,INK,True)
    text(932,66,f"Unfamiliar if error > {data.limit:.5f}",16,NOTE,True,"rm")
    text(28,109,"Observation",15,NOTE,True)
    text(473,109,"24 input frames",15,NOTE,True,"mm")
    text(836,109,"8 scored frames",15,NOTE,True,"mm")
    for k,label in enumerate(("Last","Retime")):
        y = 139+180*k
        cost = data.cost[i,k]
        marked = cost>data.limit
        text(28,y+18,label,19,INK,True)
        text(28,y+54,f"{cost:.5f}",17,NOTE)
        text(28,y+87,"Alarm" if marked else "Familiar",16,BAD if marked else GOOD,True)
        for j,pos in enumerate(indices[k][3::4]):
            x = 207+95*j+(14 if j>=6 else 0)
            panel(p,x,y,77,frames[pos],SHADES[steps[pos]])
        for j,pos in enumerate(indices[k]):
            x = 160+23.75*j+(14 if j>=24 else 0)
            color = SHADES[steps[pos]]
            p.box(x,y+102,x+22,y+130,color)
            text(x+11,y+116,str(steps[pos]+1),13,"white",True,"mm")
    text(28,484,"Numbers show each page in order of arrival. Both rows show every fourth image and all 32 page numbers.",15,NOTE)
    rule = ("Retime shows the last five pages for 6, 7, 7, 7 and 5 frames." if data.eligible[i]
            else "This history is ineligible, so Retime uses Last.")
    text(28,515,"Last takes frames 7–38. "+rule,15,NOTE)
    text(28,547,"A should look familiar. Both checks use a completed history and the same frozen predictor.",15,INK,True)
    text(28,575,"The visual key always uses the original frames 1–24. No predictor weights change.",15,NOTE)
    return p


def grid(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00311    /    ALL DISPLAY CLOCKS",14,GOOD,True)
    text(932,26,"L = Last    ·    R = Retime    ·    1 or 2 requests",15,NOTE,True,"rm")
    text(28,65,"Do fewer A alarms also mean fewer wrong assignments?",24,INK,True)
    errors = data.errors.sum(1)
    peak = max(1,int(errors.max()))
    for j,(heading,indices) in enumerate(GROUPS):
        x0,y0 = 28+463*(j%2),98+222*(j//2)
        text(x0,y0,heading,15,INK,True)
        text(x0+179,y0,"A alarms",13,NOTE,True,"mm")
        text(x0+341,y0,"Assignment errors",13,NOTE,True,"mm")
        for k,label in enumerate(("Used","L","R",*CODES)):
            text(x0+98+54*k,y0+24,label,14,NOTE,True,"mm")
        for r,i in enumerate(indices):
            y = y0+47+r*21
            label = "Random" if not i else (f"Draw {r+1}" if j==3 else f"Age {r-int(j==0)}")
            text(x0,y,label,13,NOTE,True)
            text(x0+98,y,str(data.cover[i].sum()),14,INK,False,"mm")
            for k,n in enumerate((*data.counts[i,:,0],*errors[i])):
                x = x0+152+54*k
                bg,fg = cell(n,N if k<2 else peak)
                p.box(x-26,y-10,x+26,y+9,bg)
                text(x,y,str(n),14,fg,k==5,"mm")
    text(28,544,"Used counts retimed histories out of 336. Alarms count familiar A marked unfamiliar out of 112. Green means zero.",14,NOTE)
    text(28,573,"Errors pool 2,016 assignments over six orders per row. Age counts frames since a turn. Jitter uses 5, 7 or 9.",14,NOTE)
    return p


def opening(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00311    /    ORIGINAL SEVEN-FRAME CLOCK",14,GOOD,True)
    text(932,26,"Random age   ·   all six orders",15,NOTE,True,"rm")
    text(28,66,"Where do the first three A histories go?",25,INK,True)
    text(28,108,"The numbered squares show raw slots. Underlines mark temporary assignments. Errors count all 336 histories.",14,NOTE)
    text(28,152,"Visit order",15,INK,True)
    for k,label in enumerate(METHODS):
        x = 279+182*k
        text(x+23,152,label,15,INK,True,"mm")
        text(x,181,"First A",14,NOTE,True,"mm")
        text(x+90,181,"Errors",14,NOTE,True,"mm")
    for j,order in enumerate(ORDERS):
        y = 223+48*j
        if not j%2:
            p.box(26,y-22,934,y+22,PALE)
        visits = " → ".join(("D","Discs","A","D")[k] for k in order)
        text(33,y,visits,15,INK,True)
        for k in range(4):
            x = 279+182*k
            for h,n in enumerate(data.first[0,j,k]):
                a = x+33*(h-1)
                p.box(a-14,y-16,a+14,y+12,SHADES[n])
                text(a,y-2,str(n+1),15,"white",True,"mm")
                if data.pending[0,j,k,h]:
                    p.box(a-14,y+15,a+14,y+19,INK)
            err = data.errors[0,j,k]
            text(x+90,y,str(err),16,BAD if err else GOOD,True,"mm")
    text(28,519,"One commits a spare immediately. Two uses it provisionally until a second consecutive request.",15,INK,True)
    text(28,551,"Only the current observation commits the key. The first slot always opens immediately.",15,NOTE)
    text(28,577,"Error totals use one best match of slots to worlds for the entire order.",15,NOTE)
    return p


def overview(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00311    /    RECOGNITION AND COMMITMENT",14,GOOD,True)
    text(932,26,"29 schedules   ·   same boards and motion",15,NOTE,True,"rm")
    text(28,65,"What changes when the same rule runs at a new speed?",24,INK,True)
    alarms = data.counts[8:,:,0].sum(0)
    text(28,101,f"Changed speeds    ·    A alarms fall from {alarms[0]:,} to {alarms[1]:,}" if alarms[1]<alarms[0]
         else f"Changed speeds    ·    A alarms with Last and Retime    {alarms[0]:,} and {alarms[1]:,}",16,INK,True)
    text(932,101,"Six frames, eight frames and jitter",15,NOTE,True,"rm")
    for x,s in ((263,"Seven frames"),(518,"Changed speeds"),(789,"All schedules")):
        text(x,143,s,16,GOOD,True,"mm")
    xs = (209,324,461,579,729,862)
    for x,label in zip(xs,("Passes","Errors","Passes","Errors","Temporary","Dropped"),strict=True):
        text(x,171,label,14,NOTE,True,"mm")
    for k,method in enumerate(METHODS):
        y = 204+35*k
        if not k%2:
            p.box(26,y-16,934,y+16,PALE)
        text(30,y,method,15,INK,True)
        values = []
        for part,total in ((slice(0,8),48),(slice(8,None),126)):
            values.extend((f"{data.passes[part,:,k].sum()}/{total}",f"{data.errors[part,:,k].sum():,}"))
        values.extend((f"{data.temporary[:,:,k].sum():,}",f"{data.abandoned[:,:,k].sum():,}"))
        for x,v in zip(xs,values,strict=True):
            text(x,y,v,16,INK,k==3,"mm")
    for x in (393,652):
        p.box(x,130,x+1,324,P.GRID)
    text(28,350,"Changed speeds only",16,INK,True)
    text(394,350,"Passes",14,NOTE,True,"mm")
    text(504,350,"Errors",14,NOTE,True,"mm")
    for i,(a,b) in enumerate(CHANGES):
        y = 381+27*i
        text(28,y,METHODS[a]+"   →   "+METHODS[b],15,INK,False)
        for x,values in zip((394,504),(data.passes,data.errors),strict=True):
            diff = values[8:,:,b].sum()-values[8:,:,a].sum()
            text(x,y,f"{diff:+,}",15,INK,True,"mm")
    text(575,350,"Retime Two "+("advances" if data.advance else "falls short"),16,GOOD if data.advance else BAD,True)
    text(575,383,"Needs 48 original and ≥120 changed passes,",15,NOTE)
    text(575,412,"plus at least 50% fewer changed errors",15,NOTE)
    text(575,441,"than Last One. Dropped counts temporary",15,NOTE)
    text(575,466,"choices that never lead to a commitment.",15,NOTE)
    cover = data.cover.sum(0)
    text(28,501,f"Retimed out of {len(CONDITIONS)*N:,} histories per world    ·    A {cover[0]:,}    ·    D {cover[1]:,}    ·    Discs {cover[2]:,}",15,INK,True)
    original = data.counts[:8,:,0].sum(0)
    other = data.counts[:,:,1:].sum(0)
    text(28,530,f"Last → Retime   ·   A alarms at seven frames  {original[0]} → {original[1]}    ·    D misses  {other[0,0]} → {other[1,0]}    ·    Discs alarms  {other[0,1]} → {other[1,1]} across all clocks.",14,NOTE)
    text(28,559,"Passing requires ≥99% correct assignments and ≥95% open lookup per world, plus ≤2 consecutive errors.",14,NOTE)
    text(28,582,"One commits immediately. Two waits for a second consecutive request. These are development schedules.",14,NOTE)
    return p


def scenes(data):
    for i in range(len(CONDITIONS)):
        yield live(data,i),30 if i in (0,8,14,22) else 10
    yield grid(data),9*FPS
    yield opening(data),9*FPS
    yield overview(data),10*FPS


def render(out,prior,cal):
    data = read(out,prior,cal)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((overview(data),live(data,8),grid(data))):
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
    parser.add_argument("--prior",type=Path,required=True)
    render(**vars(parser.parse_args()))
