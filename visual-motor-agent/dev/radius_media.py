"""Task 00313. Show the actual routing costs, a selected disagreement and two cuts."""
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
from handoff_media import COLORS, SLOTS, window
import readme_images as P
from suffix_media import panel


GROUPS = ("Develop","Rapid","Three")
POLICIES = ("Guard","Radius","Ratio","Nearest")
DISPLAY = range(-8,36)


def first_difference(labels,choices):
    """Use only purity and disagreement, without conditioning on who was right."""
    pure = np.ptp(np.lib.stride_tricks.sliding_window_view(labels,32),axis=1)==0
    matches = np.flatnonzero(pure & (choices[0]!=choices[1]))
    return int(matches[0]+23) if len(matches) else None


def insert(letters,labels,cut,motion):
    if cut<0:
        return letters,labels
    if not 0<cut<len(letters) or len(motion)!=500:
        raise ValueError("Invalid motion insertion")
    return (np.concatenate((letters[:cut],motion,letters[cut:])),
            np.concatenate((labels[:cut],np.ones(500,np.uint8),labels[cut:])))


def film(out,prior,group,i,choices,radii):
    root = prior if group=="Develop" else out
    ident = i+32 if group=="Three" else i
    with np.load(root/"inputs"/f"{ident}.npz") as f:
        cut = int(f["cut"]) if group=="Three" else -1
        index = (np.arange(3000)+int(f["phase"]))//7
        letters = cross_data.render(f["pages"])[index]
        labels = np.where(np.r_[f["actions"][0],f["actions"]][index],0,2).astype(np.uint8)
        motion = np.load(out/"discs.npy",mmap_mode="r")[i*500:(i+1)*500] if cut>=0 else None
        frames,labels = insert(letters,labels,cut,motion)
        np.testing.assert_array_equal(labels,f["labels"])
        np.testing.assert_array_equal(np.frombuffer(hashlib.sha256(frames).digest(),np.uint8),f["sha256"])
        return SimpleNamespace(group=group,i=i,cut=cut,frames=frames,labels=labels,
                               scores=f["scores"],choices=choices,radii=radii)


def costs(scores,radii):
    distance = 1-scores
    ratio = distance/radii
    return np.stack((distance,radii.mean()*(ratio+np.log(radii)),radii.mean()*ratio,distance))


def explain(demo,frame):
    start = frame-23
    row = window(demo,frame)
    values = costs(row.scores,demo.radii)
    previous = demo.choices[:,start-1] if start else None
    best = values.argmin(1)
    expected = best.copy()
    if previous is not None:
        for i in range(3):
            if values[i,previous[i]]-values[i,best[i]]<=.05:
                expected[i] = previous[i]
    np.testing.assert_array_equal(expected,row.choices)
    return row,values,best,previous


def read(out,prior):
    rows = json.loads((out/"summary.json").read_text())["results"]
    with np.load(out/"routes.npz") as f:
        radii = f["radius"]
        cut = film(out,prior,"Three",0,f["Three"][0],radii)
        for group in ("Rapid","Three","Develop"):
            paths = f[group]
            for i,path in enumerate(paths):
                if not (path[0]!=path[1]).any():
                    continue
                demo = film(out,prior,group,i,path,radii)
                frame = first_difference(demo.labels,path)
                if frame is not None:
                    return demo,frame,cut,rows
    raise ValueError("No pure disagreement between Guard and Radius")


def observations(p,history):
    for j,img in enumerate(history[3::4]):
        x = 103+151*j
        panel(p,x,100,96,img)
        p.text(x,217,"Now" if j==5 else f"{20-4*j} frames ago",14,NOTE,True,"mm")


def disagreement(demo,frame):
    row,values,best,previous = explain(demo,frame)
    p = Page()
    text = p.text
    text(28,26,"VM 00298    /    SELECTED DISAGREEMENT",13,GOOD,True)
    text(932,26,f"{demo.group} film {demo.i+1}   ·   Frame {frame+1}   ·   True rule {SLOTS[row.labels[23]]}",15,NOTE,True,"rm")
    slot = row.choices[0]
    title = "Does this distance fit the slot’s usual range?"
    if slot!=best[0]:
        gap = values[0,slot]-values[0,best[0]]
        title = f"Guard keeps {SLOTS[slot]} because {SLOTS[best[0]]} leads by only {gap:.4f}"
    text(28,65,title,24,INK,True)
    observations(p,row.history)
    text(28,258,"Mean training distances",15,INK,True)
    for i,r in enumerate(demo.radii):
        text(365+225*i,258,f"{SLOTS[i]}    {r:.4f}",16,COLORS[i],True,"mm")
    xs = (217,354,491,630,766,892)
    for x,title in zip(xs,("D cost","Discs cost","A cost","Lowest","Previous","Choice")):
        text(x,301,title,15,NOTE,True,"mm")
    for i,policy in enumerate(POLICIES):
        y = 338+33*i
        if i==1:
            p.box(22,y-16,938,y+16,PALE)
        text(28,y,policy,15,INK,True)
        for k,v in enumerate(values[i]):
            text(xs[k],y,f"{v:.4f}",15,INK,k==best[i],"mm")
        for x,slot in zip(xs[3:],(best[i],previous[i] if previous is not None and i<3 else None,row.choices[i])):
            text(x,y,SLOTS[slot] if slot is not None else "—",16,COLORS[slot] if slot is not None else NOTE,True,"mm")
    text(28,487,"Guard uses raw distance. Ratio divides by each slot’s mean distance. Radius also adds a log term.",15,NOTE)
    text(28,523,"Both adjusted costs are scaled by the mean radius. All except Nearest keep the previous slot within 0.05.",15,NOTE)
    text(28,567,f"First Guard–Radius split on a single-rule window in {demo.group}, scanning films and frames in order.",15,INK,True)
    return p


def motion(demo,back,d):
    onset = demo.cut+(500 if back else 0)
    row = window(demo,onset+d)
    p = Page()
    text = p.text
    text(28,26,"VM 00298    /    FIRST THREE-WORLD FILM",13,GOOD,True)
    text(932,26,f"Frame {d:+d} relative to the cut    ·    No reset",15,NOTE,True,"rm")
    text(28,65,"Returning to the letter stream" if back else "Entering 500 frames of Discs",24,INK,True)
    text(932,65,"Mixed window" if np.ptp(row.labels) else "Single rule",16,NOTE,True,"rm")
    observations(p,row.history)
    text(28,261,"Cosine similarity",15,NOTE,True)
    for i,v in enumerate(row.scores):
        text(365+225*i,261,f"{SLOTS[i]}    {v:.4f}",16,COLORS[i],True,"mm")
    text(28,308,"Relative frame",14,NOTE,True)
    text(931,308,"Now",14,NOTE,True,"rm")
    for i,name in enumerate(("True source",*POLICIES)):
        y = 345+40*i
        text(28,y,name,15,INK,True)
        for k,delay in enumerate(DISPLAY):
            x = 168+15*k
            if not i and (delay%10==0 or delay==-5):
                text(x,308,f"{delay:+d}",13,NOTE,True,"mm")
            c = PALE
            if delay<=d:
                t = onset+delay
                slot = demo.labels[t] if not i else demo.choices[i-1,t-23]
                c = COLORS[slot]
            p.box(x-6,y-13,x+6,y+13,c)
        chosen = row.labels[23] if not i else row.choices[i-1]
        text(931,y,SLOTS[chosen],17,COLORS[chosen],True,"rm")
    x0 = 168-15*DISPLAY.start-7
    p.box(x0-1,323,x0+1,527,INK)
    text(28,560,"The first changed frame is 0. Routing uses 24 visible frames. The full 32-frame window defines purity.",15,NOTE)
    return p


def metrics(row):
    pure = np.array(row["pure"])
    total = pure.sum(1)
    accuracy = []
    for j in (2,0,1):
        value = f"{pure[j,j]/total[j]:.2%}" if total[j] else "—"
        if pure[j,j] and value=="0.00%":
            value = "<0.01%"
        accuracy.append(value)
    mixed = np.array(row["mixed"])
    diff = mixed.sum()-mixed.trace()
    return [f'{row["errors"]:,}',*accuracy,str(row["longest"]),f'{row["changes"]:,}',
            f"{diff:,}",f'{row["within31"]}/{row["switches"]}']


def decision(rows):
    fresh = [rows[name] for name in ("Rapid","Three")]
    guard,radius = (sum(g[method]["errors"] for g in fresh) for method in ("Guard","Radius"))
    passed = guard>0 and 2*radius<=guard and all(g["Radius"]["passed"] for g in fresh)
    return guard,radius,passed


def results(rows):
    p = Page()
    text = p.text
    guard,radius,passed = decision(rows)
    text(28,26,"VM 00298    /    ROUTING WITH FROZEN KEYS",13,GOOD,True)
    text(932,26,"32 films per group    ·    No weight updates",15,NOTE,True,"rm")
    text(28,66,f"Pure errors on 64 new films     Guard {guard:,}    →    Radius {radius:,}",23,INK,True)
    text(932,66,"Passed" if passed else "Did not pass",17,GOOD if passed else "#a34d22",True,"rm")
    xs = (251,333,425,514,597,672,764,883)
    for x,name in zip(xs,("Errors","A","D","Discs","Streak","Flips","Mixed ≠","By +31")):
        text(x,110,name,14,NOTE,True,"mm")
    for j,group in enumerate(GROUPS):
        y = 139+117*j
        text(28,y,group,15,INK,True)
        for i,method in enumerate(POLICIES):
            dy = y+26*i
            if method=="Radius":
                p.box(22,dy-13,938,dy+13,PALE)
            text(119,dy,method,14,GOOD if method=="Radius" else INK,True)
            for x,value in zip(xs,metrics(rows[group][method])):
                text(x,dy,value,14,INK,method=="Radius","mm")
    text(28,487,"Errors, accuracy and longest error streak use pure windows. Flips count all slot changes.",14,NOTE)
    text(28,514,"Mixed ≠ counts mixed windows routed away from the current source. Recovery starts with eight correct in a row.",14,NOTE)
    text(28,541,"Radius must halve errors across Rapid and Three. Each needs ≥99% per source, streak ≤8 and ≥95% by +31.",14,NOTE)
    text(28,574,"Develop repeats prior films. Rapid switches letters. Three inserts a Discs segment. Only routing is scored.",15,INK,True)
    return p


def scenes(demo,frame,cut,rows):
    yield disagreement(demo,frame),12*FPS
    for back in (False,True):
        for d in DISPLAY:
            yield motion(cut,back,d),4+(14 if d in (0,23) else 0)
    yield results(rows),13*FPS


def render(out,prior):
    demo,frame,cut,rows = read(out,prior)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((results(rows),disagreement(demo,frame),motion(cut,False,11))):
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
        for page,hold in scenes(demo,frame,cut,rows):
            pixels = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(pixels)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior",type=Path,required=True)
    render(**vars(parser.parse_args()))
