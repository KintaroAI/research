"""Task 00325. Compare actual writer updates and open reads at each checkpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, HORIZON, ROWS
from assignment_media import boards, example
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from ongoing_train import ARMS, FIRST, SAVES
from probation_media import timing
import readme_images as P
from suffix_media import WORLDS, panel
from transition_media import passes
from unbroken_media import COLORS, ordered
from unbroken_run import WORLDS as SOURCES


LABELS = ("One","Wait 24","Provisional")
HUES = ("#983a40","#375493",GOOD)
MEASURES = ("A","D","joint","Discs","poison")
TITLES = ("A","D","Joint","Food","Poison")


def exposure(labels,pure,choices):
    """Count actual neural writes by raw slot. Mixed examples still enter training."""
    last = labels[FIRST-1:]
    if choices.shape!=(len(ARMS),len(last)) or choices.max()>2:
        raise ValueError("Expected a writer on every completed example")
    return {w:np.array([np.bincount(path[pure&(last==SOURCES.index(w))],minlength=3)
                        for path in choices]) for w in WORLDS}


def featured(clips,routes,i):
    """Select the forecast with the key available at this reading, including tick zero."""
    result = {}
    for (world,age),(candidates,_) in clips.items():
        slot = int(routes[world][i,128*age])
        result[world,age] = slot,candidates[slot,HORIZON[world]-1].copy()
    return result


def read(out,prior):
    frames = np.load(prior/"frames.npy",mmap_mode="r")
    with np.load(prior/"stream.npz") as raw, np.load(prior/"routes.npz") as record:
        labels,_,pure = ordered(raw,0)
        chosen,request,held = (record[k][0] for k in ("chosen","request","held"))
        committed = [timing(path,req,wait)[1] for path,req,wait in zip(chosen,request,held,strict=True)]
        reference = {w:record[w][0] for w in WORLDS}
    views,scores = {},{}
    for k,arm in enumerate(ARMS):
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            np.testing.assert_array_equal(f["chosen"],chosen[k])
            routes = {w:f[w+"_route"] for w in WORLDS}
        for w,path in routes.items():
            if path.shape!=(len(SAVES),ROWS[w]) or path.dtype!=np.uint8 or (path>2).any() or path[0].any():
                raise ValueError("Invalid checkpoint routes")
            np.testing.assert_array_equal(path[-1],reference[w][k])
        for i,t in enumerate(SAVES):
            row = json.loads((folder/f"test_{t}.json").read_text())
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w][i],minlength=3),row["Key"]["choice"][w])
            for method in ("Key","Auto",*FORCED):
                if not all(0<=row[method]["pct"][m]<=100 for m in MEASURES):
                    raise ValueError("Invalid percentage")
            scores[arm,t] = row
            views[arm,t] = featured(example(folder,t,3),routes,i)
            if t==0:
                for key,(_,image) in views[arm,t].items():
                    np.testing.assert_array_equal(image,views[ARMS[0],t][key][1])
    return SimpleNamespace(frames=frames,labels=labels,chosen=chosen,committed=committed,held=held,
                           pure=pure,counts=exposure(labels,pure,chosen),scores=scores,
                           views=views,truth=boards())


def acquisition(rows):
    """Keep the cutoffs unrounded. Include the first D pass in the risk interval."""
    good = [passes(row) for row in rows]
    stable = next((t for i,t in enumerate(SAVES) if all(good[i:])),None)
    stop = next((i for i,r in enumerate(rows) if r["D"]>=80),len(rows))
    drop = [rows[0][w]-min(r[w] for r in rows[:stop+1]) for w in ("A","Discs")]
    return stable,all(good[-3:]),drop


def event(data,t):
    p = Page()
    text = p.text
    j = t-FIRST
    world = data.labels[t-1]
    text(28,28,"VM 00310    /    A FIRST    /    LIVE TRAINING",14,GOOD,True)
    text(932,28,f"Tick {t:,}    ·    Update {j+1:,}",16,NOTE,True,"rm")
    text(28,70,"Which slot learns from this completed example?",25,INK,True)
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        panel(p,x,108,84,data.frames[t-1+offset],COLORS[data.labels[t-1+offset]])
        text(x,214,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,250,"24 input frames    ·    shown every fourth frame",15,INK,True)
    text(932,250,"8 targets    ·    ends in "+SOURCES[world],15,COLORS[world],True,"rm")
    text(28,292,"Policy",14,NOTE,True)
    text(281,292,"Slot updated",14,NOTE,True,"mm")
    text(504,292,"Routing key",14,NOTE,True,"mm")
    text(786,292,"Updates so far    /    slots 1, 2, 3",14,NOTE,True,"mm")
    for k,name in enumerate(LABELS):
        y = 339+63*k
        if k%2==0:
            p.box(24,y-29,936,y+29,PALE)
        text(34,y,name,17,HUES[k],True)
        slot = data.chosen[k,j]
        for n,count in enumerate(np.bincount(data.chosen[k,:j+1],minlength=3)):
            x = 221+60*n
            active = n==slot
            p.box(x-19,y-19,x+19,y+19,INK if active else "#d6e0ea")
            text(x,y,str(n+1),18,P.SURFACE if active else NOTE,True,"mm")
            text(691+95*n,y,f"{count:,}",16,INK,active,"mm")
        commit = data.committed[k][slot]
        if data.held[k,j]:
            state = "Still empty" if ARMS[k]=="Provisional" else "Existing slot"
        else:
            state = "First key" if commit==t else "Updated"
        text(504,y,state,16,INK,False,"mm")
    text(28,530,"Each dark square marks the active slot. One shared Transformer uses 15,808 private values per slot.",15,NOTE)
    text(28,566,"Provisional keeps training updates made before the new key is committed. Wait 24 trains an existing slot.",15,NOTE)
    return p


def forecasts(data,t,age=3):
    p = Page()
    text = p.text
    text(28,25,"VM 00310    /    OPEN FORECASTS",14,GOOD,True)
    text(932,25,f"First board, age {age}    ·    First Discs history",15,NOTE,True,"rm")
    text(28,65,f"After {t:,} training ticks",25,INK,True)
    caption = ("Each forecast uses the closest key available at this tick." if t else
               "No keys yet. Slot 1 uses the original vm-00241 predictor.")
    text(28,103,caption+" Percentages cover all open histories.",15,NOTE)
    for j,title in enumerate(("Last input",*LABELS,"Answer")):
        text(185+166*j,140,title,16,HUES[j-1] if 1<=j<=3 else INK,True,"mm")
    for j,w in enumerate(WORLDS):
        y = 163+116*j
        a = age if w!="Discs" else 0
        last,future = data.truth[w,a]
        text(28,y+20,"Food" if w=="Discs" else w,17,INK,True)
        text(28,y+50,f"+{HORIZON[w]}",16,NOTE,True)
        panel(p,185,y,82,last)
        panel(p,849,y,82,future[HORIZON[w]-1])
        for k,arm in enumerate(ARMS):
            x = 351+k*166
            slot,image = data.views[arm,t][w,a]
            panel(p,x,y,82,image,HUES[k])
            value = data.scores[arm,t]["Key"]["pct"][w]
            text(x,y+101,f"Slot {slot+1}    {value:.2f}%",14,HUES[k],True,"mm")
    p.box(28,513,932,514,P.GRID)
    for i,(method,label) in enumerate((("Key","Joint · visual key"),("Auto","Joint · suffix check"))):
        text(28,538+32*i,label,15,INK,True)
        for k,arm in enumerate(ARMS):
            value = data.scores[arm,t][method]["pct"]["joint"]
            text(351+166*k,538+32*i,f"{value:.2f}%",16,HUES[k],i==0,"mm")
    return p


def tick(t):
    if t is None:
        return "—"
    return str(t) if t<1000 else f"{t//1000}k"


def trajectory(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00310    /    VISUAL KEY LOOKUP",14,GOOD,True)
    text(932,26,"A first   ·   47,963 updates   ·   no replay",15,NOTE,True,"rm")
    text(28,66,"Can the learner add D and retain A and motion?",25,INK,True)
    text(28,102,"Percent correct. Joint requires both +7 answers on conflicts. Food and poison use +8. Green bars mark passes.",14,NOTE)
    text(28,161,"Ticks",14,INK,True)
    for k,name in enumerate(LABELS):
        x = 226+283*k
        text(x,132,name,17,HUES[k],True,"mm")
        for j,label in enumerate(TITLES):
            text(x-108+54*j,161,label,13,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 193+30*i
        if i>=len(SAVES)-3:
            p.box(23,y-14,937,y+14,PALE)
        text(28,y,tick(t),15,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]["Key"]["pct"]
            x = 226+283*k
            if passes(row):
                p.box(x-138,y-8,x-134,y+8,GOOD)
            for j,m in enumerate(MEASURES):
                text(x-108+54*j,y,f"{row[m]:.2f}",13,HUES[k] if j==2 else INK,j==2,"mm")
    for x in (367,650):
        p.box(x,122,x+1,414,P.GRID)
    text(28,442,"Sustained from",14,INK,True)
    text(28,472,"A / food drop",14,INK,True)
    for k,arm in enumerate(ARMS):
        start,passed,drop = acquisition([data.scores[arm,t]["Key"]["pct"] for t in SAVES])
        x = 245+275*k
        state = "Pass" if passed else "Fail"
        text(x,442,f"{tick(start)}    ·    {state}",16,HUES[k],True,"mm")
        text(x,472,f"{drop[0]:.2f}   /   {drop[1]:.2f} pts",15,INK,False,"mm")
    text(28,514,"Each shaded test must reach ≥60% joint, ≥80% D and ≥45% food together, using unrounded scores.",15,NOTE)
    text(28,544,"Sustained means every test from that tick onward passed. Drops are the largest losses from baseline",15,NOTE)
    text(28,571,"through the first test reaching 80% D, or the entire run if D never gets there. One stream, one seed.",15,NOTE)
    return p


def diagnostics(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00310    /    SLOT DIAGNOSTICS",14,GOOD,True)
    text(932,26,"48,000 training ticks   ·   A first",15,NOTE,True,"rm")
    text(28,65,"Do training assignments and later reads agree?",25,INK,True)
    text(28,100,"Columns 1–3 use the original slot numbers. Each forced score uses just that slot on every history in the row.",15,NOTE)
    xs = (174,235,296,365,420,475,548,611,674,771,875)
    for x,s in ((235,"Pure updates"),(420,"Key choices"),(611,"Forced %"),(823,"Selected %")):
        text(x,137,s,15,GOOD,True,"mm")
    for x,s in zip(xs,(*("1","2","3")*3,"Key","Suffix"),strict=True):
        text(x,164,s,14,NOTE,True,"mm")
    for i,w in enumerate(WORLDS):
        y = 188+i*103
        text(28,y,"Food +8" if w=="Discs" else w+" +7",15,INK,True)
        p.box(123,y,932,y+1,P.GRID)
        for k,arm in enumerate(ARMS):
            yy = y+23+26*k
            if k%2==0:
                p.box(28,yy-12,932,yy+12,PALE)
            text(33,yy,LABELS[k],15,HUES[k],True)
            row = data.scores[arm,SAVES[-1]]
            count = (*data.counts[w][k],*row["Key"]["choice"][w])
            values = [f"{n:,}" for n in count]+[f'{row[m]["pct"][w]:.2f}' for m in (*FORCED,"Key","Auto")]
            for x,s in zip(xs,values,strict=True):
                text(x,yy,s,14,INK,x==771,"mm")
    for x in (329,510,712):
        p.box(x,125,x+1,481,P.GRID)
    text(28,508,"Pure updates count only examples entirely in that world. All mixed examples also trained their selected slot.",14,NOTE)
    text(28,536,"Key counts show the primary test choices across 896 histories per letter rule and 1,024 Discs histories.",14,NOTE)
    text(28,566,"Suffix compares all three forecasts of the last eight observed frames. Its choices never affect training.",15,NOTE)
    return p


def scenes(data):
    for world in ("D","Discs"):
        onset = int(np.flatnonzero(data.labels==SOURCES.index(world))[0]+1)
        for t in range(onset-8,onset+48):
            yield event(data,t),1
    for t in SAVES:
        yield forecasts(data,t),3*FPS
    yield forecasts(data,SAVES[-1],0),3*FPS
    yield diagnostics(data),10*FPS
    yield trajectory(data),10*FPS


def render(out,prior):
    data = read(out,prior)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((trajectory(data),forecasts(data,SAVES[-1]),diagnostics(data))):
        p.image.paste(page.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    image = p.image.resize((960,1800),Image.Resampling.LANCZOS)
    for colors in (180,144,116,96,72,48):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size<200000:
            break
    else:
        raise ValueError("Oversized chart")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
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
    for key in ("out","prior"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
