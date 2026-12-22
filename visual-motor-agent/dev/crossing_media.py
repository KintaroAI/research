"""Task 00297. Follow one uninterrupted rapid stream, then compare all six schedules."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
from crossing_run import KINDS, NAMES
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from priming_scores import _read
import readme_images as P
from suffix_media import COLORS, panel


DEMO = "rapid_short"
SHOWN = ("Suffix","One","Two","Four","Supported","Provisional")
GOLD = "#ffcc5e"
PROV = NAMES.index("Provisional")
FOUR = NAMES.index("Four")
WINDOW = 32


def stream(boards,pixels,cue,index,base,burst,actual,route):
    """Fixed slice, including all outcomes up to and after the first burst."""
    np.testing.assert_array_equal(actual,base^burst)
    np.testing.assert_array_equal(route[NAMES.index("Suffix")],cue[index])
    np.testing.assert_array_equal(route[NAMES.index("Informed")],actual)
    current = boards[index]
    following = np.where(actual[:,None],cross_data.substitute(current,1),np.roll(current,1,axis=1))
    np.testing.assert_array_equal(following[:-1],current[1:])
    observed,truth = cross_data.render(current),cross_data.render(following)
    models = pixels[index]
    glyphs = _read(models.reshape(-1,64,64)).reshape(len(index),2,16)
    missed = (glyphs != _read(truth)[:,None]).sum(-1)
    cost = np.square(models.astype(float)-truth[:,None]).mean((-1,-2))
    paid = missed[np.arange(len(index)),route]
    counts = np.pad(paid.cumsum(1),((0,0),(1,0)))
    start = int(np.flatnonzero(burst)[0])
    end = start+int(np.flatnonzero(burst[start:]==0)[0])
    # Predetermined prefix of draw 0 contains bursts of both lengths and two base switches.
    stop = 39
    return SimpleNamespace(observed=observed,truth=truth,models=models,missed=missed,cost=cost,
                           base=base,burst=burst,actual=actual,route=route,counts=counts,
                           start=start,end=end,stop=stop)


def load(out):
    with np.load(out/"cache.npz") as cache, np.load(out/f"{DEMO}.npz") as path:
        s = stream(cache["boards"],cache["pixels"],cache["cue"],path["index"][0,0],
                   path["base"][0],path["burst"][0],path["actual"][0],path["route"][0,0])
    results = json.loads((out/"summary.json").read_text())["results"]
    for kind in KINDS:
        for name in NAMES:
            row = results[kind][name]
            draws = np.asarray(row["by_draw"])
            if (draws.shape != (128,) or not ((draws>=0)&(draws<=8192)).all()
                    or not 0<=row["switches"]<=511):
                raise ValueError("Unexpected stream statistics")
            np.testing.assert_allclose(draws.mean(),row["misses"],rtol=0,atol=1.e-6)
    return s,results


def timeline(p,s,i,reveal):
    """Blank future columns, with the current choices visible before their outcome."""
    left = max(0,i+1-WINDOW)
    elapsed = i+int(reveal)
    p.text(28,306,"Action",14,NOTE,True)
    p.text(899,306,"Errors",14,NOTE,True,"mm")
    rows = [("Base rule",s.base),("Applied",s.actual)]
    rows.extend((name,s.route[NAMES.index(name)]) for name in SHOWN)
    for j,(title,_) in enumerate(rows):
        y = 331+24*j
        p.text(28,y,title,14,INK,True)
        if title in NAMES:
            count = s.counts[NAMES.index(title),elapsed]
            p.text(899,y,str(count),14,INK,True,"mm")
    for k in range(WINDOW):
        t = left+k
        x = 159+22*k
        if t==i or (t%4==0 and t<i-1):
            p.text(x,306,str(t+1),13,INK if t==i else NOTE,t==i,"mm")
        for j,(_,actions) in enumerate(rows):
            y = 331+24*j
            if t>i or (j<2 and t==elapsed):
                p.box(x-10,y-10,x+10,y+10,PALE)
                continue
            if j==1 and s.burst[t]:
                p.box(x-11,y-12,x+11,y+12,GOLD)
            m = actions[t]
            p.box(x-9,y-9,x+9,y+9,COLORS[m])
            p.text(x,y,"AD"[m],13,"white",True,"mm")


def explanation(s,i):
    """Describe the first real perturbation even when it overlaps a base switch."""
    a,b = "AD"[s.actual[i]],"AD"[s.base[i]]
    if s.burst[i]:
        return f"A brief reversal applies {a} instead of {b}"
    if i and s.burst[i-1]:
        return f"The burst ends and the board follows {b}"
    if i and s.base[i]!=s.base[i-1]:
        return f"The underlying rule switches to {b}"
    return f"Rule {b} continues"


def event(s,i,reveal):
    p = Page()
    text = p.text
    m = int(s.route[PROV,i])
    text(28,25,"VM 00282    /    RAPID WITH SHORT BURSTS",13,GOOD,True)
    text(932,25,f"Draw 0   ·   Board 0   ·   Action {i+1} of 512",15,NOTE,True,"rm")
    text(28,65,explanation(s,i) if reveal else "Both models see the same 24 frames",24,INK,True)
    text(932,65,"Provisional chose "+"AD"[m],16,COLORS[m],True,"rm")
    for j,title in enumerate(("Current board","Model A   +7","Model D   +7","Actual   +7")):
        x = 135+230*j
        text(x,104,title,16,COLORS[j-1] if j in (1,2) else INK,True,"mm")
        if j==3 and not reveal:
            p.box(x-64,126,x+64,254,PALE)
            text(x,190,"?",32,NOTE,True,"mm")
        else:
            board = s.observed[i] if j==0 else s.truth[i] if j==3 else s.models[i,j-1]
            panel(p,x,126,128,board,COLORS[m] if j==1+m else None)
        if j==0:
            caption = "Frame 4 of 7"
        elif j in (1,2):
            caption = f"{s.missed[i,j-1]} of 16 letters missed" if reveal else ("Shift right","Replace in place")[j-1]
        else:
            caption = "Next input board" if reveal else "Awaiting outcome"
        text(x,278,caption,14,NOTE,False,"mm")
    timeline(p,s,i,reveal)
    if reveal:
        a,d = s.cost[i]
        result = "A wins" if a<d else "D wins" if d<a else "Tie"
        message = f"Pixel MSE   ·   {result}     A {a/255**2:.5f}     D {d/255**2:.5f}"
        if i+1<s.route.shape[1]:
            message += "      Next Provisional choice   "+"AD"[s.route[PROV,i+1]]
    else:
        message = "Suffix compares predictions of visible frames 17–24. The border marks the Provisional choice."
    text(28,539,message,15,INK,True)
    text(28,574,"Gold marks reversals. One, Two and Four need that many wins in a row. Errors count missed letters since action 1.",15,NOTE)
    return p


def decision(p,s,top=0):
    """Compare the first burst with the first base change on this same stream."""
    text = p.text
    text(28,top+34,"A brief reversal and a lasting change",24,INK,True)
    text(28,top+74,"A shifts each letter right. D replaces each letter in place. Every new board becomes the next input.",15,NOTE)
    text(28,top+105,"The schedule reverses the rule for two or three actions at a time. Only the viewer sees the schedule.",15,NOTE)
    switch = np.flatnonzero(s.base[1:]!=s.base[:-1])[0]+1
    for j,name in enumerate(("Completed action","Base rule","Applied","Pixel winner","Next Suffix","Next Supported","Next Provisional","Next Four")):
        text(28,top+182+j*35,name,15,INK,True)
    for left,start,heading in ((222,s.start,"First burst"),(607,switch,"First rule change")):
        text(left+133,top+145,heading,16,INK,True,"mm")
        for k in range(6):
            i = start+k
            x = left+53*k
            text(x,top+182,str(i+1),14,NOTE,True,"mm")
            decisions = s.route[:,i+1]
            values = (s.base[i],s.actual[i],s.cost[i].argmin(),decisions[NAMES.index("Suffix")],
                      decisions[NAMES.index("Supported")],decisions[PROV],decisions[FOUR])
            for j,v in enumerate(values):
                y = top+217+j*35
                if (j==1 and s.burst[i]) or (j==5 and v!=decisions[FOUR]):
                    p.box(x-24,y-17,x+24,y+17,GOLD)
                p.box(x-20,y-13,x+20,y+13,COLORS[v])
                text(x,y,"AD"[v],15,"white",True,"mm")
    text(28,top+473,"Gold marks an applied reversal or a temporary Provisional choice. Each next choice uses the completed outcome.",14,NOTE)
    text(28,top+512,"Supported switches after two wins backed by Suffix. Otherwise it waits for four.",16,INK,True)
    text(28,top+544,"Provisional tries the same shortcut but returns if the streak breaks before four wins.",16,INK,True)
    text(28,top+576,"A win means lower pixel error. Suffix picks the model that better predicted the last eight visible frames.",14,NOTE)


def comparison(p,results,top=0):
    text = p.text
    text(28,top+34,"Mean errors and switches per stream",24,INK,True)
    if all(results[k]["One"]["misses"]<min(results[k][n]["misses"] for n in NAMES if n not in ("One","Informed"))
           for k in KINDS):
        text(932,top+34,"One leads all six tests without answers",16,GOOD,True,"rm")
    text(28,top+74,"Each cell shows missed letters / switches per 8,192 letters. Green marks the lowest error without answers.",15,NOTE)
    for j,title in enumerate(("Stable   ·   48–80 actions","Rapid   ·   8–16 actions")):
        text(342+j*396,top+114,title,16,INK,True,"mm")
    text(28,top+148,"Burst length",14,NOTE,True)
    for j,name in enumerate(NAMES):
        y = top+183+j*34
        if not j%2:
            p.box(22,y-16,938,y+16,PALE)
        text(28,y,name,15,INK,True)
    for j,key in enumerate(KINDS):
        x = 210+j*132
        text(x,top+148,("Clean","2–3","4–5")[j%3],14,NOTE,True,"mm")
        rows = results[key]
        best = min(rows[k]["misses"] for k in NAMES if k!="Informed")
        for h,name in enumerate(NAMES):
            row = rows[name]
            leading = row["misses"]==best and name!="Informed"
            label = f"{row['misses']:,.1f} / {row['switches']:.1f}"
            text(x,top+183+h*34,label,14,GOOD if leading else INK,leading,"mm")
    p.box(539,top+101,540,top+437,P.GRID)
    text(28,top+465,"Short bursts   ·   Draws where Provisional misses fewer letters than Supported",16,INK,True)
    for i,kind in enumerate(("stable_short","rapid_short")):
        row = results[kind]
        wins = (np.asarray(row["Provisional"]["by_draw"])<row["Supported"]["by_draw"]).sum()
        name = ("Stable","Rapid")[i]
        text(28+463*i,top+504,f"{name}    {wins} of 128 draws   ·   {wins/128:.1%}",17,GOOD if wins>=96 else NOTE,True)
    text(28,top+544,"Each paired draw averages four starting boards. The target is 75% plus lower mean error than Supported and Four.",14,NOTE)
    text(28,top+575,"Delayed uses support from eight actions ago. Informed knows the actual rule but still uses the frozen models.",14,NOTE)


def chart(path,s,results):
    p = Page(1800)
    p.image.paste(event(s,s.end,True).image)
    decision(p,s,600)
    comparison(p,results,1200)
    for y in (600,1200):
        p.box(28,y,932,y+1,P.GRID)
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(224,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
        raise ValueError("Oversized chart")


def scenes(s,results):
    for i in range(s.stop):
        yield event(s,i,False),32 if i==0 else 4
        yield event(s,i,True),33 if i==s.end else 9
    for draw,data,hold in ((decision,s,8),(comparison,results,10)):
        p = Page()
        draw(p,data)
        yield p,hold*FPS


def render(out):
    s,results = load(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(out/"images"/"accuracy.png",s,results)
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(s,results):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    render(**vars(parser.parse_args()))
