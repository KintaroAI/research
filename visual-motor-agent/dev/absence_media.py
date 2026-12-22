"""Task 00332. Inspect retrieval and retention before any return update."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from absence_inputs import SAVES
from assignment_media import example
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from ongoing_media import passes, tick
import readme_images as P
from steady_media import SLOTS
from suffix_media import WORLDS, panel
from unbroken_inputs import A, DISCS
from unbroken_media import COLORS


ARMS = ("All", "Steady")
HUES = ("#375493", GOOD)
LATE = 120000
SLOT = 1  # Zero-based index of the original D writer.


def inventory(labels, paths):
    """Count proposals, applied steps and skips. Include the previous 31 Discs frames."""
    if not np.isin(labels, [A, DISCS]).all() or paths.shape != (3, len(labels)):
        raise ValueError("Expected a complete A and Discs trace")
    if np.any(paths[0] > 2) or np.any((paths[2] != paths[0]) & (paths[2] != 3)):
        raise ValueError("Invalid or reassigned writer")
    np.testing.assert_array_equal(paths[0], paths[1])
    padded = np.pad(labels, (31, 0), constant_values=DISCS)
    mixed = np.ptp(np.lib.stride_tricks.sliding_window_view(padded, 32), axis=1) != 0
    masks = ((labels == A) & ~mixed, (labels == DISCS) & ~mixed, mixed)
    counts = np.array([[np.bincount(path[mask], minlength=4) for mask in masks] for path in paths])
    running = np.pad(np.cumsum(paths == SLOT, axis=1), ((0, 0), (1, 0)))
    return padded, mixed, counts, running


def d_scores(row):
    return np.array([row[m]["pct"]["D"] for m in ("Key", "Second")])


def retained(row, start):
    return passes(row["Key"]["pct"]) and bool((d_scores(start)-d_scores(row) <= 2).all())


def by_age(key):
    """Aggregate glyph hits, keeping the first frame of a new board separate."""
    groups = key["pairs"]["ages"]
    def rate(ages):
        rows = [groups[str(a)]["all"] for a in ages]
        return 100*sum(r["D"] for r in rows)/sum(r["total"] for r in rows)
    return rate([0]), rate(range(1, 7))


def read(out):
    with np.load(out/"stream.npz") as f:
        labels = f["labels"]
    frames = np.load(out/"frames.npy", mmap_mode="r")
    if frames.shape != (SAVES[-1]+31, 64, 64) or len(labels) != SAVES[-1]:
        raise ValueError("Missing warm tail or gap frames")
    routes, paths, scores, clips = {}, [], {}, {}
    for arm in ARMS:
        folder = out/arm
        with np.load(folder/"selection.npz") as f:
            if not paths:
                paths.append(f["chosen"])
                routes = {w:f[w+"_route"] for w in WORLDS}
            np.testing.assert_array_equal(f["chosen"], paths[0])
            for w in WORLDS:
                np.testing.assert_array_equal(f[w+"_route"], routes[w])
        with np.load(folder/"training.npz") as f:
            paths.append(f["chosen"])
        for i,t in enumerate(SAVES):
            row = json.loads((folder/f"test_{t}.json").read_text())
            for w in WORLDS:
                np.testing.assert_array_equal(np.bincount(routes[w][i], minlength=3), row["Key"]["choice"][w])
            scores[arm,t] = row
        for t in (0, SAVES[-1]):
            clips[arm,t] = example(folder,t,3)
    for method in ("Key", "Second", "Auto"):
        if scores["All",0][method] != scores["Steady",0][method]:
            raise ValueError("Inconsistent initial scores")
    case = cross_data.exam("D")
    truth = {("D",age):(cross_data.render(case["history"][age,0,-1]),
                        cross_data.render(case["future"][age,0])) for age in (0,3)}
    paths = np.stack(paths)
    padded, mixed, counts, running = inventory(labels, paths)
    return SimpleNamespace(labels=padded, frames=frames, paths=paths, mixed=mixed, counts=counts,
                           running=running, routes=routes, scores=scores, clips=clips, truth=truth)


def event(data, t):
    """Training decision t uses frames[t-1:t+31]. No model sees the source labels."""
    p = Page()
    text = p.text
    j = t-1
    text(28,26,"VM 00317    /    TRAINING WITHOUT D",14,GOOD,True)
    text(932,26,f"Gap tick {t:,}   ·   "+("Mixed window" if data.mixed[j] else "Pure window"),16,NOTE,True,"rm")
    text(28,67,"Does the router still send updates to slot 2?",24,INK,True)
    text(932,67,"A shift" if data.labels[j+31]==A else "Discs",18,INK,True,"rm")
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        frame = j+31+offset
        panel(p,x,102,82,data.frames[frame],COLORS[data.labels[frame]])
        text(x,207,"Now" if not offset else str(offset),14,NOTE,True,"mm")
    text(28,235,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,235,"8 training targets",15,INK,True,"rm")
    left = max(0,j-63)
    text(28,278,"Decision",14,NOTE,True)
    text(233,278,"Active slot",14,NOTE,True,"mm")
    text(334,278,f"Ticks {left+1:,}–{t:,}",14,NOTE,True)
    text(932,278,"Slot 2 total",14,NOTE,True,"rm")
    for k,name in enumerate(("Proposed","All writes","Steady writes")):
        y = 321+61*k
        path = data.paths[k]
        text(28,y,name,16,INK if not k else HUES[k-1],True)
        for n in range(3):
            x = 186+47*n
            active = n==path[j]
            p.box(x-18,y-18,x+18,y+18,SLOTS[n] if active else "#dde5eb")
            text(x,y,str(n+1),17,"white" if active else NOTE,True,"mm")
        for pos in range(left,j+1):
            x = 808-7.5*(j-pos)
            slot = path[pos]
            p.box(x,y-16,x+6,y+16,SLOTS[slot] if slot<3 else "#dce3eb")
        text(925,y,f"{data.running[k,t]:,}",17,INK,True,"rm")
    text(28,503,"The same router proposes a writer every tick. Gray means no update. Slot 2 previously learned D.",15,NOTE)
    text(28,540,"All writes on every proposal. Steady waits for 32 consecutive proposals of the same writer.",15,NOTE)
    if t<=60:
        caption = "The opening window includes 31 previous Discs frames."
    elif t<=2548:
        caption = "First switch from A to Discs."
    elif np.any(data.paths[0,2548:]==SLOT):
        caption = "First slot 2 proposal after the preceding excerpt."
    else:
        caption = "Last 60 gap ticks."
    text(28,573,caption+" Labels are for analysis only.",15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    text(28,25,"VM 00317    /    OPEN ACCURACY (%)",14,GOOD,True)
    text(932,25,"240,000 additional ticks    ·    A and Discs only",15,NOTE,True,"rm")
    text(28,64,"Can the model still find and use its D skill?",25,INK,True)
    text(28,98,"Key D uses visual lookup. Fixed D forces slot 2. Writes count all updates to slot 2 since the gap began.",15,NOTE)
    text(28,156,"Gap",14,INK,True)
    for k,arm in enumerate(ARMS):
        x = 112+427*k
        text(x+174,127,arm,17,HUES[k],True,"mm")
        for m,title in enumerate(("A","Key D","Fixed D","Joint","Food","Writes")):
            text(x+70*m,156,title,14,NOTE,True,"mm")
    for i,t in enumerate(SAVES):
        y = 184+23*i
        if t>=LATE:
            p.box(21,y-11,939,y+11,PALE)
        text(28,y,tick(t),14,INK,True)
        for k,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            key = row["Key"]["pct"]
            x = 112+427*k
            if t>=LATE:
                color = GOOD if retained(row,data.scores[arm,0]) else BAD
                p.box(x-34,y-8,x-30,y+8,color)
            values = (key["A"], *d_scores(row), key["joint"], key["Discs"])
            for m,value in enumerate(values):
                text(x+70*m,y,f"{value:.2f}",14,HUES[k] if m in (1,2) else INK,m in (1,2),"mm")
            text(x+350,y,f"{data.running[k+1,t]:,}",14,INK,False,"mm")
    p.box(501,120,502,495,P.GRID)
    late = [t for t in SAVES if t>=LATE]
    for k,arm in enumerate(ARMS):
        passes_n = sum(retained(data.scores[arm,t],data.scores[arm,0]) for t in late)
        text(281+427*k,514,f"{arm}    ·    {passes_n}/{len(late)} late checks passed",16,HUES[k],True,"mm")
    text(28,549,"Each shaded check needs ≥60% joint, ≥80% Key D, ≥45% food and ≤2 points lost on each D score.",15,NOTE)
    text(28,577,"Green bars mark passes. Orange marks failures. All scores except Fixed D use the same visual lookup.",15,NOTE)
    return p


def exposure(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00317    /    THE ORIGINAL D SLOT",14,GOOD,True)
    text(932,26,"80 blocks    ·    no D training examples",15,NOTE,True,"rm")
    text(28,67,"What reached slot 2 during the gap?",25,INK,True)
    xs = (208,315,422,548,669,779,889)
    for x,s in ((315,"All windows by slot"),(548,"Skipped"),(779,"Slot 2 by window type")):
        text(x,110,s,15,GOOD,True,"mm")
    for x,s in zip(xs,("1","2","3","Total","Pure A","Discs only","Mixed"),strict=True):
        text(x,140,s,14,NOTE,True,"mm")
    for i,name in enumerate(("Proposed","All writes","Steady writes")):
        y = 172+33*i
        counts = data.counts[i]
        text(28,y,name,15,INK if not i else HUES[i-1],True)
        for x,n in zip(xs,(*counts.sum(0),*counts[:,SLOT]),strict=True):
            text(x,y,f"{n:,}",15,INK,x==315,"mm")
    for x in (485,608):
        p.box(x,96,x+1,253,P.GRID)
    text(28,277,"Mixed windows span a switch. A proposal can change the router even when the optimizer skips the step.",15,NOTE)
    p.box(28,301,932,302,P.GRID)
    text(28,335,"D at the start and return",20,INK,True)
    text(932,335,"Open histories   ·   before any return update",15,NOTE,True,"rm")
    xs = (221,339,457,568,681,789,899)
    for x,s in zip(xs,("Key → 2","First","Later","Key D","Fixed D","Suffix D","Poison"),strict=True):
        text(x,371,s,14,NOTE,True,"mm")
    for j,(arm,t) in enumerate((("All",0),("All",SAVES[-1]),("Steady",SAVES[-1]))):
        y = 404+33*j
        row = data.scores[arm,t]
        text(28,y,"Shared start" if not t else arm+" return",15,INK if not t else HUES[j-1],True)
        n = row["Key"]["choice"]["D"][SLOT]
        text(xs[0],y,f"{n}/896",15,INK,False,"mm")
        values = (*by_age(row["Key"]),*d_scores(row),row["Auto"]["pct"]["D"],row["Key"]["pct"]["poison"])
        for x,value in zip(xs[1:],values,strict=True):
            text(x,y,f"{value:.2f}",15,INK,x in (568,681),"mm")
    text(28,514,"First and Later split Key D by the board’s first visible frame versus its six later frames.",15,NOTE)
    text(28,544,"Key → 2 counts D histories routed to slot 2. Suffix selects by error on the last eight observed frames.",15,NOTE)
    text(28,574,"When slot 2 receives no updates, retention measures isolation. The test uses one recording.",15,NOTE)
    return p


def forecasts(data,t,h=7):
    """Both stored D histories, never chosen from scores. h is one-based."""
    p = Page()
    text = p.text
    text(28,26,"VM 00317    /    OPEN D FORECASTS",14,GOOD,True)
    text(932,26,"No refresher training on D",15,NOTE,True,"rm")
    title = "D returns after 240,000 ticks" if t else "D before the gap"
    text(28,67,title,25,INK,True)
    text(932,67,f"Prediction horizon   +{h}",17,INK,True,"rm")
    text(28,104,"The same first board at two ages. The visual key picks one slot. Fixed always uses the original D slot.",15,NOTE)
    xs = (156,314,442,607,735,879)
    for x,label in zip(xs,("Last input","All · key","All · fixed","Steady · key","Steady · fixed","Answer"),strict=True):
        text(x,146,label,15,INK,True,"mm")
    for i,age in enumerate((0,3)):
        y = 173+i*146
        board,future = data.truth["D",age]
        slot = int(data.routes["D"][SAVES.index(t),128*age])
        text(28,y+30,"First" if not age else "Fourth",16,INK,True)
        text(28,y+57,"frame",15,NOTE)
        panel(p,xs[0],y,94,board)
        panel(p,xs[-1],y,94,future[h-1])
        for k,arm in enumerate(ARMS):
            candidates,_ = data.clips[arm,t]["D",age]
            for m,choice in enumerate((slot,SLOT)):
                x = xs[1+2*k+m]
                panel(p,x,y,94,candidates[choice,h-1],HUES[k])
                text(x,y+117,f"Slot {choice+1}",14,HUES[k],True,"mm")
    p.box(28,461,932,462,P.GRID)
    text(28,493,"D across all 896 histories at +7",17,INK,True)
    text(28,531,"Accuracy",15,NOTE,True)
    text(28,566,"Change (points)",15,NOTE,True)
    for k,arm in enumerate(ARMS):
        values = d_scores(data.scores[arm,t])
        for m,(value,change) in enumerate(zip(values,values-d_scores(data.scores[arm,0]),strict=True)):
            x = xs[1+2*k+m]
            text(x,531,f"{value:.2f}%",17,HUES[k],True,"mm")
            text(x,566,f"{change:+.2f}",16,INK,False,"mm")
    return p


def excerpts(paths):
    """Beginning, first switch to motion, and first later proposal of slot 2 if present."""
    n = paths.shape[1]
    candidates = np.flatnonzero(paths[0]==SLOT)+1
    later = candidates[candidates>2548]
    third = int(np.clip(later[0]-12,2549,n-59)) if len(later) else n-59
    return (1,2489,third)


def scenes(data):
    yield forecasts(data,0),5*FPS
    for start in excerpts(data.paths):
        for t in range(start,start+60):
            yield event(data,t),1
    yield exposure(data),10*FPS
    for h in range(1,9):
        yield forecasts(data,SAVES[-1],h),8
    yield forecasts(data,SAVES[-1]),9*FPS
    yield trajectory(data),13*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(1800)
    for i,page in enumerate((trajectory(data),exposure(data),forecasts(data,SAVES[-1]))):
        chart.image.paste(page.image,(0,1200*i))
        if i:
            chart.box(28,600*i,932,600*i+1,P.GRID)
    image = chart.image.resize((960,1800),Image.Resampling.LANCZOS)
    path = out/"images"/"accuracy.png"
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
    parser.add_argument("--out",type=Path,required=True)
    render(parser.parse_args().out)
