"""Task 00333. Follow two conflicting substitutions through a three-slot learner."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, SAMPLES, choose
import competition_inputs as I
import cross_data
from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, SIZE, Page
from folio_eval import decode
from ongoing_media import passes, tick
import readme_images as P
from shift_scores import GLYPHS
from steady_media import SLOTS
from suffix_media import panel


RULES = ("D", "E")
HUES = (SLOTS[1], GOOD)
CELLS = 7*128*16
LATE = 24000
METHODS = ("Key","Auto",*FORCED)


def inventory(proposals, writes):
    """Count actual updates, including those in windows spanning a board change."""
    if (writes.shape != proposals.shape or not len(proposals)
            or not np.isin(proposals,[0,1,2]).all()
            or not ((writes==proposals)|(writes==3)).all()):
        raise ValueError("Missing or reassigned writer")
    edges = np.r_[0, np.flatnonzero(np.diff(proposals))+1, len(proposals)]
    longest = np.zeros(3,int)
    np.maximum.at(longest,proposals[edges[:-1]],np.diff(edges))
    counts = np.bincount(proposals,minlength=3)
    applied = np.bincount(writes,minlength=4)[:3]
    return np.stack([counts,applied,counts-applied,longest])


def paired(d,e):
    """Use both archived ages of the first board. Check all endings and conflicts."""
    np.testing.assert_array_equal(d["history"][:,:,-1],e["history"][:,:,-1])
    if np.any(d["future"][:,:,6]==e["future"][:,:,6]):
        raise ValueError("D and E must differ on every +7 target")
    pages,truth = {},{}
    for rule,case in zip(RULES,(d,e),strict=True):
        for row in SAMPLES["D"]:
            age = row//128
            history = case["history"][age,0,[-15,-8,-1]]
            right = case["future"][age,0,6]
            pages[rule,age] = cross_data.render(np.vstack((history,right)))
            truth[rule,age] = GLYPHS[right]
    return pages,truth


def visual(row):
    """Single visual lookup, forced slot 2, and D answers replaced by E."""
    base, extra = row
    key = base["Key"]["pct"]
    other = extra["Key"]
    return dict(A=key["A"],D=key["D"],AD=key["joint"],food=key["Discs"],
                E=100*other["E"]/CELLS,DE=100*other["both"]/CELLS,
                replacement=100*other["replacement"]/CELLS,
                fixed=base["Second"]["pct"]["D"])


def qualifies(row,opening):
    pct = visual(row)
    start = visual(opening)
    return (passes(row[0]["Key"]["pct"]) and pct["E"]>=80 and pct["DE"]>=60
            and all(start[k]-pct[k]<=2 for k in ("D","fixed")))


def read(out):
    root = out/"Steady"
    frames = np.load(out/"frames.npy",mmap_mode="r")
    with np.load(root/"training.npz") as f:
        writes = f["chosen"]
    with np.load(root/"selection.npz") as f:
        proposals = f["chosen"]
        routes = {w:f[w+"_route"] for w in RULES}
    if frames.shape!=(I.LENGTH+31,64,64) or proposals.shape!=(I.LENGTH,):
        raise ValueError("Missing the warm tail or a proposal")
    counts = inventory(proposals,writes)
    pages,truth = paired(cross_data.exam("D"),I.exam())
    scores,clips,hits = {},{},{}
    for i,t in enumerate(I.SAVES):
        base,extra = [json.loads((root/f"{prefix}_{t}.json").read_text()) for prefix in ("test","extra")]
        scores[t] = base,extra
        for method in METHODS:
            np.testing.assert_equal(extra[method]["D"],base[method]["D"]["correct"])
        for rule,prefix in zip(RULES,("test","extra"),strict=True):
            expected = base["Key"]["choice"]["D"] if rule=="D" else extra["Key"]["choice"]
            np.testing.assert_array_equal(np.bincount(routes[rule][i],minlength=3),expected)
            with np.load(root/f"{prefix}_{t}.npz") as f:
                sample = f[rule+"_sample"][:,:,6]
                np.testing.assert_array_equal(f[rule+"_choice"],choose(f[rule+"_loss"]))
            guesses,_ = decode(sample,np.broadcast_to(np.arange(16),(3,2,16)))
            for k,row in enumerate(SAMPLES["D"]):
                age = row//128
                slot = int(routes[rule][i,row])
                clips[rule,t,age] = (slot,sample[slot,k],sample[1,k])
                hits[rule,t,age] = (guesses[:,k]==truth[rule,age]).sum(-1)
    return SimpleNamespace(frames=frames,proposals=proposals,writes=writes,counts=counts,
                           scores=scores,pages=pages,clips=clips,hits=hits)


def forecast(data,t,age=3):
    p = Page()
    text = p.text
    text(28,26,"VM 00318    /    SAME ENDING, DIFFERENT RULES",14,GOOD,True)
    text(932,26,f"After {t:,} ticks of E",16,INK,True,"rm")
    text(28,66,"Do different histories still give different answers?",24,INK,True)
    when = "first" if age==0 else "fourth"
    text(28,103,f"First paired board at its {when} frame. Earlier pages reveal the rule. All 16 answers differ at +7.",15,NOTE)
    xs = (139,271,403,560,699,866)
    for x,s in zip(xs,("−14","−7","Last input","Key +7","Slot 2 +7","Answer +7"),strict=True):
        text(x,145,s,15,INK,True,"mm")
    for i,rule in enumerate(RULES):
        y = 172+147*i
        text(28,y+47,rule,26,HUES[i],True)
        slot,key,fixed = data.clips[rule,t,age]
        a,b,last,right = data.pages[rule,age]
        for j,(x,image) in enumerate(zip(xs,(a,b,last,key,fixed,right),strict=True)):
            panel(p,x,y,94,image,HUES[i] if j in (3,5) else None)
        hits = data.hits[rule,t,age]
        text(xs[3],y+116,f"Slot {slot+1}  ·  {hits[slot]}/16",14,HUES[i],True,"mm")
        text(xs[4],y+116,f"{hits[1]}/16",14,INK,True,"mm")
    p.box(28,459,932,460,P.GRID)
    pct = visual(data.scores[t])
    text(28,490,"Visual accuracy across all 14,336 positions",17,INK,True)
    for x,label,k,color in ((28,"D","D",HUES[0]),(220,"E","E",HUES[1]),(415,"Both","DE",INK),(654,"D giving E","replacement",BAD)):
        text(x,529,f"{label}   {pct[k]:.2f}%",18,color,True)
    base,extra = data.scores[t]
    d,e = base["Key"]["choice"]["D"][1],extra["Key"]["choice"][1]
    text(28,572,f"Visual lookup chose slot 2 for {d}/896 D histories and {e}/896 E histories. Slot 2 learned D before E arrived.",15,NOTE)
    return p


def event(data,t):
    p = Page()
    text = p.text
    j = t-1
    text(28,26,"VM 00318    /    LEARNING E",14,GOOD,True)
    text(932,26,f"Tick {t:,}    ·    Board {j//500+1} of 96",16,INK,True,"rm")
    text(28,69,"Which slot receives the update?",25,INK,True)
    for i,offset in enumerate(range(-28,1,4)):
        x = 80+111*i+(20 if i>=6 else 0)
        index = j+31+offset
        panel(p,x,104,84,data.frames[index],SLOTS[2] if index<31 else HUES[1])
        text(x,211,"Now" if offset==0 else str(offset),14,NOTE,True,"mm")
    text(28,244,"24 inputs   ·   every fourth frame shown",15,INK,True)
    text(932,244,"8 observed targets",15,INK,True,"rm")
    left = max(0,j-63)
    text(28,291,"Decision",14,NOTE,True)
    text(220,291,"Active slot",14,NOTE,True,"mm")
    text(334,291,f"Ticks {left+1:,}–{t:,}",14,NOTE,True)
    text(932,291,"Slot 2 total",14,NOTE,True,"rm")
    for k,(name,path) in enumerate((("Proposed",data.proposals),("Updated",data.writes))):
        y = 343+66*k
        text(28,y,name,17,INK,True)
        for n in range(3):
            x = 173+47*n
            active = n==path[j]
            p.box(x-18,y-18,x+18,y+18,SLOTS[n] if active else "#dde5eb")
            text(x,y,str(n+1),17,"white" if active else NOTE,True,"mm")
        for pos in range(left,j+1):
            x = 808-7.5*(j-pos)
            slot = path[pos]
            p.box(x,y-16,x+6,y+16,SLOTS[slot] if slot<3 else "#dce3eb")
        text(925,y,f"{(path[:t]==1).sum():,}",17,INK,True,"rm")
    text(28,473,"Slot 1 learned A, slot 2 learned D and slot 3 learned Discs. All three can still change.",16,INK,True)
    text(28,515,"Gray means no update. Learning requires 32 consecutive proposals of the same writer.",15,NOTE)
    caption = ("The first window contains 31 Discs frames from the preceding run." if t<100 else
               "Board 2 starts at tick 501. The router receives no boundary cue or reset.")
    text(28,554,caption,15,NOTE)
    return p


def trajectory(data):
    p = Page()
    text = p.text
    text(28,25,"VM 00318    /    THREE SLOTS, FOUR WORLDS",14,GOOD,True)
    text(932,25,"Open accuracy (%)    ·    48,000 ticks of E",15,NOTE,True,"rm")
    text(28,65,"Can E be learned while keeping D?",25,INK,True)
    text(28,99,"Visual lookup uses 24 frames. Fixed D forces slot 2. D → E counts E answers given for D histories.",15,NOTE)
    names = ("A","D","E","A + D","D + E","Food","Fixed D","D → E","D reads","Writes")
    xs = (117,198,277,356,435,514,602,687,778,881)
    text(28,143,"Tick",14,INK,True)
    for x,s in zip(xs,names,strict=True):
        text(x,143,s,14,INK,True,"mm")
    count = 0
    for i,t in enumerate(I.SAVES):
        y = 172+26*i
        row = data.scores[t]
        v = visual(row)
        if t>=LATE:
            ok = qualifies(row,data.scores[0])
            count += ok
            p.box(20,y-12,940,y+12,PALE)
            p.box(20,y-10,24,y+10,GOOD if ok else BAD)
            text(76,y,"✓" if ok else "×",14,GOOD if ok else BAD,True,"mm")
        text(31,y,tick(t),14,INK,True)
        for x,k in zip(xs[:-2],("A","D","E","AD","DE","food","fixed","replacement"),strict=True):
            color = HUES[0] if k=="D" else HUES[1] if k=="E" else INK
            text(x,y,f"{v[k]:.2f}",15,color,k in ("D","E","DE"),"mm")
        reads = row[0]["Key"]["choice"]["D"][1]
        text(xs[-2],y,f"{reads}/896",14,INK,False,"mm")
        text(xs[-1],y,f"{(data.writes[:t]==1).sum():,}",15,INK,False,"mm")
    n = sum(t>=LATE for t in I.SAVES)
    text(28,494,f"Late checks passed    {count}/{n}",17,GOOD if count==n else BAD,True)
    text(932,494,"Slot 2    ·    D reads at each test and cumulative updates",15,NOTE,True,"rm")
    text(28,529,"Each pair needs both answers right on conflicting letters at +7. Food uses +8. A cross marks a failed check.",15,NOTE)
    text(28,557,"Each shaded check needs ≥60% on both pairs, ≥80% on D and E, ≥45% food and at most two points",15,NOTE)
    text(28,580,"lost from the starting D scores for both visual lookup and forced slot 2.",15,NOTE)
    return p


def exposure(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00318    /    WRITING AND RETRIEVAL",14,GOOD,True)
    text(932,26,"One stream    ·    no resets or replay",15,NOTE,True,"rm")
    text(28,67,"Where did the new rule go?",25,INK,True)
    xs = (235,388,529,681,802,903)
    for x,s in zip(xs,("Proposals","Updates","Skipped","Longest","D reads","E reads"),strict=True):
        text(x,115,s,15,NOTE,True,"mm")
    base,extra = data.scores[I.LENGTH]
    for k,title in enumerate(("1    A","2    D","3    Discs")):
        y = 151+34*k
        text(28,y,"Slot "+title,16,SLOTS[k],True)
        read = base["Key"]["choice"]["D"][k],extra["Key"]["choice"][k]
        for x,value in zip(xs,(*data.counts[:,k],*read),strict=True):
            text(x,y,f"{value:,}",16,INK,k==1,"mm")
    text(28,259,"Longest counts consecutive proposals for one slot. Reads count final visual choices per 896 histories.",15,NOTE)
    p.box(28,284,932,285,P.GRID)
    text(28,315,"Final forecasts by selection method",19,INK,True)
    text(932,315,"Accuracy (%)",15,NOTE,True,"rm")
    xs = (215,323,433,551,668,786,894)
    for x,s in zip(xs,("A","D","E","D + E","D → E","A + D","Food"),strict=True):
        text(x,352,s,14,NOTE,True,"mm")
    labels = ("Visual key","Suffix","Slot 1","Slot 2","Slot 3")
    for i,(method,name) in enumerate(zip(METHODS,labels,strict=True)):
        y = 383+i*31
        if method=="Key":
            p.box(20,y-14,940,y+14,PALE)
        text(28,y,name,15,INK,True)
        key,other = base[method]["pct"],extra[method]
        values = [key["A"],key["D"],*(100*other[k]/CELLS for k in ("E","both","replacement")),
                  key["joint"],key["Discs"]]
        for x,value in zip(xs,values,strict=True):
            text(x,y,f"{value:.2f}",15,INK,i==0,"mm")
    text(28,545,"Suffix selects by prediction error on the last eight visible frames. Each slot row forces one predictor.",15,NOTE)
    text(28,574,"D → E is the percentage of D responses matching E’s target. No matched letter has the same target.",15,NOTE)
    return p


def scenes(data):
    yield forecast(data,0),4*FPS
    for first in (1,489):
        for t in range(first,first+64):
            yield event(data,t),1
    for t in I.SAVES[1:]:
        yield forecast(data,t),4*FPS if t==I.LENGTH else FPS*3//2
    yield forecast(data,I.LENGTH,age=0),3*FPS
    yield exposure(data),9*FPS
    yield trajectory(data),11*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart = Page(1800)
    for i,page in enumerate((trajectory(data),exposure(data),forecast(data,I.LENGTH))):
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
