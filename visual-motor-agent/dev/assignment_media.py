"""Tasks 00295–296, 00300. Show who learned each episode and what each copy still predicts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, ROWS, SAMPLES, choose
from assignment_train import ARMS, CAPACITY, MARGINS, SAVES, VISITS, copies
import cross_data
import cross_discs
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
import readme_images as P
from suffix_media import COLORS as PAIR_COLORS, WORLDS, panel


LABELS = {"A":"A shift","D":"D substitution","Discs":"Discs"}
COLORS = (*PAIR_COLORS,"#a65b00")
RULER = {"Single":TIE,"Random":"#b56a0c","Error":GOOD,"Three":"#225397",
         "Ten":"#b56a0c","Quarter":GOOD,"Half":"#af3859",
         "RandomThree":"#b56a0c","Informed":"#6e42aa"}
METRICS = (("A","A +7"),("D","D +7"),("joint","Joint +7"),("Discs","Food +8"),("poison","Poison +8"))
BOUNDS = np.r_[0,np.cumsum([n for _,_,n in VISITS])]
ENDS = 500*BOUNDS[1:]


def boards():
    """Preselected histories and targets. Labels are for the viewer only."""
    cases = {}
    for world in ("A","D"):
        sample = cross_data.exam(world)
        for age in (0,3):
            past = cross_data.render(sample["history"][age,0,-1])
            future = cross_data.render(sample["future"][age,0])
            cases[world,age] = past,future
    for age in (0,3):
        np.testing.assert_array_equal(cases["A",age][0],cases["D",age][0])
    exam,e,s = cross_discs._recording(cross_discs.OPEN[0])
    clip = exam.frames[e[0],s[0]:s[0]+9]
    cases["Discs",0] = clip[0],clip[1:]
    return cases


def example(folder,tick,n):
    """Check the featured arm's saved choices against the observed losses."""
    result = {}
    with np.load(folder/f"test_{tick}.npz") as f:
        for world in WORLDS:
            losses = f[world+"_loss"]
            chosen = f[world+"_choice"]
            pixels = f[world+"_sample"]
            if (pixels.shape != (n,len(SAMPLES[world]),8,64,64) or pixels.dtype != np.uint8
                    or losses.shape != (n,ROWS[world],2)):
                raise ValueError("Invalid candidate forecasts")
            np.testing.assert_array_equal(chosen,choose(losses),strict=True)
            for age in ((0,3) if world!="Discs" else (0,)):
                index = age*128
                row = SAMPLES[world].index(index)
                result[world,age] = pixels[:,row],int(chosen[index])
    return result


def read(out,capacity=False,margins=False,previous=None):
    if margins:
        if capacity or previous is None:
            raise ValueError("Margins require --previous and exclude --capacity")
        arms,main = ("Three",*MARGINS),"Quarter"
    else:
        arms,main = (CAPACITY,"Three") if capacity else (ARMS,"Error")
    scores = {name:[] for name in (*arms,"Informed")}
    chosen = {}
    for arm in arms:
        folder = previous/arm if margins and arm=="Three" else out/arm
        with np.load(folder/"training.npz") as f:
            a = f["chosen"]
        if a.shape != (BOUNDS[-1],) or a.dtype != np.uint8 or (a>=copies(arm)).any():
            raise ValueError("Invalid training assignments")
        chosen[arm] = a
        for tick in SAVES:
            summary = json.loads((folder/f"test_{tick}.json").read_text())
            scores[arm].append(summary["Auto"]["pct"])
            if arm==main:
                scores["Informed"].append(summary["Informed"]["pct"])
    for readings in scores.values():
        if not all(0 <= row[k] <= 100 for row in readings for k,_ in METRICS):
            raise ValueError("Invalid percentages")
    clips = [example(out/main,tick,copies(main)) for tick in SAVES]
    return SimpleNamespace(arms=arms,main=main,chosen=chosen,scores=scores,clips=clips,truth=boards())


def third_status(chosen):
    """One-based episode within the visit. Only pass completed episodes."""
    start = np.flatnonzero(chosen==2)
    if not len(start):
        return "Third copy has no updates"
    index = start[0]
    visit = np.searchsorted(BOUNDS[1:],index,side="right")
    local = index-BOUNDS[visit]+1
    world = VISITS[visit][0]
    return f"Third started · visit {visit+1} · {world} · episode {local}"


def assignment_bar(p,chosen,x,y,width,height,*,until=None):
    """Stack groups of 12 adjacent episodes. Hide future training when animating."""
    until = len(chosen) if until is None else until
    p.box(x,y,x+width,y+height,PALE)
    for a in range(0,until,12):
        b = min(a+12,until)
        left,right = x+width*a/len(chosen),x+width*b/len(chosen)
        top = y
        for k,count in enumerate(np.bincount(chosen[a:b])):
            if count:
                bottom = top+height*count/(b-a)
                p.box(left,top,right,bottom,COLORS[k])
                top = bottom


def assignments(p,d):
    margins = d.main=="Quarter"
    p.text(28,33,"Which copy received each episode?",24,INK,True)
    for i,name in enumerate(FORCED[:copies(d.main)]):
        x = 610+113*i
        p.box(x,25,x+15,40,COLORS[i])
        p.text(x+22,33,name,14,NOTE,True)
    p.text(28,75,("12 episodes per bar. Each episode has 500 ticks and 469 updates." if margins else
                  "12 episodes per bar. Each has 500 ticks and 469 updates."),15,NOTE)
    if d.main=="Three":
        p.text(932,75,third_status(d.chosen[d.main]),15,COLORS[2],True,"rm")
    if margins:
        p.text(932,75,"Primary comparison   ·   Quarter vs Three",15,GOOD,True,"rm")
    x0 = 158 if copies(d.main)==3 else 116
    width = 932-x0
    for j,(world,_,_) in enumerate(VISITS):
        left,right = x0+width*BOUNDS[j:j+2]/BOUNDS[-1]
        p.text((left+right)/2,112,f"{world} · {ENDS[j]//1000}k",13,NOTE,True,"mm")
    pitch,height = (31,23) if margins else (40,28)
    for j,arm in enumerate(d.arms):
        y = 132+pitch*j
        title = f"{arm}  {MARGINS.get(arm,0):.0%}" if margins else arm
        p.text(28,y+height/2,title,15,INK,True)
        assignment_bar(p,d.chosen[arm],x0,y,width,height)
        for pos in BOUNDS[1:-1]:
            x = x0+width*pos/BOUNDS[-1]
            p.box(x-1,y,x+1,y+height,P.SURFACE)
    caption = ("Fit to frames 17–24 picks the learner in Error (2 copies) and Three (3). RandomThree draws uniformly."
               if d.main=="Three" else
               "Single trains one copy. Random flips a coin. Error trains the copy with lower error on frames 17–24.")
    if margins:
        caption = "Three picks the lowest error. To switch learners, a challenger must cut the current learner’s error by more than the margin."
    p.text(28,273,caption,14,NOTE)


def curves(p,d,top=0):
    """Equal spacing between readings makes the first 500 ticks visible."""
    text = p.text
    text(28,top+33,"What skills remain?",24,INK,True)
    for j,name in enumerate(d.scores):
        x = 340+j*(122 if d.main=="Quarter" else 150)
        p.box(x,top+25,x+15,top+40,RULER[name])
        text(x+23,top+33,name,14,NOTE,True)
    text(28,top+76,"Readings are evenly spaced. The first point after a switch is 500 ticks later. Dotted lines mark the targets.",15,NOTE)
    x = np.linspace(110,930,len(SAVES))
    marks = np.searchsorted(SAVES,np.r_[0,ENDS])
    for j,(a,b) in enumerate(zip(marks[:-1],marks[1:],strict=True)):
        text((x[a]+x[b])/2,top+114,LABELS[VISITS[j][0]],15,INK,True,"mm")
    for j,(metric,name,goal) in enumerate((("joint","Joint +7",60),("D","D +7",80),("Discs","Food +8",45))):
        y = top+245+135*j
        for v in (0,50,100):
            yy = y-v*1.06
            p.box(x[0],yy,x[-1],yy+.5,P.GRID)
            text(99,yy,f"{v}%",12,NOTE,False,"rm")
        for u in x[marks]:
            p.box(u-.5,y-106,u+.5,y,P.GRID)
        for u in np.arange(110,930,8):
            p.box(u,y-goal*1.06,u+4,y-goal*1.06+.7,NOTE)
        text(20,y-72,name,15,INK,True)
        # Draw the diagnostic reference wider, then the featured arm last.
        for arm in ("Informed",*(a for a in d.arms if a!=d.main),d.main):
            series = [(round(2*u),round(2*(y-1.06*r[metric]))) for r,u in zip(d.scores[arm],x,strict=True)]
            p.draw.line(series,RULER[arm],10 if arm=="Informed" else 4,joint="curve")
            for u,v in series:
                r = 6 if arm=="Informed" else 4
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=RULER[arm])
    for i,t in zip(marks,[0,*ENDS],strict=True):
        text(x[i],top+543,f"{t//1000}k" if t else "0",13,NOTE,True,"rm" if i==marks[-1] else "mm")
    text(28,top+578,f"Ticks at visit ends. Informed uses test answers to pick one copy per world from the {d.main} run.",14,NOTE)


def endpoints(d,arm):
    rows = [d.scores[arm][SAVES.index(t)] for t in ENDS]
    passed = sum(r["joint"]>=60 and r["D"]>=80 and r["Discs"]>=45 for r in rows)
    return passed,np.mean([r["joint"] for r in rows])


def table(p,d,top=0):
    text = p.text
    text(28,top+34,"Accuracy at the end of each visit",24,INK,True)
    text(28,top+74,"Episodes count assignments in copy order. Each test history gets a fresh choice from its first 24 frames.",15,NOTE)
    columns = (465,565,665,765,874)
    for title,x in (("Visit",28),("Policy",157),("Episodes",339)):
        text(x,top+116,title,14,NOTE,True,"mm" if x==339 else "lm")
    for (_,title),x in zip(METRICS,columns,strict=True):
        text(x,top+116,title,14,NOTE,True,"mm")
    for j,(world,_,_) in enumerate(VISITS):
        i = SAVES.index(ENDS[j])
        base = top+152+j*94
        if j%2==0:
            p.box(22,base-15,938,base+75,PALE)
        text(28,base+12,LABELS[world],14,INK,True)
        text(28,base+42,f"{ENDS[j]//1000}k ticks",14,NOTE)
        for k,arm in enumerate(d.arms):
            y = base+k*(21 if d.main=="Quarter" else 29)
            chosen = d.chosen[arm][BOUNDS[j]:BOUNDS[j+1]]
            allocation = " / ".join(map(str,np.bincount(chosen,minlength=copies(arm))))
            text(157,y,arm,14,RULER[arm],True)
            text(339,y,allocation,14,INK,False,"mm")
            for (metric,_),x in zip(METRICS,columns,strict=True):
                value = d.scores[arm][i][metric]
                text(x,y,f"{value:.2f}%",14,INK,arm==d.main,"mm")
    text(28,top+526,"Joint requires both answers on each of 13,349 A/D conflicts. Discs count centers within two pixels.",14,NOTE)
    if d.main=="Quarter":
        passed,joint = endpoints(d,d.main)
        gap = joint-endpoints(d,"Three")[1]
        text(28,top+553,"Each visit end needs ≥ 60% joint, 80% D and 45% food. Mean joint must beat Three by ≥ 10 points.",14,INK,True)
        text(28,top+580,f"Quarter met all three targets at {passed} of 4 visit ends. Mean joint difference vs Three was {gap:+.2f} points.",14,GOOD,True)
    elif d.main=="Three":
        text(28,top+553,"Each visit end needs ≥ 60% joint, 80% D and 45% food. Mean joint must beat RandomThree by 10 points.",14,INK,True)
        text(28,top+580,"Against Error, Three must rescue a failed visit end or add 10 points to mean joint.",14,INK,True)
    else:
        text(28,top+569,"Joint ≥ 60%, D ≥ 80%, food ≥ 45% every visit end. Mean joint must beat both controls by 10 points.",15,INK,True)


def chart(path,d):
    p = Page(1500)
    assignments(p,d)
    curves(p,d,300)
    table(p,d,900)
    for y in (295,895):
        p.box(28,y,932,y+1,P.GRID)
    image = p.image.resize((960,1500),Image.Resampling.LANCZOS)
    for colors in (224,160,96,64):
        image.quantize(colors,dither=Image.Dither.NONE).save(path,optimize=True)
        if path.stat().st_size < 200000:
            return
    raise ValueError("Oversized chart")


def snapshot(d,i,age=0,step=None):
    """Advance training in saved steps, or play all eight future frames at one step."""
    p = Page()
    text = p.text
    tick = SAVES[i]
    visit = np.searchsorted(ENDS,tick)
    world = VISITS[visit][0]
    latest = tick//500
    assignments = d.chosen[d.main]
    n = copies(d.main)
    counts = np.bincount(assignments[BOUNDS[visit]:latest],minlength=n)
    heading = "VM 00281   /   THREE" if n==3 else "VM 00280   /   ERROR PAIR"
    label = f"{heading}    ·    READING {i+1} OF {len(SAVES)}"
    if d.main=="Quarter":
        label = f"VM 00285   /   QUARTER 25%    ·    {i+1} / {len(SAVES)}"
    text(28,26,label,13,GOOD,True)
    if n==3:
        text(540,26,third_status(assignments[:latest]),13,COLORS[2],True,"mm")
    text(932,26,f"{tick:,} training ticks",16,INK,True,"rm")
    initial = "Three identical copies" if n==3 else "Two identical copies"
    title = f"Visit {visit+1}   /   {LABELS[world]}" if tick else initial
    text(28,62,title,24,INK,True)
    text(420,63,"Episodes this visit",14,NOTE,True)
    for j,value in enumerate(counts):
        text(932-(n-j-1)*125,63,f"{FORCED[j]}  {value}",16,COLORS[j],True,"rm")
    assignment_bar(p,assignments,28,89,904,16,until=latest)
    for pos in BOUNDS[1:-1]:
        x = 28+904*pos/BOUNDS[-1]
        p.box(x-1,88,x+1,106,P.SURFACE)

    columns = np.linspace(135 if n==3 else 163,873,n+4)
    for j,name in enumerate(("Last input",*FORCED[:n],"Selected","True future","All histories")):
        color = COLORS[j-1] if 1<=j<=n else INK
        text(columns[j],132,name,15,color,True,"mm")
    for j,w in enumerate(WORLDS):
        key = w,0 if w=="Discs" else age
        last,actual = d.truth[key]
        candidates,winner = d.clips[i][key]
        horizon = 8 if w=="Discs" else 7
        t = (step if step is not None else horizon)-1
        y = 156+j*110
        text(28,y+28,w,19,INK,True)
        text(28,y+60,f"+{t+1}",18,NOTE,True)
        for k,image in enumerate((last,*candidates[:,t],candidates[winner,t],actual[t])):
            border = COLORS[winner] if k in (1+winner,n+1) else None
            panel(p,columns[k],y,92,image,border)
        metric = "Food" if w=="Discs" else w
        text(873,y+28,f"{metric} +{horizon}",15,NOTE,True,"mm")
        text(873,y+60,f"{d.scores[d.main][i][w]:.2f}%",18,INK,True,"mm")
    text(28,495,f"First board, {age} ticks since change. First Discs clip. Borders mark best fit to frames 17–24. Ties favor earlier copies.",15,NOTE)
    p.box(28,517,932,518,P.GRID)
    text(28,549,"Joint +7",19,INK,True)
    text(28,575,"All conflicts",14,NOTE)
    for j,name in enumerate(d.scores):
        x = 198+j*160 if d.main=="Quarter" else 243+j*191
        text(x,544,name if name!="Informed" else "Informed (answers)",15,RULER[name],True,"mm")
        text(x,573,f"{d.scores[name][i]['joint']:.2f}%",17,INK,True,"mm")
    return p


def margin_comparison(p,d):
    """Show all writer assignments only after the last episode."""
    assignments(p,d)
    p.box(28,295,932,296,P.GRID)
    p.text(28,328,"How often did the learner change?",22,INK,True)
    p.text(28,365,"All four runs used three copies. At test time the copy with the lowest error on observed frames predicts.",15,NOTE)
    for x,label in ((310,"Learner changes"),(516,"Visit ends passed"),(697,"Mean joint"),(850,"vs Three")):
        p.text(x,410,label,15,NOTE,True,"mm")
    for j,arm in enumerate(d.arms):
        y = 446+32*j
        changes = np.count_nonzero(np.diff(d.chosen[arm]))
        passed,joint = endpoints(d,arm)
        gap = joint-endpoints(d,"Three")[1]
        p.text(28,y,arm,16,RULER[arm],True)
        values = (f"{changes:,}",f"{passed} / 4",f"{joint:.2f}%","—" if arm=="Three" else f"{gap:+.2f} pp")
        for x,value in zip((310,516,697,850),values,strict=True):
            p.text(x,y,value,16,INK,arm==d.main,"mm")
    p.text(28,580,"Mean joint uses the four visit ends. The difference from Three is in percentage points.",14,NOTE)


def scenes(d):
    for i,tick in enumerate(SAVES):
        if tick in ENDS:
            for step in range(1,9):
                yield snapshot(d,i,step=step),3
        yield snapshot(d,i),30 if not tick else 22 if tick in ENDS else 10
    yield snapshot(d,len(SAVES)-1,age=3),44
    panels = (margin_comparison,curves,table) if d.main=="Quarter" else (curves,table)
    for draw in panels:
        p = Page()
        draw(p,d)
        yield p,8*FPS


def render(out,capacity=False,margins=False,previous=None):
    d = read(out,capacity,margins,previous)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(out/"images"/"accuracy.png",d)
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=FPS,codec="libx264",
                                       quality=None,output_params=["-crf","13","-preset","veryfast","-threads","2"])
    video.send(None)
    try:
        for p,hold in scenes(d):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capacity",action="store_true",help="Show Three and its controls for task 00296.")
    mode.add_argument("--margins",action="store_true",help="Compare training margins to Three in task 00300.")
    parser.add_argument("--previous",type=Path,help="Path to the vm-00281 results for --margins.")
    render(**vars(parser.parse_args()))
