"""Task 00308. Compare a visual writer and one checked by prediction error."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON, ROWS
from assignment_media import boards, example
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from suffix_media import panel
from surprise_train import ARMS, ENDS, PLAN, SAVES, VISITS


COLORS = {"Near":"#9b436f","Surprise":GOOD}
BEFORE = ENDS[0]
AFTER = BEFORE+500
REQUIRED = tuple(t for t in SAVES if t>=BEFORE+24000)


def inspect(folder):
    with np.load(folder/"training.npz") as f:
        chosen,scores = f["chosen"],f["scores"]
    with np.load(folder/"selection.npz") as f:
        near,alarm = f["near"],f["alarm"]
        routes = {w:f[w+"_route"] for w in ROWS}
        counts = [np.bincount(chosen[:t//500],minlength=3) for t in SAVES]
        np.testing.assert_array_equal(counts,f["counts"])
        means = f["means"]
    if (chosen.shape!=(len(PLAN),) or near.shape!=chosen.shape or alarm.dtype!=bool
            or alarm.shape!=chosen.shape or (chosen!=near)[~alarm].any()):
        raise ValueError("Invalid writer decisions")
    return SimpleNamespace(chosen=chosen,near=near,alarm=alarm,counts=counts,
                           means=means,scores=scores,routes=routes)


def first_d(run):
    """All observations used to explain the alarm precede the first D update."""
    i,j = SAVES.index(BEFORE),BEFORE//500
    candidate = int(run.near[j])
    count = int(run.counts[i][candidate])
    mean = float(run.means[i,candidate])
    error = float(run.scores[j,candidate].sum())
    return SimpleNamespace(candidate=candidate,count=count,error=error,mean=mean,
                           ratio=error/mean if mean>0 else None,
                           alarm=bool(run.alarm[j]),chosen=int(run.chosen[j]))


def read(out):
    runs,images,scores = {},{},{}
    for arm in ARMS:
        folder = out/arm
        run = runs[arm] = inspect(folder)
        for i,t in enumerate(SAVES):
            result = json.loads((folder/f"test_{t}.json").read_text())
            scores[arm,t] = {m:result[m]["pct"] for m in ("Auto","Key")}
            clips = example(folder,t,3)
            for w,n in ROWS.items():
                route = run.routes[w][i]
                if route.shape!=(n,) or route.dtype!=np.uint8 or route.max()>=3:
                    raise ValueError("Invalid visual lookup")
                np.testing.assert_array_equal(np.bincount(route,minlength=3),result["Key"]["choice"][w])
                frames,selected = clips[w,0 if w=="Discs" else 3]
                images[arm,t,w] = frames[selected,HORIZON[w]-1].copy(),selected
    return SimpleNamespace(runs=runs,images=images,scores=scores,truth=boards())


def arrival(data):
    p = Page()
    text = p.text
    w,number = PLAN[BEFORE//500]
    text(28,25,"VM 00293    /    FIRST D EPISODE",13,GOOD,True)
    text(932,25,f"{BEFORE:,} → {AFTER:,} ticks   ·   469 updates",15,NOTE,True,"rm")
    text(28,67,"Can prediction error change who learns D?",24,INK,True)
    for i,frame in enumerate(cross_data.render(cross_data.episode(w,number)[3:24:4])):
        panel(p,104+150*i,108,98,frame)
        text(104+150*i,224,f"Frame {4*(i+1)}",14,NOTE,False,"mm")
    text(28,266,"Each proposed copy predicted frames 17–24 from frames 1–16. Compare its error with its own prior mean.",15,NOTE)
    columns = (218,333,450,565,680,793,901)
    for x,title in zip(columns,("Proposed","Prior writes","Error","Mean","Ratio","Alarm","Writer")):
        text(x,307,title,14,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        row = first_d(data.runs[arm])
        y = 343+38*j
        text(28,y,arm,16,COLORS[arm],True)
        values = (f"#{row.candidate+1}",str(row.count),f"{row.error:.4f}",f"{row.mean:.4f}",
                  f"{row.ratio:.2f}×" if row.ratio is not None else "—",
                  ("Yes" if row.alarm else "No") if arm=="Surprise" else "Off",f"#{row.chosen+1}")
        for k,(x,value) in enumerate(zip(columns,values)):
            text(x,y,value,16,COLORS[arm] if k==6 else INK,k in (4,6),"mm")
    p.box(28,411,932,412,P.GRID)
    text(28,446,"Near follows visual similarity. Surprise checks for error above 3× the mean after 32 prior writes.",15,NOTE)
    text(28,477,"An alarm can redirect learning to another familiar copy with lower error or to an unused copy.",15,NOTE)
    text(28,540,"Joint accuracy before → after",16,INK,True)
    for j,arm in enumerate(ARMS):
        a,b = [data.scores[arm,t]["Auto"]["joint"] for t in (BEFORE,AFTER)]
        text(495+j*299,540,f"{arm}    {a:.2f}% → {b:.2f}%",16,COLORS[arm],True,"mm")
    text(28,578,"Both policies use the same test rule. Choose the lowest prediction error among all three copies per history.",14,NOTE)
    return p


def snapshot(data,t):
    p = Page()
    text = p.text
    v = int(np.searchsorted(ENDS,t))
    text(28,26,"VM 00293    /    OPEN FORECASTS",13,GOOD,True)
    text(932,26,f"{t:,} ticks",17,INK,True,"rm")
    heading = f"Visit {v+1}   /   {VISITS[v][0]} training" if t else "Three identical copies"
    special = {BEFORE:"Before D arrives",AFTER:"After one D episode",ENDS[-2]+500:"D returns"}
    text(28,65,special.get(t,heading),23,INK,True)
    if t:
        text(434,65,"Last writer",15,NOTE,True)
        for j,arm in enumerate(ARMS):
            text(731+j*201,65,f"{arm}   #{data.runs[arm].chosen[t//500-1]+1}",16,COLORS[arm],True,"rm")
    for x,title in zip((154,293,432,571,732,878),("Last input","Near","Surprise","Truth","Near","Surprise")):
        text(x,112,title,16,COLORS.get(title,INK),True,"mm")
    for j,w in enumerate(ROWS):
        y = 139+j*118
        now,truth = data.truth[w,0 if w=="Discs" else 3]
        panel(p,154,y,94,now)
        panel(p,571,y,94,truth[HORIZON[w]-1])
        text(28,y+27,w,17,INK,True)
        text(28,y+59,f"+{HORIZON[w]}",16,NOTE,True)
        for k,arm in enumerate(ARMS):
            frame,selected = data.images[arm,t,w]
            panel(p,293+139*k,y,94,frame,COLORS[arm])
            x = 732+146*k
            text(x,y+12,f"Copy {selected+1}",15,NOTE,True,"mm")
            text(x,y+44,"Food" if w=="Discs" else w,15,NOTE,True,"mm")
            text(x,y+75,f'{data.scores[arm,t]["Auto"][w]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,494,"Copy numbers identify these examples. Accuracy covers all test histories. Both runs select by prediction error.",14,NOTE)
    p.box(28,514,932,515,P.GRID)
    text(28,543,"Joint accuracy",18,INK,True)
    for j,arm in enumerate(ARMS):
        text(732+146*j,543,f'{data.scores[arm,t]["Auto"]["joint"]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,578,"First board, three ticks since change. First Discs history. All histories have 24 input frames.",15,NOTE)
    return p


def curves(data):
    p = Page()
    text = p.text
    text(28,35,"How long do both rules stay accurate?",24,INK,True)
    for j,arm in enumerate(ARMS):
        x = 665+j*131
        p.box(x,27,x+15,42,COLORS[arm])
        text(x+23,35,arm,16,COLORS[arm],True)
    text(28,80,"Equal spacing per reading. Shading marks the first D episode. Dashes mark targets for the main test.",15,NOTE)
    xs = np.linspace(166,927,len(SAVES))
    marks = [SAVES.index(t) for t in (0,*ENDS)]
    for i,(a,b) in enumerate(zip(marks,marks[1:])):
        text((xs[a]+xs[b])/2,114,VISITS[i][0],15,INK,True,"mm")
    rows = (("Auto","joint","Joint",60),("Auto","D","D",80),("Auto","Discs","Food",45),
            ("Key","joint","Visual joint",None))
    for i,(selector,metric,label,goal) in enumerate(rows):
        y = 210+100*i
        p.box(xs[SAVES.index(BEFORE)]-7,y-80,xs[SAVES.index(AFTER)]+7,y,"#fce7cf")
        for value in (0,100):
            v = y-value*.8
            text(153,v,f"{value}%",12,NOTE,False,"rm")
            p.box(xs[0],v,xs[-1],v+.5,P.GRID)
        for x in xs[marks]:
            p.box(x,y-80,x+.6,y,P.GRID)
        if goal is not None:
            for x in np.arange(xs[0],xs[-1],8):
                p.box(x,y-goal*.8,x+4,y-goal*.8+.6,NOTE)
        text(23,y-40,label,15,INK,True)
        for j,arm in enumerate(ARMS):
            points = [(round(2*x),round(2*y-1.6*data.scores[arm,t][selector][metric])) for x,t in zip(xs,SAVES)]
            p.draw.line(points,COLORS[arm],8 if not j else 4,joint="curve")
            for u,v in points:
                r = 6 if not j else 4
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=COLORS[arm])
    for x,t in zip(xs[marks],(0,*ENDS)):
        text(x,536,f"{t//1000}k" if t else "0",13,NOTE,True,"mm")
    text(28,575,"The first three scores select by prediction error. Visual joint uses similarity alone on the same weights.",15,NOTE)
    return p


def assignment_counts(run,start,end):
    """An alarm may fire even when there is no eligible alternate writer."""
    section = slice(start//500,end//500)
    chosen = run.chosen[section]
    counts = np.bincount(chosen,minlength=3)
    alarms = int(run.alarm[section].sum())
    changes = int((run.near[section]!=chosen).sum())
    return counts,alarms,changes


def passes(row):
    return row["joint"]>=60 and row["D"]>=80 and row["Discs"]>=45


def table(data):
    p = Page()
    text = p.text
    text(28,32,"Who received each visit’s updates?",24,INK,True)
    text(28,72,"Writes count episodes per copy. Alarms and redirects are separate. An alarm can leave the writer unchanged.",14,NOTE)
    cols = (233,358,460,544,629,715,801,892)
    text(28,111,"Visit end",14,NOTE,True)
    for x,title in zip(cols,("Writes 1/2/3","Alarm / sent","A","D","Joint","Food","Poison","Visual J")):
        text(x,111,title,14,NOTE,True,"mm")
    for i,t in enumerate(ENDS):
        y = 148+65*i
        if i%2==0:
            p.box(22,y-16,938,y+43,PALE)
        text(28,y,VISITS[i][0],14,INK,True)
        text(28,y+27,f"{t//1000}k",14,NOTE)
        for j,arm in enumerate(ARMS):
            a,alarms,changed = assignment_counts(data.runs[arm],ENDS[i-1] if i else 0,t)
            text(87,y+27*j,arm,14,COLORS[arm],True)
            text(cols[0],y+27*j," / ".join(map(str,a)),14,INK,False,"mm")
            text(cols[1],y+27*j,f"{alarms} / {changed}" if arm=="Surprise" else "—",14,INK,False,"mm")
            row = data.scores[arm,t]
            values = [row["Auto"][m] for m in ("A","D","joint","Discs","poison")]+[row["Key"]["joint"]]
            for k,(x,value) in enumerate(zip(cols[2:],values)):
                text(x,y+j*27,f"{value:.2f}%",14,INK,k==2,"mm")
    text(28,478,"Joint requires both answers on +7 conflicts. Visual J uses visual lookup. Food and poison use +8.",15,NOTE)
    means = []
    for j,arm in enumerate(ARMS):
        passed = sum(passes(data.scores[arm,t]["Auto"]) for t in REQUIRED)
        mean = np.mean([data.scores[arm,t]["Auto"]["joint"] for t in ENDS[1:]])
        means.append(mean)
        text(28+464*j,515,f"{arm}   {passed}/{len(REQUIRED)} passed   {mean:.2f}% mean joint",16,COLORS[arm],True)
    text(28,548,"From 264k each reading needs ≥60% joint, ≥80% D and ≥45% food. The mean uses the final four visit ends.",14,NOTE)
    text(28,578,f"Surprise minus Near on mean joint    {means[1]-means[0]:+.2f} points    ·    Target +10 points",15,INK,True)
    return p


def scenes(data):
    yield arrival(data),8*FPS
    for t in SAVES:
        extra = 24 if t in (BEFORE,AFTER) else 7 if t in ENDS else 0
        yield snapshot(data,t),7+extra
    yield curves(data),9*FPS
    yield table(data),11*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,card in enumerate((arrival(data),curves(data),table(data))):
        p.image.paste(card.image,(0,1200*i))
        if i:
            p.box(28,600*i,932,600*i+1,P.GRID)
    path = out/"images"/"accuracy.png"
    p.image.resize((960,1800),Image.Resampling.LANCZOS).quantize(116,dither=Image.Dither.NONE).save(path,optimize=True)
    if path.stat().st_size>=200000:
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
    render(**vars(parser.parse_args()))
