"""Task 00318. Follow the seven A episodes whose writers differ, and the open scores."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import FORCED, HORIZON, ROWS
from assignment_media import ENDS, boards, example
from assignment_train import PLAN, VISITS
from consensus_inputs import ARMS
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from suffix_media import panel


COLORS = {"Single":"#9b405b","Seven":GOOD}
RESUME = int(ENDS[2]+500)
GOALS = {"joint":60,"D":80,"Discs":45}


def decisions(out,cal):
    threshold = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    with np.load(out/"votes.npz") as f:
        saves = tuple(map(int,f["saves"]))
        choices = f["chosen"]
        errors = f["loss"].sum(-1)
        votes = errors>threshold
        np.testing.assert_array_equal(votes,f["votes"])
        np.testing.assert_array_equal(np.stack((votes[:,0],votes.sum(1)>=4)),f["flags"])
        diff = np.flatnonzero(choices[0]!=choices[1])
        np.testing.assert_array_equal(diff,f["different"])
        for k,arm in enumerate(ARMS):
            np.testing.assert_array_equal(choices[k],f[arm+"_chosen"])
    # The episode labels and writer references on the cards describe these observations.
    if len(diff)!=7 or any(PLAN[i][0]!="A" for i in diff):
        raise ValueError("Expected seven A disagreements")
    np.testing.assert_array_equal(choices[:,diff],np.repeat([[0],[2]],7,axis=1))
    if not votes[diff,0].all() or votes[diff,1:].any():
        raise ValueError("Unexpected vote pattern")
    pairs = [(int(500*i),int(500*(i+1))) for i in diff]
    if any(saves[saves.index(a)+1]!=b for a,b in pairs):
        raise ValueError("Missing adjacent reading")
    return SimpleNamespace(threshold=threshold,errors=errors,saves=saves,choices=choices,pairs=pairs)


def read(out,cal):
    data = decisions(out,cal)
    data.truth = boards()
    data.scores,data.images = {},{}
    for arm in ARMS:
        folder = out/arm
        for tick in data.saves:
            row = json.loads((folder/f"test_{tick}.json").read_text())
            data.scores[arm,tick] = {k:row[k]["pct"] for k in ("Auto","Key",*FORCED)}
            clips = example(folder,tick,3)
            for w in ROWS:
                frames,selected = clips[w,0 if w=="Discs" else 3]
                data.images[arm,tick,w] = frames[:,HORIZON[w]-1].copy(),selected
    return data


def assessment(data,arm):
    times = [t for t in data.saves if t>=24000]
    scores = [data.scores[arm,t]["Auto"] for t in times]
    passed = sum(all(row[k]>=limit for k,limit in GOALS.items()) for row in scores)
    lowest = {k:min(row[k] for row in scores) for k in GOALS}
    return SimpleNamespace(passed=passed,count=len(times),lowest=lowest)


def local(t):
    return (t-int(ENDS[1]))//500+1


def comparison(data,arm,times,metric):
    a,b = [data.scores[arm,t]["Auto"][metric] for t in times]
    return f"{a:.2f} → {b:.2f}"


def opening(data):
    p = Page()
    text = p.text
    tick = data.pairs[0][0]
    episode = tick//500
    text(28,26,"VM 00303    /    FROZEN PREDICTION CHECK",13,GOOD,True)
    text(932,26,f"First disagreement    ·    A episode {local(tick)}",15,NOTE,True,"rm")
    text(28,65,"Is this letter sequence unfamiliar?",24,INK,True)
    frames = cross_data.render(cross_data.episode(*PLAN[episode])[:38])
    for j,t in enumerate((4,11,18,25,32,38)):
        x = 105+j*150
        panel(p,x,98,98,frames[t-1])
        text(x,216,f"Frame {t}",14,NOTE,False,"mm")
    text(28,254,"Each vote compares an eight-frame forecast from the previous 24 images with the observed outcome.",15,NOTE)
    for j,err in enumerate(data.errors[episode]):
        x = 95+128*j
        text(x,297,f"Tick {32+j}",15,NOTE,True,"mm")
        color = COLORS["Single"] if err>data.threshold else GOOD
        p.box(x-58,317,x+58,373,PALE)
        text(x,345,f"{err:.5f}",18,color,True,"mm")
    text(28,409,f"Only the first error exceeds {data.threshold:.5f}. Consecutive windows share 31 frames.",15,INK,True)
    text(28,448,"Single uses the first vote and writes to slot 1. Seven needs four unfamiliar votes and writes to slot 3.",15,NOTE)
    text(28,485,"Both wait until tick 38 to learn. Each skips six updates and trains only the chosen slot 463 times.",15,NOTE)
    text(28,523,"All seven disagreements occur during A. Each gives one vote for unfamiliar and six for familiar.",15,INK,True)
    text(28,568,"Open forecasts use Auto. The slot that best predicted frames 17–24 from 1–16 forecasts the future.",15,INK,True)
    return p


def snapshot(data,t):
    p = Page()
    text = p.text
    visit = int(np.searchsorted(ENDS,t))
    label = f"Visit {visit+1}   /   {VISITS[visit][0]} training" if t else "Three identical slots"
    text(28,26,"VM 00303    /    OPEN FORECASTS WITH AUTO",13,GOOD,True)
    text(932,26,f"{t:,} ticks",17,INK,True,"rm")
    text(28,65,"First D episode back" if t==RESUME else label,23,INK,True)
    if t:
        text(447,65,"Last writer",15,NOTE,True)
        for j,arm in enumerate(ARMS):
            text(750+j*182,65,f"{arm}   #{data.choices[j,t//500-1]+1}",16,COLORS[arm],True,"rm")
    for x,name in zip((154,293,432,571,732,878),("Last input","Single","Seven","Truth","Single","Seven")):
        text(x,112,name,16,COLORS.get(name,INK),True,"mm")
    for j,w in enumerate(ROWS):
        y = 139+j*118
        now,truth = data.truth[w,0 if w=="Discs" else 3]
        panel(p,154,y,94,now)
        panel(p,571,y,94,truth[HORIZON[w]-1])
        text(28,y+27,w,17,INK,True)
        text(28,y+59,f"+{HORIZON[w]}",16,NOTE,True)
        for k,arm in enumerate(ARMS):
            frames,selected = data.images[arm,t,w]
            panel(p,293+139*k,y,94,frames[selected],COLORS[arm])
            x = 732+146*k
            text(x,y+12,f"Slot {selected+1}",15,NOTE,True,"mm")
            text(x,y+44,"Food" if w=="Discs" else w,15,NOTE,True,"mm")
            text(x,y+75,f'{data.scores[arm,t]["Auto"][w]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,494,"Slots identify these examples. Scores use all open histories. Auto may read from any of the three slots.",14,NOTE)
    p.box(28,514,932,515,P.GRID)
    text(28,543,"Joint accuracy",18,INK,True)
    for j,arm in enumerate(ARMS):
        text(732+146*j,543,f'{data.scores[arm,t]["Auto"]["joint"]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,578,"First board three ticks after a change. First Discs history. All forecasts use 24 observed frames.",15,NOTE)
    return p


def event(data,pair):
    p = Page()
    text = p.text
    a,b = pair
    ordinal = data.pairs.index(pair)+1
    text(28,26,f"VM 00303    /    DISAGREEMENT {ordinal} OF {len(data.pairs)}",13,GOOD,True)
    text(932,26,f"{a:,} → {b:,} ticks    ·    A episode {local(a)}",15,NOTE,True,"rm")
    text(28,64,"How does one A episode affect D?",23,INK,True)
    text(932,64,"Open D prediction    ·    First board, age 3, +7",15,NOTE,True,"rm")
    xs = (97,246,399,555,708,860)
    last,truth = data.truth["D",3]
    for x,name,img in ((xs[0],"Last input",last),(xs[-1],"Truth",truth[6])):
        text(x,110,name,15,INK,True,"mm")
        panel(p,x,139,110,img)
    for i,arm in enumerate(ARMS):
        for j,t in enumerate(pair):
            x = xs[1+2*i+j]
            frames,slot = data.images[arm,t,"D"]
            text(x,110,arm+(" after" if j else " before"),15,COLORS[arm],True,"mm")
            panel(p,x,139,110,frames[slot],COLORS[arm])
            text(x,277,f"Slot {slot+1}",15,NOTE,True,"mm")
    text(28,317,"Auto accuracy before and after training (%)",17,INK,True)
    cols = (252,440,629,826)
    for x,name in zip(cols,("Joint","D","A","Food")):
        text(x,356,name,15,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 392+38*j
        text(28,y,arm,16,COLORS[arm],True)
        for x,key in zip(cols,("joint","D","A","Discs")):
            text(x,y,comparison(data,arm,pair,key),15,INK,key in ("joint","D"),"mm")
    p.box(28,460,932,461,P.GRID)
    text(28,494,f"First vote error   {data.errors[a//500,0]:.5f}     ·     Cutoff   {data.threshold:.5f}     ·     One of seven votes for unfamiliar",15,INK,True)
    text(28,532,"Single trained slot 1, the original D writer. Seven trained slot 3, the usual A writer.",15,NOTE)
    text(28,570,"The example shows which slot predicted D. Accuracy uses every open history.",15,NOTE)
    return p


def events(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00303    /    SEVEN WRITER DISAGREEMENTS",13,GOOD,True)
    text(932,26,f"Unfamiliar when 24-to-8 error exceeds {data.threshold:.5f}",15,NOTE,True,"rm")
    text(28,64,"Do repeated A updates erode the first D skill?",23,INK,True)
    text(28,102,"Only the first forecast crossed the cutoff each time. Single wrote to slot 1 and Seven to slot 3.",15,NOTE)
    cols = (28,128,273,457,641,825)
    text(cols[0],146,"A visit",14,NOTE,True)
    text(cols[1],146,"End tick",14,NOTE,True,"mm")
    for j,key in enumerate(("joint","D")):
        for i,arm in enumerate(ARMS):
            text(cols[2+2*j+i],146,arm+"   "+key,15,COLORS[arm],True,"mm")
    for i,pair in enumerate(data.pairs):
        a,b = pair
        y = 186+37*i
        if not i%2:
            p.box(24,y-17,936,y+17,PALE)
        text(cols[0],y,f"#{local(a)}",15,INK,True)
        text(cols[1],y,f"{b:,}",14,NOTE,True,"mm")
        for j,key in enumerate(("joint","D")):
            for k,arm in enumerate(ARMS):
                text(cols[2+2*j+k],y,comparison(data,arm,pair,key),15,INK,False,"mm")
    text(28,450,"Each pair shows Auto accuracy (%) immediately before and after one 500-tick episode with 463 updates.",14,NOTE)
    text(28,485,"Joint through A",15,INK,True)
    for x,label in zip((315,480,650,835),("Before first","After first","After seventh","End of A")):
        text(x,485,label,14,NOTE,True,"mm")
    for j,arm in enumerate(ARMS):
        y = 524+35*j
        text(28,y,arm,16,COLORS[arm],True)
        for x,t in zip((315,480,650,835),(*data.pairs[0],data.pairs[-1][1],ENDS[2])):
            text(x,y,f'{data.scores[arm,t]["Auto"]["joint"]:.2f}%',16,COLORS[arm],True,"mm")
    return p


def curves(data):
    p = Page()
    text = p.text
    text(28,29,"VM 00303    /    AUTO ACCURACY",13,GOOD,True)
    text(932,29,f"All {len(data.saves)} readings    ·    Equal spacing    ·    Scale 0–100%",15,NOTE,True,"rm")
    text(28,65,"Acquisition, retention and return",22,INK,True)
    for j,arm in enumerate(ARMS):
        x = 683+139*j
        p.box(x,59,x+13,72,COLORS[arm])
        text(x+21,65,arm,16,COLORS[arm],True)
    xs = np.linspace(126,927,len(data.saves))
    cuts = [data.saves.index(t) for t in (0,*ENDS)]
    for (a,b),(world,_,_) in zip(zip(cuts,cuts[1:]),VISITS):
        text((xs[a]+xs[b])/2,100,world,14,INK,True,"mm")
    for i,(metric,goal) in enumerate(GOALS.items()):
        y = 176+73*i
        text(28,y-30,("Joint","D","Food")[i],16,INK,True)
        for a,b in data.pairs:
            p.box(xs[data.saves.index(a)]-3,y-61,xs[data.saves.index(b)]+3,y,"#fce7cf")
        for x in xs[cuts]:
            p.box(x,y-61,x+.6,y,P.GRID)
        for line in (y-61,y):
            p.box(xs[0],line,xs[-1],line+.6,P.GRID)
        for x in np.arange(xs[data.saves.index(24000)],xs[-1],8):
            p.box(x,y-.61*goal,x+4,y-.61*goal+.7,NOTE)
        for j,arm in enumerate(ARMS):
            points = [(round(2*x),round(2*y-1.22*data.scores[arm,t]["Auto"][metric])) for x,t in zip(xs,data.saves)]
            p.draw.line(points,COLORS[arm],8 if not j else 4,joint="curve")
            for u,v in points:
                r = 5 if not j else 3
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=COLORS[arm])
    for x,t in zip(xs[cuts],(0,*ENDS)):
        text(x,347,f"{t//1000}k",13,NOTE,True,"mm")
    text(28,377,"Shading brackets the seven disagreements. Dashes show the targets from 24k. Lines may overlap.",14,NOTE)
    text(28,413,"Separate diagnostics (%)",16,INK,True)
    cols = (371,538,705,866)
    for x,s in zip(cols,("Key joint","Slot 1 D","Slot 2 food","Slot 3 A")):
        text(x,413,s,15,NOTE,True,"mm")
    for i,t in enumerate(ENDS[2:]):
        for j,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            y = 448+61*i+28*j
            text(28,y,f"{VISITS[2+i][0]}   {t//1000}k",14,INK,True)
            text(173,y,arm,15,COLORS[arm],True)
            for x,reader,key in zip(cols,("Key",*FORCED),("joint","D","Discs","A")):
                text(x,y,f'{row[reader][key]:.2f}',15,INK,False,"mm")
    text(28,577,"Key selects an occupied slot by visual similarity. The other columns force a specific slot for all histories.",14,NOTE)
    return p


def summary(data):
    p = Page()
    text = p.text
    text(28,26,"VM 00303    /    PRIMARY RESULTS WITH AUTO",13,GOOD,True)
    text(932,26,"One previously seen order   ·   No replay",15,NOTE,True,"rm")
    text(28,64,"Does waiting for a majority protect both letter rules?",23,INK,True)
    for j,arm in enumerate(ARMS):
        text(355+387*j,104,arm,17,COLORS[arm],True,"mm")
        for i,s in enumerate(("A","D","Joint","Food")):
            text(213+95*i+387*j,135,s,14,NOTE,True,"mm")
    text(28,135,"Open scores (%)",14,NOTE,True)
    ticks = (24000,*ENDS[:3],RESUME,ENDS[3])
    labels = ("D   24k","End D   96k","Discs   336k","A   576k","D   576.5k","D   816k")
    for i,(t,label) in enumerate(zip(ticks,labels)):
        y = 167+29*i
        if not i%2:
            p.box(24,y-14,936,y+14,PALE)
        text(28,y,label,14,INK,True)
        for j,arm in enumerate(ARMS):
            row = data.scores[arm,t]["Auto"]
            for k,key in enumerate(("A","D","joint","Discs")):
                value = row[key]
                color = "#a04020" if value<GOALS.get(key,0) else INK
                text(213+95*k+387*j,y,f"{value:.2f}",15,color,key=="joint","mm")
    cols = (360,508,655,832)
    text(28,353,"From 24k",16,INK,True)
    for x,s in zip(cols,("Lowest joint","Lowest D","Lowest food","Readings passed")):
        text(x,353,s,15,NOTE,True,"mm")
    scores = [assessment(data,arm) for arm in ARMS]
    for j,(arm,row) in enumerate(zip(ARMS,scores)):
        y = 389+31*j
        text(28,y,arm,16,COLORS[arm],True)
        for x,key in zip(cols,GOALS):
            text(x,y,f"{row.lowest[key]:.2f}%",15,INK,True,"mm")
        text(cols[3],y,f"{row.passed}/{row.count}",15,INK,True,"mm")
    p.box(28,447,932,448,P.GRID)
    gain = scores[1].lowest["joint"]-scores[0].lowest["joint"]
    text(28,478,f"Seven minus Single on lowest joint    {gain:+.2f} points    ·    Target +5 points",17,INK,True)
    text(28,512,"Every reading needs ≥60% joint, ≥80% D and ≥45% food. Joint requires both answers on conflicting letters.",14,NOTE)
    text(28,545,"Auto selects by error on the last eight visible frames. Unused slots remain eligible to predict.",15,NOTE)
    text(28,576,"Seven uses 9,792 extra probe results. Both skip 9,792 updates relative to 469 per episode.",15,NOTE)
    return p


def scenes(data):
    yield opening(data),5*FPS
    pairs = dict(data.pairs)
    for t in data.saves:
        if t in pairs:
            yield event(data,(t,pairs[t])),3*FPS
        elif t not in pairs.values():
            yield snapshot(data,t),4+(7 if t in (0,24000,*ENDS,RESUME) else 0)
    yield curves(data),6*FPS
    yield summary(data),8*FPS


def render(out,cal):
    data = read(out,cal)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,page in enumerate((summary(data),events(data),curves(data))):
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
    parser.add_argument("--cal",type=Path,required=True)
    render(**vars(parser.parse_args()))
