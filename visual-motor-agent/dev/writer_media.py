"""Task 00306. Track a D predictor across one disputed A training episode."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

from assignment_eval import HORIZON, ROWS
from assignment_media import ENDS, boards, example
from assignment_train import PLAN, VISITS
import cross_data
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, Page
import readme_images as P
from suffix_media import panel
from writer_train import ARMS, COLLISION, SAVES


COLORS = {"Spread":"#a34033","Guard":GOOD}
BEFORE,AFTER = COLLISION
RESUME = int(ENDS[2]+500)
AGE = 3


def match_scores(sums,i):
    """Recover the single incoming key from sums on either side of the episode."""
    past = sums[i]
    key = (sums[i+1]-past).sum(axis=0)
    np.testing.assert_allclose(np.linalg.norm(key),1,atol=1e-10)
    return (past@key)/np.linalg.norm(past,axis=1)


def forecast(w,choice,clips):
    """The stored suffix decision is separate from the independent key selection."""
    age = 0 if w=="Discs" else AGE
    frames,_ = clips[w,age]
    return frames[:,HORIZON[w]-1],int(choice[age*128])


def read(out):
    images,scores,writers,similarity = {},{},{},{}
    for arm in ARMS:
        folder = out/arm
        with np.load(folder/"selection.npz") as s:
            ids = {w:s[w+"_route"] for w in ROWS}
            writers[arm] = s["chosen"]
            counts = [np.bincount(writers[arm][:t//500],minlength=3) for t in SAVES]
            np.testing.assert_array_equal(counts,s["counts"])
            similarity[arm] = match_scores(s["sums"],SAVES.index(BEFORE))
        for i,t in enumerate(SAVES):
            result = json.loads((folder/f"test_{t}.json").read_text())
            scores[arm,t] = {k:result[k]["pct"] for k in ("Key","Auto","First")}
            clips = example(folder,t,3)
            for w,n in ROWS.items():
                choice = ids[w][i]
                if choice.shape!=(n,) or choice.dtype!=np.uint8 or choice.max()>=3:
                    raise ValueError("Invalid key readout")
                np.testing.assert_array_equal(np.bincount(choice,minlength=3),result["Key"]["choice"][w])
                images[arm,t,w] = forecast(w,choice,clips)
    np.testing.assert_array_equal(np.flatnonzero(writers["Spread"]!=writers["Guard"]),[BEFORE//500])
    np.testing.assert_allclose(similarity["Spread"],similarity["Guard"])
    return SimpleNamespace(scores=scores,writers=writers,images=images,truth=boards(),match=similarity["Spread"])


def opening(data):
    p = Page()
    text = p.text
    w,number = PLAN[BEFORE//500]
    frames = cross_data.render(cross_data.episode(w,number)[3:24:4])
    text(28,28,"VM 00291    /    TRAINING INPUT",13,GOOD,True)
    text(932,28,"349,500 → 350,000 ticks    ·    A episode 28",15,NOTE,True,"rm")
    text(28,73,"Which predictor should learn from these images?",24,INK,True)
    text(28,113,"Use the first 24 frames to select one writer for 469 updates. These six frames end the six visual clips.",15,NOTE)
    for i,img in enumerate(frames):
        panel(p,104+150*i,149,111,img)
        text(104+150*i,285,f"Frame {4*(i+1)}",15,NOTE,True,"mm")
    text(28,336,"Cosine similarity",16,NOTE,True)
    for i,label in enumerate(("1   ·   D","2   ·   Discs","3   ·   A")):
        x = 348+i*227
        text(x,325,"Copy "+label,16,INK,True,"mm")
        text(x,355,f"{data.match[i]:.4f}",18,INK,True,"mm")
    p.box(28,391,932,392,P.GRID)
    text(28,433,"Spread",18,COLORS["Spread"],True)
    text(160,433,"The highest match gets the episode.",17,INK)
    text(28,480,"Guard",18,COLORS["Guard"],True)
    text(160,480,"Keep the previous writer if another occupied copy leads by ≤0.05.",17,INK)
    for j,arm in enumerate(ARMS):
        text(932,433+47*j,f"Copy {data.writers[arm][BEFORE//500]+1}",17,COLORS[arm],True,"rm")
    text(28,543,"This is the only assignment that differs across 1,632 episodes. The margin was chosen after seeing this case.",15,NOTE)
    text(28,575,"World names describe the data here. The selector sees the images and knows when each episode begins.",15,NOTE)
    return p


def snapshot(data,t):
    """Show the Key prediction, including unused copies when selected."""
    p = Page()
    text = p.text
    visit = int(np.searchsorted(ENDS,t))
    label = "Three identical copies" if not t else f"Visit {visit+1}    /    {VISITS[visit][0]} training"
    special = {BEFORE:"Before A episode 28",AFTER:"After A episode 28",RESUME:"First D episode back"}
    text(28,26,"VM 00291    /    KEY SELECTION",13,GOOD,True)
    text(932,26,f"{t:,} ticks",17,INK,True,"rm")
    text(28,65,special.get(t,label),23,INK,True)
    if t:
        text(445,65,"Last writer",15,NOTE,True)
        for j,arm in enumerate(ARMS):
            text(749+j*183,65,f"{arm}   #{data.writers[arm][t//500-1]+1}",16,COLORS[arm],True,"rm")
    for x,name in zip((154,293,432,571,732,878),("Last input","Spread","Guard","Truth","Spread","Guard")):
        text(x,112,name,16,COLORS.get(name,INK),True,"mm")
    for j,w in enumerate(ROWS):
        y = 139+j*118
        now,truth = data.truth[w,0 if w=="Discs" else AGE]
        panel(p,154,y,94,now)
        panel(p,571,y,94,truth[HORIZON[w]-1])
        text(28,y+27,w,17,INK,True)
        text(28,y+59,f"+{HORIZON[w]}",16,NOTE,True)
        for k,arm in enumerate(ARMS):
            frames,selected = data.images[arm,t,w]
            panel(p,293+139*k,y,94,frames[selected],COLORS[arm])
            x = 732+146*k
            text(x,y+12,f"Copy {selected+1}",15,NOTE,True,"mm")
            text(x,y+44,"Food" if w=="Discs" else w,15,NOTE,True,"mm")
            text(x,y+75,f'{data.scores[arm,t]["Key"][w]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,494,"Copy numbers identify these examples. Scores cover all test histories. Test decisions ignore the previous writer.",14,NOTE)
    p.box(28,514,932,515,P.GRID)
    text(28,543,"Joint accuracy",18,INK,True)
    for j,arm in enumerate(ARMS):
        text(732+146*j,543,f'{data.scores[arm,t]["Key"]["joint"]:.2f}%',18,COLORS[arm],True,"mm")
    text(28,578,"First board, three ticks since change. First Discs history. All histories have 24 input frames.",15,NOTE)
    return p


def retention(data):
    p = Page()
    text = p.text
    text(28,27,"VM 00291    /    FORCED D TEST",13,GOOD,True)
    text(932,27,"First board   ·   Age three   ·   Horizon +7",15,NOTE,True,"rm")
    text(28,67,"What does the original D predictor still know?",24,INK,True)
    text(28,105,"Spread trains copy 1 on A episode 28. Guard keeps copy 3. Here both runs predict D with copy 1 throughout.",15,NOTE)
    for i,(label,t) in enumerate(zip(("Before","After","End of A","D returns","End of D"),(*COLLISION,ENDS[2],RESUME,ENDS[3]))):
        x = 255+151*i
        text(x,151,label,15,INK,True,"mm")
        text(x,176,f"{t:,}",15,NOTE,True,"mm")
        for j,arm in enumerate(ARMS):
            y = 204+145*j
            if i==0:
                text(28,y+48,arm,18,COLORS[arm],True)
            panel(p,x,y,96,data.images[arm,t,"D"][0][0],COLORS[arm])
            text(x,y+121,f'{data.scores[arm,t]["First"]["D"]:.2f}%',17,COLORS[arm],True,"mm")
    panel(p,75,428,74,data.truth["D",AGE][1][6])
    text(75,521,"Truth",14,NOTE,True,"mm")
    delta = [data.scores[a,AFTER]["First"]["D"]-data.scores[a,BEFORE]["First"]["D"] for a in ARMS]
    text(183,519,f"Change in forced D over 500 ticks      Spread {delta[0]:+.2f} points      Guard {delta[1]:+.2f} points",16,INK,True)
    text(28,572,"Percentages use all D letters. D returns shows the first 500 ticks after the A visit.",15,NOTE)
    return p


def curves(data):
    p = Page()
    text = p.text
    text(28,35,"Retention across all 43 readings",24,INK,True)
    for j,arm in enumerate(ARMS):
        x = 660+j*148
        p.box(x,27,x+15,42,COLORS[arm])
        text(x+24,35,arm,16,COLORS[arm],True)
    text(28,80,"Readings are evenly spaced. Two shaded points bracket the disputed episode. Dashes mark the accuracy targets.",14,NOTE)
    xs = np.linspace(166,927,len(SAVES))
    marks = [SAVES.index(t) for t in (0,*ENDS)]
    for i,(a,b) in enumerate(zip(marks,marks[1:])):
        text((xs[a]+xs[b])/2,114,VISITS[i][0],15,INK,True,"mm")
    for i,(selector,metric,label,goal) in enumerate((("First","D","D · copy 1",80),("Key","D","D · key",80),
                                                    ("Key","joint","Joint · key",60),("Key","Discs","Food · key",45))):
        y = 210+100*i
        p.box(xs[SAVES.index(BEFORE)]-7,y-80,xs[SAVES.index(AFTER)]+7,y,"#fce7cf")
        for value in (0,100):
            v = y-value*.8
            text(153,v,f"{value}%",12,NOTE,False,"rm")
            p.box(xs[0],v,xs[-1],v+.5,P.GRID)
        for x in xs[marks]:
            p.box(x,y-80,x+.6,y,P.GRID)
        for x in np.arange(xs[0],xs[-1],8):
            p.box(x,y-goal*.8,x+4,y-goal*.8+.6,NOTE)
        text(28,y-40,label,15,INK,True)
        for j,arm in enumerate(ARMS):
            points = [(round(2*x),round(2*y-1.6*data.scores[arm,t][selector][metric])) for x,t in zip(xs,SAVES)]
            p.draw.line(points,COLORS[arm],8 if not j else 4,joint="curve")
            for u,v in points:
                r = 6 if not j else 4
                p.draw.ellipse((u-r,v-r,u+r,v+r),fill=COLORS[arm])
    for x,t in zip(xs[marks],(0,*ENDS)):
        text(x,536,f"{t//1000}k" if t else "0",13,NOTE,True,"mm")
    text(28,575,"Key picks a copy independently per history. Joint requires both answers on each of 13,349 conflicts at +7.",15,NOTE)
    return p


def passes(score):
    return score["joint"]>=60 and score["D"]>=80 and score["Discs"]>=45


def table(data):
    p = Page()
    text = p.text
    text(28,33,"Can the selector recover the skills?",24,INK,True)
    text(28,75,"Key is the primary test. Suffix picks by prediction error on observed frames 17–24. Forced D always uses copy 1.",14,NOTE)
    cols = (242,353,465,577,687,793,897)
    for x,title in zip(cols,("Key A","Key D","Key joint","Key food","Key poison","Suffix D","Forced D")):
        text(x,115,title,14,NOTE,True,"mm")
    for i,t in enumerate((ENDS[0],ENDS[1],*COLLISION,ENDS[2],RESUME,ENDS[3])):
        y = 145+50*i
        if i in (2,3):
            p.box(22,y-13,938,y+36,PALE)
        text(28,y+12,f"{t:,}",14,INK,True)
        for j,arm in enumerate(ARMS):
            row = data.scores[arm,t]
            text(112,y+23*j,arm,14,COLORS[arm],True)
            values = [row["Key"][m] for m in ("A","D","joint","Discs","poison")]+[row[k]["D"] for k in ("Auto","First")]
            for k,(x,value) in enumerate(zip(cols,values)):
                text(x,y+23*j,f"{value:.2f}%",14,INK,k in (2,6),"mm")
    times = [t for t in SAVES if t>=24000]
    means = []
    for j,arm in enumerate(ARMS):
        hits = sum(passes(data.scores[arm,t]["Key"]) for t in times)
        mean = np.mean([data.scores[arm,t]["Key"]["joint"] for t in ENDS])
        means.append(mean)
        text(28+470*j,508,f"{arm}    {hits}/{len(times)} passed    {mean:.2f}% mean endpoint joint",14,COLORS[arm],True)
    text(28,545,"Each reading from 24k needs ≥60% joint, ≥80% D and ≥45% food. Letters use +7 and motion uses +8.",15,NOTE)
    text(28,577,f"Guard minus Spread on mean joint at the four visit ends    {means[1]-means[0]:+.2f} points    ·    Target +10 points",15,INK,True)
    return p


def scenes(data):
    yield opening(data),6*FPS
    for t in SAVES:
        extra = 28 if t in COLLISION else 8 if t in (*ENDS,RESUME) else 0
        yield snapshot(data,t),6+extra
    for page,seconds in ((retention(data),9),(curves(data),7),(table(data),10)):
        yield page,seconds*FPS


def render(out):
    data = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,card in enumerate((retention(data),curves(data),table(data))):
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
