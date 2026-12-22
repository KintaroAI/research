"""Task 00304. Compare selectors on the same stored forecasts."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import imageio_ffmpeg
import numpy as np
from PIL import Image

import cross_data
import cross_discs
from draws_media import FPS, GOOD, INK, NOTE, PALE, SIZE, TIE, Page
from keys_model import METHODS, READINGS, WORLDS
from priming_scores import _read
import readme_images as P
from suffix_media import panel


SELECTORS = ("Suffix",*METHODS)
COLORS = ("#3843a3",GOOD,"#9b436f")


def first_change(teacher,route):
    """Select a disagreement by row order alone, without looking at scores."""
    ids = np.flatnonzero(route!=teacher)
    if not len(ids):
        raise ValueError("No disagreement for the illustrated case")
    return int(ids[0])


def example(world,i,teacher,paths,pixels):
    selected = np.column_stack((np.full(len(paths),teacher[i]),paths[:,:,i]))
    frames = pixels[:,i].copy()
    if world=="Discs":
        recording,j = divmod(i,cross_discs.PER_RECORDING)
        exam,e,s = cross_discs._recording(cross_discs.OPEN[recording])
        now,truth = exam.frames[e[j],s[j]+np.array([0,8])]
        food = cross_discs.read(np.full(3,i),frames)["food"]
        values = [f"{h}/{n}" for h,n in zip(food["hits"],food["n"])]
        notes = (f"Row {i+1}","Food +8")
    else:
        a,b = divmod(i,128)
        exam = cross_data.exam(world)
        now = cross_data.render(exam["history"][a,b,-1])
        truth = cross_data.render(exam["future"][a,b,6])
        values = [f"{h}/16" for h in (_read(frames)==_read(truth[None])).sum(1)]
        notes = (f"Board {b+1}",f"Age {a}","Hits +7")
    return SimpleNamespace(now=now,truth=truth,frames=frames,selected=selected,values=values,notes=notes)


def samples(out,parent,report):
    views = {}
    with np.load(out/"keys.npz") as f,np.load(parent/"Three"/"test_816000.npz") as src:
        for j,w in enumerate(WORLDS):
            teacher = src[w+"_choice"]
            np.testing.assert_array_equal(teacher,src[w+"_loss"].sum(-1).argmin(0))
            paths,pixels = f[w+"_route"],src[w+"_pixels"]
            for t,r in enumerate(READINGS):
                for k,m in enumerate(METHODS):
                    row = report["results"][str(r)][m]
                    ids = paths[t,k]
                    np.testing.assert_array_equal(np.bincount(ids,minlength=3),row["choice"][w])
                    np.testing.assert_equal(int((ids==teacher).sum()),row["agree"][w])
            mismatch = first_change(teacher,paths[-1,j])
            if w=="A":
                # The seven disagreements must really be the same board at all ages.
                indices = 128*np.arange(7)+mismatch%128
                np.testing.assert_array_equal(indices,np.flatnonzero(paths[-1,j]!=teacher))
            else:
                indices = [mismatch]
            for age,i in enumerate(indices):
                views[w,age] = example(w,i,teacher,paths,pixels)
    return views


def choices(views,t,age):
    p = Page()
    text = p.text
    text(28,25,"VM 00289    /    STORED FORECASTS",13,GOOD,True)
    text(932,25,f"After {READINGS[t]} calibration examples",15,NOTE,True,"rm")
    text(28,63,"Which copy does each selector use?",24,INK,True)
    text(28,99,"Each forecast shows the chosen copy number and the count of correct letters or detected food targets.",15,NOTE)
    for j,label in enumerate(("Last input",*SELECTORS,"Actual")):
        text(182+139*j,134,label,15,INK,True,"mm")
    for i,w in enumerate(WORLDS):
        case = views[w,age if w=="A" else 0]
        y = 158+133*i
        text(28,y+10,w,19,INK,True)
        for j,note in enumerate(case.notes):
            text(28,y+38+21*j,note,14,NOTE)
        panel(p,182,y,92,case.now)
        panel(p,877,y,92,case.truth)
        for j,c in enumerate(case.selected[t]):
            x = 321+j*139
            panel(p,x,y,92,case.frames[c],COLORS[c])
            text(x,y+114,f"#{c+1}    {case.values[c]}",15,COLORS[c],True,"mm")
    text(28,574,"At 336, take the first mismatch with Suffix for Lag on A, Static on D and Scrambled on Discs. Vary A’s age.",15,NOTE)
    return p


def routing(report):
    p = Page()
    text = p.text
    text(28,26,"VM 00289    /    FINAL CHOICES",13,GOOD,True)
    text(932,26,"336 calibration examples",15,NOTE,True,"rm")
    text(28,67,"How often does each copy get selected?",24,INK,True)
    text(28,105,"Each bar covers all test histories in one world. The last column counts differences from the Suffix decision.",15,NOTE)
    for j,c in enumerate(COLORS):
        text(571+94*j,143,f"Copy {j+1}",15,c,True,"mm")
    text(931,143,"Differences",15,NOTE,True,"rm")
    rows = {"Suffix":report["reference"],**report["results"][str(READINGS[-1])]}
    for i,w in enumerate(WORLDS):
        y = 175+128*i
        text(28,y,w,17,INK,True)
        for j,m in enumerate(SELECTORS):
            row = rows[m]
            counts = row["choice"][w]
            total = sum(counts)
            dy = y+28*j
            text(102,dy,m,15,INK,m=="Lag")
            x = 222
            for k,count in enumerate(counts):
                end = x+287*count/total
                if count:
                    p.box(x,dy-7,end,dy+7,COLORS[k])
                x = end
                text(571+94*k,dy,str(count),15,COLORS[k],True,"mm")
            text(931,dy,str(total-row["agree"][w]) if j else "—",15,INK,True,"rm")
    text(28,565,"Lag differs on one A board at all seven ages. Its D and Discs choices match Suffix on every history here.",15,NOTE)
    return p


def scores(report):
    p = Page()
    text = p.text
    text(28,26,"VM 00289    /    OPEN TEST ACCURACY",13,GOOD,True)
    text(932,26,"Three frozen predictors    ·    One calibration order",15,NOTE,True,"rm")
    text(28,64,"Does the order of the visual clips matter?",24,INK,True)
    text(28,101,"Joint requires both A and D correct where their +7 targets differ. Food and poison measure Discs at +8.",15,NOTE)
    for x,label in zip((28,132,307,445,574,709,839),("Examples","Selector","A","D","Joint","Food","Poison")):
        text(x,141,label,15,NOTE,True)
    entries = [("—","Suffix",report["reference"])]
    for r in READINGS:
        entries.extend((str(r),m,report["results"][str(r)][m]) for m in METHODS)
    for j,(r,m,row) in enumerate(entries):
        y = 175+33*j
        if m=="Lag":
            p.box(24,y-16,936,y+16,PALE)
        for x,s in ((28,r),(132,m)):
            text(x,y,s,15,GOOD if m=="Lag" else INK,m=="Lag")
        for x,k in zip((307,445,574,709,839),("A","D","joint","Discs","poison")):
            text(x,y,f'{row["pct"][k]:.2f}%',15,INK,k=="joint")
    lag,static,scrambled = (report["results"]["336"][m]["pct"]["joint"] for m in METHODS)
    text(28,520,f"At 336, Lag leads Static by {lag-static:.2f} points and Scrambled by {lag-scrambled:.2f} points on joint accuracy.",16,INK,True)
    text(28,564,"The planned test requires a ten-point lead over both controls. Static is too close to support that conclusion.",15,NOTE)
    return p


def intro():
    p = Page()
    text = p.text
    text(28,30,"VM 00289    /    LEARNING THE SELECTOR",13,GOOD,True)
    text(28,80,"Can one lookup imitate three predictions?",25,INK,True)
    for j,(name,detail) in enumerate((
        ("Suffix","Which copy best predicted the last eight observed frames?"),
        ("Teach","Add each history’s pattern to the winning copy’s running sum."),
        ("Select","On a new history, use the copy whose sum is most similar."))):
        y = 148+53*j
        text(28,y,name,18,GOOD,True)
        text(167,y,detail,17,INK)
    p.box(28,302,932,303,P.GRID)
    text(28,345,"Each history contains six clips of four frames. Compare visual channels in three ways.",17,INK,True)
    for j,detail in enumerate(("Pair adjacent clips.","Pair channels within the same clip.","Shuffle the clips before pairing neighbors.")):
        text(28,396+44*j,METHODS[j],16,INK,True)
        text(167,396+44*j,detail,16,NOTE)
    text(28,559,"All copies stay frozen. The comparison uses saved forecasts from each copy and measures accuracy only.",15,NOTE)
    return p


def scenes(views,report):
    yield intro(),10*FPS
    for t in range(len(READINGS)):
        yield choices(views,t,3),4*FPS
    for a in range(7):
        yield choices(views,-1,a),FPS+4
    yield routing(report),10*FPS
    yield scores(report),12*FPS


def render(out,parent):
    report = json.loads((out/"summary.json").read_text())
    views = samples(out,parent,report)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    p = Page(1800)
    for i,card in enumerate((scores(report),routing(report),choices(views,-1,3))):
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
        for page,hold in scenes(views,report):
            frame = page.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(hold):
                video.send(frame)
    finally:
        video.close()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","parent"):
        parser.add_argument("--"+key,type=Path,required=True)
    render(**vars(parser.parse_args()))
