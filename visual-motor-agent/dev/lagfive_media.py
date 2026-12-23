"""Task 00405. Show the feedback clock and matched errors of the two suppliers."""
import json

import imageio_ffmpeg
from PIL import Image

from draws_media import GOOD, BAD, INK, NOTE, PALE, Page, SIZE
from livefive_media import chart

BLUE = "#456793"
GOLD = "#b66523"
NAMES = dict(all="All forecasts",pure="Same world",context="Change in inputs",target="Change in targets")


def page(title, subtitle):
    p = Page()
    p.text(28,27,"VM 00390     /     FEEDBACK TIMING",14,GOOD,True)
    p.text(932,27,"Recording 324     /     Frozen training history",15,NOTE,True,"rm")
    p.text(28,68,title,25,INK,True)
    p.text(28,108,subtitle,15,NOTE)
    return p


def clock():
    p = page("Which error can the router use at tick 40?",
             "Each forecast uses the latest 24 frames and predicts eight new frames. Only the feedback delay changes.")
    for i,t in enumerate((16,24,32,40,48)):
        x = 249+164*i
        p.text(x,158,"Tick "+str(t),14,NOTE,True,"mm")
        p.box(x,182,x+1,447,PALE)
    for j, (name,start,width,label,color) in enumerate((
            ("Delayed feedback",1,1,"25–32",GOLD),
            ("Immediate feedback",2,1,"33–40",GOOD),
            ("Observed history",0,3,"17–40",BLUE),
            ("New targets",3,1,"41–48",INK))):
        y = 210+j*68
        p.text(28,y,name,17,INK,True)
        x = 249+164*start
        p.box(x+1,y-20,x+164*width-1,y+20,color)
        p.text(x+82*width,y,label,16,"#ffffff",True,"mm")
    p.text(28,502,"At tick 40 both routers know the same models. The immediate router has just scored frames 33–40.",16)
    p.text(28,532,"The delayed router last scored frames 25–32. Neither choice sees a target from frames 41–48.",16)
    p.text(28,562,"All five forecasts and all weight updates come from the original eight-tick experiment.",14,NOTE)
    return p


def costs(row, scope):
    d = row[scope]
    p = page(f'{row["arm"]}    /    {d["all"]["count"]:,} forecasts',
             "Mean squared pixel error × 1,000 across the next eight frames. Lower is better.")
    for j,(title,c) in enumerate((("Delayed by eight ticks",GOLD),("Immediate",GOOD))):
        x = 28+250*j
        p.box(x,144,x+7,162,c)
        p.text(x+16,153,title,15,c,True)
    p.text(930,153,"Reduction",15,NOTE,True,"rm")
    for i, name in enumerate(NAMES):
        group = d[name]
        y = 219+80*i
        p.text(28,y-8,NAMES[name],17,INK,True)
        p.text(28,y+15,f'{group["count"]:,} clips',14,NOTE)
        for j, (mode,c) in enumerate((("delayed",GOLD),("immediate",GOOD))):
            cost = group[mode]
            x, top = 221+6.78*cost, y-21+j*25
            p.box(221,top,x,top+18,c)
            p.text(x+8,top+9,f"{cost:.3f}",14,c,True)
        delta = 100*(1-group["immediate"]/group["delayed"])
        p.text(930,y,f"{delta:.2f}%",17,GOOD if delta>0 else BAD if delta<0 else NOTE,True,"rm")
    p.text(28,535,"Changes at the first target count as target changes. A target change takes priority over a change in the inputs.",14,NOTE)
    p.text(28,565,"All model choices use completed blocks. World labels are used only for analysis.",14,NOTE)
    return p


def render(out):
    rows = json.loads((out/"summary.json").read_text())["records"]
    pages = [clock()]+[costs(r,s) for s in ("full","shared") for r in rows]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages[:3],out/"images"/"accuracy.png")
    writer = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=12,
                                         codec="libx264",quality=None,
                                         output_params=["-crf","14","-preset","veryfast","-threads","2",
                                                        "-movflags","+faststart"])
    writer.send(None)
    try:
        for p in pages:
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(12*9):
                writer.send(frame)
    finally:
        writer.close()
