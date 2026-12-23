"""Task 00403. Compare the three ways of choosing an already trained predictor."""
import json

import imageio_ffmpeg
from PIL import Image

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page, SIZE
from livefive_media import chart

READERS = ("Sum", "Latent", "Pixels")
COLORS = ("#3f638d", "#804ca0", "#00816e")
SERIES = ((377,"Greedy"),(377,"Quarter"),(381,"Greedy"),(381,"Quarter"),
          (383,"Greedy"),(383,"Quarter"))


def header(title, sub):
    p = Page()
    p.text(28,28,"VM 00388     /     OPEN RETRIEVAL",14,GOOD,True)
    p.text(932,28,"Same forecasts    ·    Different selection",15,NOTE,True,"rm")
    p.text(28,72,title,25,INK,True)
    p.text(28,112,sub,15,NOTE)
    return p


def summary(records):
    p = header("What was the weakest A score over nine readings?",
               "Each reader chooses a Transformer by its error on observed frames. No weights change in this comparison.")
    p.text(28,161,"Source",14,NOTE,True)
    p.text(152,161,"Training",14,NOTE,True)
    for j,reader in enumerate(READERS):
        p.text(378+196*j,161,reader,16,COLORS[j],True,"mm")
    for i,(n,arm) in enumerate(SERIES):
        y = 201+49*i
        p.text(28,y,f"vm-{n:05}",15,NOTE)
        p.text(152,y,arm,16,INK,True)
        for j,reader in enumerate(READERS):
            value = min(q["pct"]["A"] for q in records if (q["n"],q["arm"],q["reader"])==(n,arm,reader))
            x = 378+196*j
            p.box(x-89,y-19,x+89,y+19,PALE if value>=80 else "#fae5d7")
            p.text(x,y,f"{value:.2f}%",18,INK if value>=80 else BAD,True,"mm")
    p.text(28,506,"Orange cells fall below the required 80%. All three readers met D, joint and food at the required checks.",14)
    p.text(28,539,"Sum adds the two observed mean squared errors. Latent and Pixels each use one component.",15,NOTE)
    p.text(28,568,"The six tests reuse the same pretrained checkpoint, three recordings and the same open questions.",14,NOTE)
    return p


def age_page(records, n, arm, t):
    p = header(f"vm-{n:05}    /    {arm} at {t:,} ticks",
               "A accuracy at +7 by how long the final observed board has been on screen. Each group covers 2,048 letters.")
    subset = {q["reader"]:q for q in records if (q["n"],q["arm"],q["t"]) == (n,arm,t)}
    for j,name in enumerate(READERS):
        x = 28+299*j
        p.box(x,143,x+287,193,PALE)
        p.box(x,143,x+5,193,COLORS[j])
        p.text(x+14,168,name,17,COLORS[j],True)
        p.text(x+270,168,f'{subset[name]["pct"]["A"]:.2f}% overall',15,INK,True,"rm")
    for h in (0,25,50,75,100):
        y = 456-2.2*h
        p.text(59,y,f"{h}%",12,NOTE,False,"rm")
        p.box(70,y,930,y+1,PALE)
    for i in range(7):
        x = 124+i*125
        for j,reader in enumerate(READERS):
            y = 456-220*subset[reader]["age"]["A"][i]/2048
            left = x-43+j*30
            p.box(left,y,left+26,456,COLORS[j])
        p.text(x,483,str(i),16,INK,True,"mm")
    p.text(28,525,"At age four",16,NOTE,True)
    for j,name in enumerate(READERS):
        value = subset[name]["age"]["A"][4]/20.48
        p.text(194+245*j,525,f"{name}    {value:.2f}%",17,COLORS[j],True)
    p.text(28,564,"Age zero means the board has just changed. Display age is used only to analyze the results.",14,NOTE)
    return p


def render(out):
    records = json.loads((out/"summary.json").read_text())["records"]
    pages = [summary(records),age_page(records,381,"Greedy",24000),age_page(records,383,"Quarter",36000)]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images"/"accuracy.png")
    fps = 12
    writer = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=fps,
                                       codec="libx264", quality=None,
                                       output_params=["-crf","14","-preset","veryfast","-threads","2",
                                                       "-movflags","+faststart"])
    writer.send(None)
    try:
        def show(p, seconds):
            frame = p.image.resize(SIZE,Image.Resampling.LANCZOS).tobytes()
            for _ in range(fps*seconds):
                writer.send(frame)
        show(pages[0],8)
        for n,arm in ((381,"Greedy"),(383,"Quarter")):
            for t in (3000,6000,12000,24000,36000,48000):
                show(age_page(records,n,arm,t),5 if t in (24000,36000) else 3)
        show(pages[0],8)
    finally:
        writer.close()
