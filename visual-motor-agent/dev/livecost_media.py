"""Task 00404. Show transition costs and the effect of changing the selection rule."""
import json

import imageio_ffmpeg
from PIL import Image

from draws_media import BAD, GOOD, INK, NOTE, PALE, Page, SIZE
from livefive_media import chart

BLUE = "#3c699b"
GOLD = "#af5b20"


def page(title, detail):
    p = Page()
    p.text(28,28,"VM 00389     /     ALL DELIVERED FORECASTS",14,GOOD,True)
    p.text(932,28,"Five independent Transformers",15,NOTE,True,"rm")
    p.text(28,70,title,25,INK,True)
    p.text(28,108,detail,15,NOTE)
    return p


def proportions(rows):
    p = page("How much error came from changes of world?",
             "A window spans 24 input frames and eight targets. A change at the first target also counts.")
    for i, (label, color) in enumerate((("Share of windows",BLUE),("Share of squared pixel error",GOLD))):
        x = 28+250*i
        p.box(x,141,x+7,159,color)
        p.text(x+16,150,label,15,color,True)
    for k in (0,10,20,30,40):
        x = 230+16*k
        p.box(x,190,x+1,526,PALE)
        p.text(x,182,f"{k}%",13,NOTE,False,"mm")
    for i, row in enumerate(rows):
        y = 216+55*i
        p.text(28,y+5,f'{row["seed"]}    {row["arm"]}',17,INK,True)
        data = row["groups"]
        fraction = 100*(1-data["pure"]["count"]/data["all"]["count"])
        for j, (v, c) in enumerate(((fraction,BLUE),(row["mixed_share"],GOLD))):
            top, end = y-12+j*20, 230+16*v
            p.box(230,top,end,top+14,c)
            p.text(end+10,top+7,f"{v:.2f}%",14,c,True)
    p.text(28,562,"Each row covers all 2,999 forecasts. Routing used no world labels. These labels describe the errors afterward.",14,NOTE)
    return p


def costs(rows, group, label, detail):
    p = page(label,detail)
    for x, field in zip([28,252,388,515,644,793,930],
                        ["Training","Clips","Original","Pixels","Change","Reassigned","Hindsight"]):
        p.text(x,167,field,15,NOTE,True,"lm" if x == 28 else "rm")
    for i, row in enumerate(rows):
        y = 209+48*i
        d = row["groups"][group]
        delta = d["pixels"]-d["original"]
        if i%2:
            p.box(22,y-22,938,y+22,PALE)
        p.text(28,y,f'{row["seed"]}    {row["arm"]}',17,INK,True)
        for x,s in ((252,f'{d["count"]:,}'),(388,f'{d["original"]:.3f}'),(515,f'{d["pixels"]:.3f}'),
                    (793,f'{d["changed"]:,}'),(930,f'{d["best"]:.3f}')):
            p.text(x,y,s,17,INK,False,"rm")
        p.text(644,y,f"{delta:+.3f}",17,GOOD if delta<0 else BAD if delta>0 else NOTE,True,"rm")
    p.text(28,504,"Mean squared pixel error × 1,000. Lower is better. Pixels uses only the previous block’s pixel error.",15)
    p.text(28,532,"Reassigned counts forecasts supplied by a different model. The training history stays fixed.",15,NOTE)
    p.text(28,560,"Hindsight takes the best of five completed forecasts after seeing the answer. It is a diagnostic lower bound.",14,NOTE)
    return p


def render(out):
    rows = json.loads((out/"summary.json").read_text())["records"]
    order = (("all","Did pixel-only routing help live predictions?",
              "All windows, including every transition. The original choice uses both latent and pixel error."),
             ("pure","One world throughout","The 24 observations and eight targets all fall in one visit."),
             ("context","A change already appeared in the inputs",
              "The last input and all eight targets are in the same visit. Earlier input frames include another world."),
             ("target","A change occurred in the targets",
              "Includes a change from the final input to the first target, even with a prior change inside the history."))
    pages = [proportions(rows)]+[costs(rows,*args) for args in order]
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart([pages[j] for j in (0,1,3)],out/"images"/"accuracy.png")
    writer = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"),SIZE,fps=12,
                                         codec="libx264",quality=None,
                                         output_params=["-crf","14","-preset","veryfast","-threads","2",
                                                        "-movflags","+faststart"])
    writer.send(None)
    try:
        for p in pages+[pages[1]]:
            frame = p.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
            for _ in range(12*9):
                writer.send(frame)
    finally:
        writer.close()
