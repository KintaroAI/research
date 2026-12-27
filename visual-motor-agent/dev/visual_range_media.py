"""vm485. Observed and rescaled clips, pair reconstructions and unchanged downstream tasks."""
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import readme_images as pictures
from slow_vision_media import CASES, ROWS, SIZE
from vision_drift import PROBES, arguments, require
from vision_drift_media import CANVAS, WHITE, TEAL, RUST, SOFT, LINE, png, label
from visual_choice_media import INDEX, panel as task_panel, pick
from visual_range_score import routes

INPUTS = ("Raw","Rescaled","Original","Standard","Chosen")


def load(out,data):
    active,errors = routes(out,data)
    archive = data/"exp_00483/pixels"
    sets,info = {},{}
    with np.load(out/"observed.npz") as f, np.load(data/"exp_00484/observed.npz") as raw:
        transformed = {k:f[k] for k in f.files}
        original = {k:raw[k] for k in raw.files}
    for world,ids in INDEX.items():
        frames = sets[world] = dict(Rawobserved=original["clips"][ids])
        info[world] = dict(error=errors[ids].tolist(),chosen=active["Chosen"][ids].tolist(),
                           shuffled=active["Shuffled"][ids].tolist())
        for tag,key in (("Rescaled","clips"),("Original","original"),("Standard","standard")):
            frames[tag+"observed"] = transformed[key][ids]
        if world=="Cursor":
            for tag,key in (("Truth","clips"),("Original","original"),("Standard","standard")):
                frames[tag+"forecast"] = original[key][ids]
        else:
            with np.load(archive/"examples.npz") as f:
                frames["Truthforecast"] = f[world+"_future"]
                np.testing.assert_array_equal(frames["Rawobserved"],f[world+"_history"][:,-4:])
            for tag,arm in (("Original","Original"),("Standard","Both3000")):
                with np.load(archive/f"{world}_{arm}.npz") as f:
                    for kind in ("forecast","optical"):
                        frames[tag+kind] = f[kind+"_samples"]
    return sets,info


def gallery(out,report,sets,info):
    sprites = {}
    for w,items in sets.items():
        sprites[w] = {}
        for key,frames in items.items():
            require(frames.shape==(4,4 if w=="Cursor" or key.endswith("observed") else 8,64,64)
                    and frames.dtype==np.uint8,"Invalid display clip")
            sprites[w][key] = png(frames.transpose(0,2,1,3).reshape(256,-1))
    page = Path(__file__).with_name("visual_range.html.in").read_text()
    for marker,obj in (("SCORES",report),("EVIDENCE",info),("FRAMES",sprites)):
        page = page.replace("__"+marker+"__",json.dumps(obj,separators=(",",":")))
    (out/"comparison.html").write_text(page)


def panel(sets,info,report,idx,tick):
    arms = report["arms"]
    warning = report["diagnostic_only"]
    title = "FAILED PIXEL CHECK    /    DIAGNOSTIC ONLY" if warning else "RESCALED CHOICE"
    banner = f"VM 00485     /     {title}     /     OPEN {PROBES[idx]}     /     CURSOR CLIP {CASES[idx]}"
    if tick is None or tick>=0:
        image = task_panel(sets,info,arms,idx,tick)
        d = ImageDraw.Draw(image)
        d.rectangle((0,0,SIZE[0],44),fill=CANVAS)
        label(d,30,16,banner,19,RUST if warning else TEAL)
        return image
    image = Image.new("RGB",SIZE,CANVAS)
    d = ImageDraw.Draw(image)
    label(d,30,16,banner,19,RUST if warning else TEAL)
    label(d,30,47,"Which pair reproduces the rescaled input?",36)
    label(d,1070,53,f"Observation {tick+5} / 4",23,TEAL)
    for col,title in enumerate(INPUTS):
        label(d,276+229*col,105,title,23)
    for r,world in enumerate(ROWS):
        y = 143+r*270
        d.rounded_rectangle((17,y,1422,y+263),16,fill=WHITE,outline=LINE)
        label(d,35,y+29,("Letters","Discs","Cursor")[r],27,TEAL)
        label(d,35,y+73,"Input error",20)
        label(d,35,y+150,"Chosen pair",20,SOFT)
        label(d,35,y+185,pick(info[world],"Chosen",idx),23,TEAL)
        for col,name in enumerate(INPUTS):
            x = 271+229*col
            key = pick(info[world],name,idx)
            clip = sets[world][key+"observed"][idx]
            image.paste(Image.fromarray(clip[tick+4]).resize((206,206),Image.Resampling.NEAREST),(x,y+10))
            value = f"{clip.min()} – {clip.max()}" if col<2 else f"{info[world]['error'][idx][int(key=='Standard')]/16384:.2f}"
            label(d,x+14,y+222,value,22,TEAL if name=="Chosen" else SOFT)
    label(d,30,960,"The first two columns show pixel ranges. The rest compare mean error against the rescaled four-frame clip.",21)
    label(d,30,998,"The lower error wins. Forecasts and board reconstructions then use the raw input with the chosen pair.",20,SOFT)
    return image


def media(out,data):
    summary = json.loads((out/"summary.json").read_text())
    atlas,info = load(out,data)
    gallery(out,summary,atlas,info)
    pictures.fit(panel(atlas,info,summary,0,-1),out/"images/forecast.png")
    (out/"videos").mkdir(exist_ok=True)
    target = out/"videos/forecast.mp4"
    stream = imageio_ffmpeg.write_frames(str(target),SIZE,fps=12,codec="libx264",
                                         quality=None,output_params=["-crf","12","-threads","2"])
    stream.send(None)
    try:
        for i in range(4):
            for tick in (*range(-4,8),None):
                rgb = panel(atlas,info,summary,i,tick).tobytes()
                hold = 12 if tick is None else 8 if tick<0 else 5
                for _ in range(hold):
                    stream.send(rgb)
    finally:
        stream.close()
    count,duration = imageio_ffmpeg.count_frames_and_secs(str(target))
    require(count==336 and abs(duration-28)<.01,"Video duration")
    print(count,"frames,",duration,"seconds, first cases of four recordings and cursor clips",CASES)


if __name__=="__main__":
    media(*arguments())
