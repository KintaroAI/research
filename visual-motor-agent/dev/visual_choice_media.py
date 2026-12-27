"""vm484. View the last four observations, their errors, the selected forecasts and the controls."""
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import readme_images as pictures
from slow_vision_media import CASES, ROWS, SIZE
from vision_drift import PROBES, arguments, require
from vision_drift_media import CANVAS, WHITE, TEAL, RUST, SOFT, LINE, png, label, percent
from visual_choice_score import loaded

NAMES = ("Truth","Original","Standard","Chosen","Shuffled")
INDEX = {"A":np.arange(4)*32, "Discs":896+np.arange(4)*256, "Cursor":1920+np.array(CASES)}


def load(out,data):
    active,errors = loaded(out,data)
    archive = data/"exp_00483/pixels"
    sets,info = {},{}
    with np.load(out/"observed.npz") as f:
        inputs = {k:f[k] for k in f.files}
    for world,rows in INDEX.items():
        frames = sets[world] = {}
        info[world] = dict(error=errors[rows].tolist(),chosen=active["Chosen"][rows].tolist(),
                           shuffled=active["Shuffled"][rows].tolist())
        for view,k in zip(("Truth","Original","Standard"),("clips","original","standard"),strict=True):
            frames[view+"observed"] = inputs[k][rows]
        if world=="Cursor":
            frames["Truthforecast"] = frames["Truthobserved"]
        else:
            with np.load(archive/"examples.npz") as f:
                frames["Truthforecast"] = f[world+"_future"]
                np.testing.assert_array_equal(frames["Truthobserved"],f[world+"_history"][:,-4:])
        for tag,arm in (("Original","Original"),("Standard","Both3000")):
            with np.load(archive/f"{world}_{arm}.npz") as f:
                if world=="Cursor":
                    frames[tag+"forecast"] = f["frames"][CASES]
                else:
                    for key in ("forecast","optical"):
                        frames[tag+key] = f[key+"_samples"]
    return sets,info


def gallery(out,report,sets,info):
    sprites = {}
    for w,items in sets.items():
        sprites[w] = {}
        for key,frames in items.items():
            require(frames.shape == (4,4 if w=="Cursor" or key.endswith("observed") else 8,64,64)
                    and frames.dtype == np.uint8,"Invalid display clip")
            sprites[w][key] = png(frames.transpose(0,2,1,3).reshape(256,-1))
    page = Path(__file__).with_name("visual_choice.html.in").read_text()
    for marker,obj in (("SCORES",report),("EVIDENCE",info),("FRAMES",sprites)):
        page = page.replace("__"+marker+"__",json.dumps(obj,separators=(",",":")))
    (out/"comparison.html").write_text(page)


def pick(info,name,index):
    if name in ("Chosen","Shuffled"):
        return "Standard" if info[name.lower()][index] else "Original"
    return name


def panel(sets,info,arms,idx,tick):
    image = Image.new("RGB",SIZE,CANVAS)
    d = ImageDraw.Draw(image)
    inspect = tick is not None and tick<0
    label(d,30,16,f"VM 00484     /     FROZEN VISION     /     OPEN {PROBES[idx]}     /     CURSOR CLIP {CASES[idx]}",19,TEAL)
    label(d,30,47,"Choosing vision from four frames" if inspect else "One choice for the whole forecast",36)
    status = "Scored endpoints" if tick is None else f"Observation {tick+5} / 4" if inspect else f"Future +{tick+1}"
    label(d,1070,53,status,23,TEAL)
    for col,title in enumerate(NAMES):
        label(d,276+229*col,105,("Observed" if inspect else "Truth") if not col else title,23)
    for r,world in enumerate(ROWS):
        y = 143+r*270
        d.rounded_rectangle((17,y,1422,y+263),16,fill=WHITE,outline=LINE)
        step = tick+4 if inspect else (6,7,3)[r] if tick is None else tick if r<2 else tick//2
        label(d,35,y+29,("Letters","Discs","Cursor")[r],27,TEAL)
        label(d,35,y+73,"Input error" if inspect else ("A at +7","Food at +8","Exact clips")[r],20)
        label(d,35,y+150,"Chosen pair",20,SOFT)
        label(d,35,y+185,pick(info[world],"Chosen",idx),23,TEAL)
        for col,name in enumerate(NAMES):
            x = 271+229*col
            key = pick(info[world],name,idx)
            pixels = sets[world][key+("observed" if inspect else "forecast")][idx,step]
            image.paste(Image.fromarray(pixels).resize((206,206),Image.Resampling.NEAREST),(x,y+10))
            score = "Reference"
            if col:
                if inspect:
                    score = f"{info[world]['error'][idx][int(key=='Standard')]/16384:.2f}"
                else:
                    row = arms[name]
                    score = percent(row[world]["forecast"]) if r<2 else str(row["cursor"]["exact_clips"])+" / 1,224"
            label(d,x+14,y+222,score,22,TEAL if name=="Chosen" else SOFT)
    if inspect:
        label(d,30,960,"Lower mean pixel error over four observed frames wins. The same choices are reassigned in Shuffled.",21)
        label(d,30,998,"The selector sees only the pixels. The input histories for the first two rows stop before the forecast.",20,SOFT)
    else:
        label(d,30,960,"One example per row. Scores cover every open case at the indicated horizons and whole cursor clips.",21)
        label(d,30,998,"Forecasts use 24 observed frames. The cursor task reconstructs an independent four-frame static input.",20,SOFT)
    return image


def media(out,data):
    summary = json.loads((out/"summary.json").read_text())
    atlas,info = load(out,data)
    gallery(out,summary,atlas,info)
    pictures.fit(panel(atlas,info,summary["arms"],0,None),out/"images/forecast.png")
    (out/"videos").mkdir(exist_ok=True)
    target = out/"videos/forecast.mp4"
    stream = imageio_ffmpeg.write_frames(str(target),SIZE,fps=12,codec="libx264",
                                         quality=None,output_params=["-crf","12","-threads","2"])
    stream.send(None)
    try:
        for idx in range(4):
            for frame in (*range(-4,8),None):
                rgb = panel(atlas,info,summary["arms"],idx,frame).tobytes()
                hold = 12 if frame is None else 8 if frame<0 else 5
                for _ in range(hold):
                    stream.send(rgb)
    finally:
        stream.close()
    count,duration = imageio_ffmpeg.count_frames_and_secs(str(target))
    require(count==336 and abs(duration-28)<.01,"Video duration")
    print(count,"frames,",duration,"seconds, first cases of four recordings and cursor clips",CASES)


if __name__=="__main__":
    media(*arguments())
