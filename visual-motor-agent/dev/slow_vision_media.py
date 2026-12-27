"""vm483. Matched examples at each measured rate, with aggregate open scores."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import boardvision
import readme_images as pictures
from vision_drift import PROBES, require
from vision_drift_media import CANVAS, WHITE, TEAL, RUST, SOFT, LINE, png, label, percent

SIZE = (1440,1040)
ROWS = ("A","Discs","Cursor")
CASES = [792,1152,180,612]  # first lit blocked, lit overlap, unlit blocked and lit clear boards
TITLES = ("Truth","Original","1×","0.1×","0.01×")


def clips(out,arms):
    folder = out/"pixels"
    atlas = {}
    with np.load(folder/"examples.npz") as f:
        for world in ROWS[:2]:
            atlas[world] = {"Truth":f[world+"_future"],"History":f[world+"_history"]}
            for name in arms:
                with np.load(folder/f"{world}_{name}.npz") as a:
                    for kind in ("forecast","optical"):
                        atlas[world][name+kind] = a[kind+"_samples"]
    atlas["Cursor"] = {"Truth":boardvision.samples()["target"][CASES]}
    for name in arms:
        with np.load(folder/f"Cursor_{name}.npz") as f:
            atlas["Cursor"][name] = f["frames"][CASES]
    return atlas


def gallery(out,summary,atlas):
    sprites = {}
    for world,items in atlas.items():
        sprites[world] = {}
        for key,frames in items.items():
            require(frames.shape == (4,24 if key=="History" else 4 if world=="Cursor" else 8,64,64)
                    and frames.dtype == np.uint8,"Bad examples")
            sprites[world][key] = png(frames.transpose(0,2,1,3).reshape(256,-1))
    template = Path(__file__).with_name("slow_vision.html.in").read_text()
    page = template.replace("__SCORES__",json.dumps(summary,separators=(",",":")))
    (out/"comparison.html").write_text(page.replace("__FRAMES__",json.dumps(sprites,separators=(",",":"))))


def panel(atlas,arms,step,idx,frame):
    image = Image.new("RGB",SIZE,CANVAS)
    d = ImageDraw.Draw(image)
    label(d,30,16,f"VM 00483     /     FIXED TRANSFORMER     /     OPEN {PROBES[idx]}     /     CURSOR CLIP {CASES[idx]}",19,TEAL)
    label(d,30,47,f"Vision learning rates after {step:,} updates",36)
    label(d,1070,53,"Scored frames" if frame is None else f"Future +{frame+1}   •   Board {frame//2+1}/4",23,TEAL)
    for col,name in enumerate(TITLES):
        label(d,284+229*col,105,name,24)
    for r,world in enumerate(ROWS):
        y = 143 + r*270
        d.rounded_rectangle((17,y,1422,y+263),16,fill=WHITE,outline=LINE)
        target = (6,7,3)[r] if frame is None else frame if r < 2 else frame//2
        label(d,35,y+32,("Letters","Discs","Cursor")[r],30,TEAL)
        label(d,35,y+86,"Forecast" if r<2 else "Reconstruction",21)
        label(d,35,y+156,("A at +7","Food at +8","Exact clips")[r],22)
        label(d,35,y+193,("14,336 glyphs","2,048 targets","1,224 clips")[r],20,SOFT)
        for col,name in enumerate(("Truth","Original",f"Both{step}",f"Tenth{step}",f"Hundredth{step}")):
            x = 271+229*col
            if col and name not in arms:
                label(d,x,y+93,"Stopped at 500",22,RUST)
                continue
            source = name if r==2 or col==0 else name+"forecast"
            arr = atlas[world][source][idx,target]
            image.paste(Image.fromarray(arr).resize((206,206),Image.Resampling.NEAREST),(x,y+10))
            score = "Reference"
            if col:
                row = arms[name]
                score = percent(row[world]["forecast"]) if r<2 else str(row["cursor"]["exact_clips"])+" / 1,224"
            label(d,x+16,y+222,score,22,SOFT if not col else TEAL)
    label(d,30,960,"One example per row. Scores pool all open cases at the indicated horizons and whole cursor clips.",21)
    label(d,30,998,"A and Discs forecasts use 24 observations. The separate cursor test reconstructs four static input frames.",20,SOFT)
    return image


def media(out):
    summary = json.loads((out/"summary.json").read_text())
    arms = summary["arms"]
    atlas = clips(out,arms)
    gallery(out,summary,atlas)
    pictures.fit(panel(atlas,arms,500,0,None),out/"images/forecast.png")
    (out/"videos").mkdir(exist_ok=True)
    target = out/"videos/forecast.mp4"
    stream = imageio_ffmpeg.write_frames(str(target),SIZE,fps=12,codec="libx264",
                                         quality=None,output_params=["-crf","12","-threads","2"])
    stream.send(None)
    try:
        for step in (500,3000):
            for idx in range(4):
                for frame in (*range(8),None):
                    rgb = panel(atlas,arms,step,idx,frame).tobytes()
                    for _ in range(12 if frame is None else 3):
                        stream.send(rgb)
    finally:
        stream.close()
    count,duration = imageio_ffmpeg.count_frames_and_secs(str(target))
    require(count==288 and abs(duration-24)<.01, "Video duration")
    print(count,"frames,",duration,"seconds. Rows use matched forecasts and independent board clips",CASES)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    media(**vars(parser.parse_args()))
