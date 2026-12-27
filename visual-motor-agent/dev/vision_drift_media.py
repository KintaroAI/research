"""vm482. Fixed first origin from each open recording, with real decoded pixels."""
import argparse
from base64 import b64encode
import io
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import readme_images as R
from vision_drift import ARMS, PROBES, TICKS, endpoint, require

SIZE = (1536, 944)
KINDS = ("forecast", "optical")
INK, SOFT, TEAL, RUST = "#183440", "#47616b", "#006854", "#963d18"
CANVAS, WHITE, LINE = "#eff3f4", "#ffffff", "#cedcdb"
CAPTIONS = ("Last input", "True future", "Old forecast", "New forecast", "Old reconstruction", "New reconstruction")


def clips(out):
    folder = out/"pixels"
    with np.load(folder/"examples.npz") as f:
        result = {world: dict(history=f[world+"_history"], truth=f[world+"_future"]) for world in ("A","Discs")}
    for world, record in result.items():
        for name in ARMS:
            with np.load(folder/f"{world}_{name}.npz") as f:
                for key in KINDS:
                    a = f[key+"_samples"]
                    require(a.shape == (4,8,64,64) and a.dtype == np.uint8, "Changed display frames")
                    record[name+key] = a
    return result


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer,"PNG")
    return "data:image/png;base64,"+b64encode(buffer.getvalue()).decode("ascii")


def gallery(out, report, samples):
    images = {}
    for world, record in samples.items():
        images[world] = {}
        for name, frames in record.items():
            # Grayscale sprite, one recording per row and one frame per column.
            sprite = frames.transpose(0,2,1,3).reshape(256,-1)
            images[world][name] = png(sprite)
    source = Path(__file__).with_name("vision_drift.html.in").read_text()
    source = source.replace("__RESULTS__", json.dumps(report, separators=(",",":")))
    page = source.replace("__FRAMES__", json.dumps(images, separators=(",",":")))
    (out/"comparison.html").write_text(page, encoding="utf-8")


def label(painter, x, y, message, size=22, color=INK):
    painter.text((x,y), message, fill=color, font=ImageFont.truetype(R.FONT,size))


def percent(d):
    return f"{100*d['hits']/d['n']:.2f}%"


def panel(samples, report, idx, step, frame=None):
    im = Image.new("RGB",SIZE,CANVAS)
    draw = ImageDraw.Draw(im)
    label(draw, 35, 22, "VM 00482     /     FIXED TRANSFORMER     /     OPEN "+str(PROBES[idx]), 21, TEAL)
    label(draw, 35, 57, f"After {step:,} updates to vision on cursor boards", 39)
    tick = f"Frame +{frame+1}" if frame is not None else "Scored frames"
    label(draw, 1230, 65, tick, 28, TEAL)
    name = "Both"+str(step)
    for row, (world, rec) in enumerate(samples.items()):
        title = "A   /   correct letter at +7" if world == "A" else "Discs   /   food within two pixels at +8"
        target = endpoint(world) if frame is None else frame
        d = report[world]["arms"]
        y = 130 + row*360
        draw.rounded_rectangle((25,y,1510,y+340),radius=18,fill=WHITE,outline=LINE)
        label(draw,42,y+13,title,23)
        for i, (key,color) in enumerate(zip(KINDS,(RUST,TEAL),strict=True)):
            text = ("Forecast" if i==0 else "Reconstruction")+"   "+percent(d["Original"][key])+" → "+percent(d[name][key])
            label(draw,581+i*433,y+13,text,22,color)
        sources = ["history","truth","Originalforecast",name+"forecast","Originaloptical",name+"optical"]
        for j,(caption,key) in enumerate(zip(CAPTIONS,sources,strict=True)):
            x = 43+243*j
            color = RUST if j==3 else TEAL if j==5 else SOFT
            label(draw,x,y+57,caption,20,color)
            tile = Image.fromarray(rec[key][idx,-1 if key == "history" else target])
            im.paste(tile.resize((226,226),Image.Resampling.NEAREST),(x,y+94))
    label(draw,35,865,"Forecasts use the previous 24 frames. Reconstructions see the true future. The Transformer never changes.",22)
    label(draw,35,902,"Percentages use every open case at +7 or +8. Images show one case per recording, starting at age zero for letters.",20,SOFT)
    return im


def media(out):
    (out/"videos").mkdir(exist_ok=True)
    report = json.loads((out/"summary.json").read_text())
    samples = clips(out)
    gallery(out,report,samples)
    R.fit(panel(samples,report,0,500),out/"images"/"forecast.png")
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12,codec="libx264",
                                        quality=None,output_params=["-crf","12","-threads","2"])
    stream.send(None)
    try:
        for step in TICKS:
            for i in range(4):
                for h in range(8):
                    rgb = panel(samples,report,i,step,h).tobytes()
                    for _ in range(9 if h==7 else 3):
                        stream.send(rgb)
    finally:
        stream.close()
    info = imageio_ffmpeg.count_frames_and_secs(str(out/"videos"/"forecast.mp4"))
    require(info[0]==360 and abs(info[1]-30)<.1, str(info))
    print("Wrote 360 frames, 30 seconds and 4 open examples per world at each snapshot.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    media(**vars(parser.parse_args()))
