"""Task 00237. Compare three frozen checkpoints on identical four-frame inputs."""
import argparse
from base64 import b64encode
from dataclasses import dataclass
import io
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
import duration_train as D
from printed_check import reconstruct
from printed_media import LENGTH, TEAL, streams
import readme_images as R
from slow_switch import BG, CARD, DIM, GOLD, INK, label
from width_media import BRASS, detail, score


TICKS = D.SAVES[::2]
COLUMNS = ("Original", *(f"{t//1000}k updates" for t in TICKS))
SIZE = (1536, 960)
STILL = 15


@dataclass
class Scene:
    name: str
    clips: np.ndarray  # [original and reconstructions, frame, y, x]
    crops: list
    errors: list


def compare(name, frames, codecs):
    if frames.shape != (LENGTH, 64, 64) or frames.dtype != np.uint8 or len(codecs) != 3:
        raise ValueError("Expected 192 grayscale frames and three frozen models")
    predictions = [reconstruct(m, frames, 0) for m in codecs]
    crops = [detail(name, ref, t) for t, ref in enumerate(frames)]
    errors = [[score(ref, x[t]) for x in predictions] for t, ref in enumerate(frames)]
    return Scene(name, np.stack([frames, *predictions]), crops, errors)


def panels(image, scene, t, top, video=False):
    """Keep locator bars outside the pixels and use one input-defined crop per frame."""
    d = ImageDraw.Draw(image)
    side, pitch, gap = (320, 376, 44) if video else (192, 232, 14)
    s = side//64
    x, y = scene.crops[t]
    color, ink = (GOLD, INK) if video else (BRASS, R.INK)
    for j, (frame, title) in enumerate(zip(scene.clips[:, t], COLUMNS, strict=True)):
        mid = image.width//2 + (2*j-3)*pitch//2
        left = mid-side//2
        label(d, mid, top-(38 if video else 24), title, 26 if video else 17,
              TEAL if j and video else ink, True, "mm")
        image.paste(tile(frame, side), (left, top))
        image.paste(tile(frame[y:y+16, x:x+16], side), (left, top+side+gap))
        d.rectangle((left+s*x, top-2*s, left+s*(x+16)-1, top-s-1), fill=color)
        d.rectangle((left-2*s, top+s*y, left-s-1, top+s*(y+16)-1), fill=color)
        value = scene.errors[t][j-1] if j else "Edge RMSE"
        label(d, mid, top+side*2+gap+(33 if video else 20), value,
              24 if video else 17, ink, True, "mm")


def sheet(scenes, path):
    image = Image.new("RGB", (960, 88+513*len(scenes)), R.SURFACE)
    d = ImageDraw.Draw(image)
    label(d, 20, 24, "Reconstruction   /   Longer training at 64 channels", 23, R.INK, True)
    label(d, 20, 55, "Frame 16 in each world.   Gold bars mark the 16 × 16 details.   "
          "Lower edge RMSE on the full frame is better.", 15, R.MUTED_INK)
    for i, scene in enumerate(scenes):
        y = 80+i*513
        d.line((20, y, 940, y), fill=R.GRID, width=2)
        label(d, 20, y+20, scene.name, 18, R.INK, True)
        panels(image, scene, STILL, y+74)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError(f"Oversized figure {path}")


def movie(scene):
    base = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(base)
    label(d, 32, 38, "Input reconstruction    /    "+scene.name, 35, INK, True)
    label(d, 32, 84, "64 channels    /    Four frames per clip    /    No forecasting", 22, DIM)
    label(d, 1504, 84, "Lower full-frame edge RMSE is better", 22, DIM, anchor="rm")
    d.line((32, 109, 1504, 109), fill=CARD, width=2)
    label(d, 768, 520, "Gold bars mark the same 16 × 16 detail in every column", 21, GOLD, anchor="mm")
    for t in range(LENGTH):
        image = base.copy()
        d = ImageDraw.Draw(image)
        label(d, 1504, 38, f"Frame {t+1} of {LENGTH}", 28, GOLD, True, "rm")
        panels(image, scene, t, 178, video=True)
        d.rectangle((32, 933, 1503, 937), fill=CARD)
        d.rectangle((32, 933, 31+1472*(t+1)//LENGTH, 937), fill=TEAL)
        yield image.tobytes()


def video(scenes, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.mp4")
    writer = imageio_ffmpeg.write_frames(str(temp), SIZE, fps=12, codec="libx264", quality=None,
                                        output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for scene in scenes:
            for frame in movie(scene):
                writer.send(frame)
    finally:
        writer.close()
    temp.replace(path)


def strip(frames):
    """One lossless 12 by 16 contact sheet per column for offline frame inspection."""
    pixels = frames.reshape(16, 12, 64, 64).transpose(0, 2, 1, 3).reshape(1024, 768)
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, "PNG")
    return b64encode(data.getvalue()).decode("ascii")


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Visual training · Frame comparison</title>
<style>
:root { color-scheme:dark; --gold:#ffce71; --mint:#54e5bd }
body { max-width:1040px; margin:auto; padding:24px 4%; color:#f4f8fc; background:#101923;
       font:16px/1.45 system-ui,sans-serif; font-variant-numeric:tabular-nums }
h1 { font-size:clamp(24px,4vw,36px); line-height:1.2; margin:0 }
p { max-width:82ch; color:#c3d1de; margin:12px 0 }
button,select { font:inherit; padding:6px 12px; min-height:44px; background:#203343;
                color:inherit; border:1px solid #50687a; border-radius:8px; cursor:pointer }
button:disabled { opacity:.45; cursor:default }
button[aria-pressed=true] { color:var(--mint); border-color:currentColor }
input { accent-color:var(--mint); cursor:pointer }
select { flex:auto }
label { display:flex; align-items:center; min-height:44px; gap:5px; cursor:pointer }
input[type=checkbox] { width:19px; height:19px }
.controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:14px 0 }
.scrub { position:sticky; top:0; z-index:1; background:#101923; padding:4px 0 }
#slider { flex:1; min-width:70px; height:34px }
output,summary { color:var(--gold); font-weight:600 }
#scroll,#print { overflow:auto }
#views { display:grid; grid-template-columns:repeat(4,1fr); gap:16px; padding:4px 6px }
#views.large { min-width:1504px }
figure { margin:0; text-align:center; min-width:0; color:var(--mint); font-weight:600 }
figure:first-child,footer { color:#eef3f8 }
canvas { width:100%; height:auto; display:block; image-rendering:pixelated }
.full { position:relative; margin:14px 0 10px }
.full::before,.full::after { content:''; position:absolute; background:var(--gold) }
.full::before { top:-6px; height:3px; width:25%; left:var(--x) }
.full::after { left:-6px; width:3px; height:25%; top:var(--y) }
footer { margin-top:6px }
summary { cursor:pointer; padding:14px 0 }
details { border-top:1px solid #425263; margin-top:18px }
#print img { display:block; width:100%; cursor:zoom-in }
#print img.large { width:1920px; image-rendering:pixelated; cursor:zoom-out }
@media (max-width:680px) {
  #views { grid-template-columns:repeat(2,1fr) }
  #views.large { min-width:740px }
  .controls { font-size:15px }
}
</style>
<h1>Does longer training sharpen edges?</h1>
<p>Compare the same input after 40k, 60k and 80k training updates. Each reconstruction
uses a real four-frame clip and 64 channels per location.</p>
<section id="viewer" hidden>
<div class="controls">
<select id="world" aria-label="World"></select>
<button id="zoom" aria-pressed="false">Zoom in</button>
<label><input type="checkbox" id="error">Show absolute error × 4</label>
</div>
<div class="controls scrub">
<button id="prev" aria-label="Previous frame">−1</button>
<input id="slider" type="range" aria-label="Frame" min="1" max="192" value="16">
<button id="next" aria-label="Next frame">+1</button>
<output id="frame" for="slider"></output>
</div>
<p>Gold bars locate each 16 × 16 detail. Edge RMSE uses the full frame. Lower is better.</p>
<p id="legend" hidden>The original stays visible. The other columns show four times the absolute
pixel difference, capped at white. Scores still refer to the reconstructions.</p>
<div id="scroll"><div id="views"></div></div>
</section>
<details open>
<summary>Frame 16 in all three worlds</summary>
<div id="print"><img alt="Matched comparisons of Breakout, Discs and printed Shakespeare"
src="data:image/png;base64,STILL_DATA"></div>
</details>
<script type="application/json" id="data">CLIP_DATA</script>
<script>
const el = id => document.getElementById(id);
const data = JSON.parse(el('data').textContent);
const world = el('world'), slider = el('slider'), views = el('views');
const rows = data.scenes.map((scene, i) => {
  world.add(new Option(scene.name, i));
  return scene.images.map(src => {
    const img = new Image();
    img.src = 'data:image/png;base64,' + src;
    return img;
  });
});
const panels = data.columns.map(name => {
  const item = document.createElement('figure');
  item.innerHTML = '<figcaption></figcaption><div class="full"><canvas width="64" height="64"></canvas></div>'
    + '<canvas width="16" height="16"></canvas><footer></footer>';
  item.firstChild.textContent = name;
  views.append(item);
  return item;
});
function show() {
  const t = slider.valueAsNumber - 1, i = world.selectedIndex, scene = data.scenes[i];
  const [x,y] = scene.crops[t];
  views.style.setProperty('--x', x*100/64 + '%');
  views.style.setProperty('--y', y*100/64 + '%');
  el('frame').textContent = 'Frame ' + (t+1) + ' of 192';
  el('prev').disabled = t === 0;
  el('next').disabled = t === 191;
  el('legend').hidden = !el('error').checked;
  let ref;
  panels.forEach((item,j) => {
    const [full,detail] = item.querySelectorAll('canvas');
    const ctx = full.getContext('2d', {willReadFrequently:true});
    ctx.drawImage(rows[i][j], t%12*64, Math.floor(t/12)*64, 64, 64, 0, 0, 64, 64);
    if (el('error').checked) {
      const pixels = ctx.getImageData(0,0,64,64);
      if (!j) ref = pixels.data;
      else {
        for (let k=0; k<pixels.data.length; k++) {
          if (k%4!==3) pixels.data[k] = 4*Math.abs(pixels.data[k]-ref[k]);
        }
        ctx.putImageData(pixels,0,0);
      }
    }
    detail.getContext('2d').drawImage(full,x,y,16,16,0,0,16,16);
    item.lastChild.textContent = j ? scene.errors[t][j-1] : 'Edge RMSE';
  });
}
world.onchange = slider.oninput = el('error').onchange = show;
el('prev').onclick = () => {slider.stepDown(); show()};
el('next').onclick = () => {slider.stepUp(); show()};
el('zoom').onclick = e => {
  const large = views.classList.toggle('large');
  e.target.setAttribute('aria-pressed', String(large));
  e.target.textContent = large ? 'Zoom out' : 'Zoom in';
};
document.querySelector('#print img').onclick = e => e.target.classList.toggle('large');
Promise.all(rows.flat().map(img => img.decode())).then(() => {
  show();
  el('viewer').hidden = false;
  document.querySelector('details').open = false;
});
</script>
</html>
"""


def gallery(scenes, still, path):
    rows = [dict(name=s.name, images=[strip(c) for c in s.clips],
                 crops=s.crops, errors=s.errors) for s in scenes]
    data = json.dumps(dict(columns=COLUMNS, scenes=rows), separators=(",", ":"))
    html = HTML.replace("STILL_DATA", b64encode(still.read_bytes()).decode("ascii"))
    path.write_text(html.replace("CLIP_DATA", data), encoding="utf-8")


def render(out, tapes, corpus):
    models = [D.load(out, tick, "cpu") for tick in TICKS]
    scenes = [compare(name, frames, models) for name, frames in streams(tapes, corpus)]
    still = out / "images/duration.png"
    sheet(scenes, still)
    gallery(scenes, still, out / "comparison.html")
    video(scenes, out / "videos/duration.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "tapes", "corpus"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
