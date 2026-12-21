"""Matched Page and Hold7 forecasts on four preselected open recordings."""
import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import folio_data as D
from folio_media import (BG, BLANK, CARD, CASES, Clip, DIM, GOLD, GREEN, INK, PANEL_NAMES,
                         RED, label, read, strip, symbol, tile)
import readme_images as R

SIZE = (1664, 896)
END = 48000


class Sample(NamedTuple):
    recording: int
    history: np.ndarray
    actual: Clip
    optical: Clip
    forecasts: dict

    def panels(self):
        return self.actual, self.optical, self.forecasts[END]


def scan(frames):
    if frames.shape != (8, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected eight uint8 pages")
    ids, clear = read(frames.repeat(16, axis=0), np.tile(np.arange(16), 8), 16)
    return Clip(frames, ids.reshape(8, 16), clear.reshape(8, 16))


def load(out, previous, corpus):
    from held_data import exam
    rows = list(CASES)
    old = D.exam("Page", corpus)
    base = {k: old[k][rows] for k in ("recordings", "starts", "history", "future", "truth")}
    del old
    held = exam(corpus)
    for k in ("recordings", "starts"):
        np.testing.assert_array_equal(base[k], held[k][rows])
    np.testing.assert_array_equal(base["truth"][:, 0], held["truth"][rows])

    def archive(name):
        a = np.load(previous/"Page"/name, mmap_mode="r")
        b = np.load(out/"Hold7"/name, mmap_mode="r")
        if (a.shape != (512, 32, 64, 64) or b.shape != (7, 512, 8, 64, 64)
                or a.dtype != np.uint8 or b.dtype != np.uint8):
            raise ValueError(f"Wrong dimensions or dtype in {name}")
        return np.concatenate((a[rows, :8][None], b[:, rows]))

    optical = archive("optical.npy")
    forecasts = {t: archive(f"forecast_{t}.npy") for t in D.SAVES}
    examples = []
    for n, i in enumerate(rows):
        samples = []
        for j in range(8):
            history = base["history"][n] if not j else held["history"][j-1, i]
            future = base["future"][n, :8] if not j else held["future"][j-1, i]
            actual = scan(future.copy())
            if j:
                np.testing.assert_array_equal(history[-1], base["history"][n, -1])
                np.testing.assert_array_equal(future[6], base["future"][n, 0])
                np.testing.assert_array_equal(future[7-j], base["future"][n, 0])
            samples.append(Sample(int(base["recordings"][n]), history.copy(), actual,
                                  scan(optical[j, n]), {t: scan(a[j, n]) for t, a in forecasts.items()}))
        examples.append(samples)
    return examples


def score(sample, clip, t):
    hits = sample.actual.ids[t] == clip.ids[t]
    return int(hits.sum()), int((hits & clip.clear[t]).sum())


def timing(p):
    """12 fps. Hold both the onset and the common comparison, even if they coincide."""
    return list(range(-23, 1))+[h for h in range(1, 9)
                                for _ in range(4+12*(h == 7-p)+16*(h == 7))]


def stage(p, h):
    if h < 7-p:
        return "Still visible"
    if h > 13-p:
        return "Following page"
    return "New page"


def frame(example, p, h):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 42, "One tick or seven per page?", 34, INK, True)
    label(d, 1640, 42, f"Recording {example[0].recording}    /    48k training ticks    /    Phase {p}",
          22, GOLD, True, "rm")
    label(d, 24, 97, "The two models see 24 frames and forecast the same 16 new characters.",
          22, DIM)
    d.line((24, 128, 1640, 128), fill=CARD, width=2)
    d.line((832, 150, 832, 697), fill=CARD, width=2)
    for a, s in enumerate((example[0], example[p+1])):
        x = 24+832*a
        label(d, x, 172, "Hold7    /    Seven ticks" if a else "Page    /    One tick", 24, INK, True)
        subtitle = (f"Last page    /    {p+1} of 7 ticks in view" if a else "A new page every tick")
        if h > 0:
            subtitle = f"+{h}    /    {stage(p,h)}" if a else "+1    /    New page"
        label(d, x+784, 172, subtitle, 21, GOLD, True, "rm")
        if h <= 0:
            im.paste(tile(s.history[23+h], 384), (x, 220))
            label(d, x+402, 242, f"Observation {h+24} of 24", 22, INK, True)
            for k in range(24):
                xx, yy = x+402+64*(k%6), 291+72*(k//6)
                d.rectangle((xx, yy, xx+59, yy+59), fill=CARD)
                if k <= h+23:
                    im.paste(tile(s.history[k], 60), (xx, yy))
                if k == h+23:
                    d.rectangle((xx-2, yy-2, xx+61, yy+61), outline=GOLD, width=2)
            continue
        t = h-1 if a else 0
        for j, (name, c) in enumerate(zip(PANEL_NAMES, s.panels())):
            xx = x+264*j
            label(d, xx+128, 233, name, 21, INK, True, "mm")
            im.paste(tile(c.pixels[t], 256), (xx, 262))
            if j:
                hits, clear = score(s, c, t)
                line = f"{hits}/16 hits    ·    {clear} clear"
            else:
                line = "Target in this frame"
            label(d, xx+128, 555, line, 18, DIM, True, "mm")
            for k, code in enumerate(c.ids[t]):
                y = 603+42*(k//8)
                col = xx+16+32*(k%8)
                color = INK if not j else GREEN if code == s.actual.ids[t, k] else RED
                d.rounded_rectangle((col-14, y-18, col+14, y+18), 4, fill=CARD)
                label(d, col, y, symbol(code, True), 22, color, True, "mm")
    onset = 7-p
    label(d, 24, 739, f"Hold7    /    First new page at +{onset}    /    Compare at +7", 22, GOLD, True)
    for k in range(1, 9):
        x = 856+99*(k-1)
        d.rounded_rectangle((x, 710, x+91, 767), 6, fill=GOLD if h == k else CARD)
        label(d, x+46, 739, f"+{k}", 21, BG if h == k else INK, True, "mm")
        if stage(p, k) == "New page":
            d.rectangle((x, 772, x+91, 777), fill=GREEN)
    label(d, 24, 803, "The green line marks the first unseen page. At +7 the target always matches Page +1.",
          20, INK)
    label(d, 24, 852, "Reconstruction uses true clips. Forecasts use only the past and predict eight frames together.",
          19, DIM)
    label(d, 1640, 852, "_   Space     ↵   Newline     ·   Blank", 19, DIM, anchor="rm")
    return im


def still(example, path):
    im = Image.new("RGB", (960, 1136), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 20, 32, "When does the new page arrive?", 25, R.INK, True)
    label(d, 20, 72, f"Recording {example[0].recording}    /    48k ticks    /    One target of 16 characters",
          17, R.MUTED_INK)
    for row, index in enumerate((0, 1, 4, 7)):
        y = 163+228*row
        s = example[index]
        onset = 8-index if index else 1
        final = 7 if index else 1
        title = f"Hold7    /    Phase {index-1}    /    First new page at +{onset}" if index else "Page    /    A new page every tick"
        label(d, 20, y-49, title, 18, R.INK, True)
        panels = [("Last input", None, 0), ("Actual", s.actual, final),
                  (f"Rebuilt +{final}", s.optical, final), (f"Onset +{onset}", s.forecasts[END], onset),
                  (f"Forecast +{final}", s.forecasts[END], final)]
        for j, (name, clip, h) in enumerate(panels):
            x = 36+190*j
            label(d, x+64, y-19, name, 15, R.MUTED_INK, True, "mm")
            im.paste(tile(clip.pixels[h-1] if clip else s.history[-1], 128), (x, y))
            if j >= 2:
                hits, clear = score(s, clip, h-1)
                label(d, x+64, y+146, f"{hits}/16 hits · {clear} clear", 14, R.INK, anchor="mm")
        d.line((20, y+165, 940, y+165), fill=R.GRID, width=2)
    label(d, 20, 1039, "The phase counts extra ticks already spent on the last input page. Onset is the first forecast of the new page.",
          15, R.INK)
    label(d, 20, 1075, "Rebuilt uses the true future clip. The final column compares Page +1 and Hold7 +7 on the same characters.",
          15, R.INK)
    label(d, 20, 1111, "Each hit matches a glyph. Clear hits also require a close pixel match.", 15, R.MUTED_INK)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Figure exceeds 200 kB")


def gallery(examples, path):
    def pack(s):
        clips = (s.actual, s.optical, *s.forecasts.values())
        return dict(rec=s.recording, history=strip(s.history),
                    clips=[dict(image=strip(c.pixels), ids=c.ids.tolist(), clear=c.clear.tolist()) for c in clips])

    data = dict(examples=[[pack(s) for s in ex] for ex in examples], ticks=D.SAVES,
                letters=[symbol(i, True) for i in range(BLANK+1)])
    path.write_text(HTML.replace("PAYLOAD", json.dumps(data, separators=(",", ":"))), encoding="utf-8")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>One tick or seven per page?</title>
<style>
*{box-sizing:border-box}body{background:#101923;color:#f4f8fc;font:16px/1.4 system-ui;margin:auto;padding:12px;max-width:1450px}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(24px,3vw,32px)}h2{font-size:20px}h3{font-size:clamp(12px,1.4vw,16px)}
p{color:#bdd0e0}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:10px 0}
select,button{border-radius:5px;color:inherit;font:inherit;background:#233749;border:1px solid #57738c;padding:6px}
input,select,button{cursor:pointer}input{flex:1;min-width:140px;accent-color:#ffd16f}button:hover{border-color:#54e5bd}
main,section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
section{grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;text-align:center}
article{background:#192734;padding:12px;border-radius:10px;margin-bottom:12px}
canvas{display:block;width:100%;image-rendering:pixelated}
code{display:block;white-space:pre;font-size:clamp(15px,1.5vw,20px);letter-spacing:.16em;margin:8px auto;color:#54e5bd}
small{color:#bdd0e0}output,b{color:#ffce71}main.big{grid-template-columns:1fr}
.observed section{grid-template-columns:minmax(0,300px);justify-content:center}
@media(max-width:980px){main{grid-template-columns:1fr}}@media(max-width:540px){
body,article{padding:6px}nav{gap:6px}input{flex-basis:100%;order:-1}main.big section{grid-template-columns:1fr}
small{font-size:12px}code{font-size:14px;letter-spacing:.06em}}
</style><h1>One tick or seven per page?</h1>
<p>Both models see 24 inputs and forecast eight frames together. Compare Page +1 with Hold7 +7 on the same
16 unseen characters. The phase counts extra ticks already spent on the last input page.</p>
<nav><label>Recording <select id="rec"></select></label><label>Training ticks <select id="tick"></select></label>
<label>Phase <select id="phase"></select></label><button id="zoom">Enlarge</button><output id="status">Preparing frames…</output></nav>
<nav><button id="past">Inputs</button><input type="range" id="time" min="-23" max="8" value="7" aria-label="Hold7 frame">
<button id="first">+1</button><button id="onset">Onset</button><button id="target">Compare +7</button>
<button id="last">+8</button></nav><main></main>
<p>Only the reconstruction sees real future clips. The forecast uses the past alone.
Read each 4 × 4 page left to right. The two lines below it show the 16 glyphs in order.
<b>_</b> means space, <b>↵</b> means newline and <b>·</b> means blank.</p>
<p>Hits count matches in the displayed frame. Clear hits also require a close pixel match.
Only the first new page counts toward the comparison. At +1 only phase 6 has reached that page.</p>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=q=>document.querySelector(q),data=JSON.parse($('#data').textContent),ready=[];
function decode(src){const im=new Image();im.src='data:image/png;base64,'+src;ready.push(im.decode());return im}
data.examples.forEach((ex,i)=>{
 $('#rec').add(new Option(ex[0].rec,i));
 ex.forEach(s=>{s.history=decode(s.history);s.clips.forEach(c=>c.image=decode(c.image))});
});
for(let p=0;p<7;p++)$('#phase').add(new Option(p,p));
data.ticks.forEach((t,i)=>$('#tick').add(new Option(t?t/1000+'k':'0',i)));
$('#rec').value=1;$('#tick').value=4;$('#phase').value=3;
const views=['Page','Hold7'].map(name=>{
 const a=document.createElement('article');$('main').append(a);a.innerHTML='<h2></h2><section></section>';
 const cols=['Actual','Reconstruction','Forecast'].map(title=>{
  const el=document.createElement('div');a.querySelector('section').append(el);
  el.innerHTML='<h3>'+title+'</h3><canvas width="64" height="64"></canvas><code></code><small></small>';
  return el;
 });return {a,cols,name}
});
function show(){
 const h=+$('#time').value,p=+$('#phase').value,ex=data.examples[$('#rec').value];
 $('main').classList.toggle('observed',h<=0);
 $('#status').textContent=h<=0?'Observation '+(h+24)+' / 24':'New page begins at +'+(7-p);
 views.forEach(({a,cols,name},i)=>{
  const s=ex[i?p+1:0],t=h<=0?h+23:i?h-1:0;
  const stage=!i?'New page':h<7-p?'Still visible':h>13-p?'Following page':'New page';
  a.querySelector('h2').textContent=name+(h<=0?' · Input':' +'+(t+1)+' · '+stage);
  cols.forEach((el,j)=>{
   el.hidden=h<=0&&j>0;if(el.hidden)return;
   const c=s.clips[j===2?2+Number($('#tick').value):j],img=h<=0?s.history:c.image;
   el.querySelector('canvas').getContext('2d').drawImage(img,64*(t%8),64*Math.floor(t/8),64,64,0,0,64,64);
   const code=el.querySelector('code'),note=el.querySelector('small');
   if(h<=0){code.textContent='';note.textContent='';return}
   const letters=c.ids[t].map(k=>data.letters[k]);
   code.textContent=letters.slice(0,8).join('')+'\\n'+letters.slice(8).join('');
   const hits=c.ids[t].map((k,index)=>k===s.clips[0].ids[t][index]);
   note.textContent=j?hits.filter(Boolean).length+'/16 hits · '+hits.filter((v,k)=>v&&c.clear[t][k]).length+' clear':'Frame target';
  });
 });
}
function jump(h){$('#time').value=h;show()}
$('#past').onclick=()=>jump(-23);$('#first').onclick=()=>jump(1);$('#onset').onclick=()=>jump(7-Number($('#phase').value));
$('#target').onclick=()=>jump(7);$('#last').onclick=()=>jump(8);
$('#zoom').onclick=()=>{$('#zoom').textContent=$('main').classList.toggle('big')?'Fit':'Enlarge'};
Promise.all(ready).then(()=>{document.addEventListener('input',show);show()});
</script></html>"""


def render(out, previous, corpus):
    examples = load(out, previous, corpus)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    still(examples[1], out/"images"/"forecast.png")
    gallery(examples, out/"comparison.html")
    path = out/"videos"/"forecast.mp4"
    writer = imageio_ffmpeg.write_frames(str(path), SIZE, fps=12, codec="libx264", quality=None,
                                         output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for p in range(7):
            for h, repeats in groupby(timing(p)):
                rgb = frame(examples[p % len(examples)], p, h).tobytes()
                for _ in repeats:
                    writer.send(rgb)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "corpus"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
