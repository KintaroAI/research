"""Task 00239. Matched Char and Page observations, optical controls and forecasts."""
import argparse
from base64 import b64encode
import io
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
import folio_data as D
from printed_read import ALPHABET, BLANK, read
import readme_images as R
from slow_switch import BG, CARD, DIM, GOLD, INK, label
from twenty_media import PANEL


# Four fixed starts, one per recording. First Char cells are 8, 13, 0, 15.
CASES = (0, 129, 264, 395)
PANEL_NAMES = ("Actual", "Reconstruction", "Forecast")
SIZE = (1664, 1040)
GREEN, RED = "#54e5bd", "#ffac74"
TIMING = tuple(h for h in range(-23, 33) for _ in range(
    (5 if h % 4 == 0 else 1) if h <= 0 else {1: 25, 8: 13, 16: 13, 32: 17}.get(h, 1)))


class Clip(NamedTuple):
    pixels: np.ndarray
    ids: np.ndarray
    clear: np.ndarray


class Example(NamedTuple):
    arm: str
    recording: int
    start: int
    history: np.ndarray
    cells: np.ndarray
    actual: Clip
    optical: Clip
    forecasts: dict


def scan(frames, cells):
    """Read just the newly arriving cells in row-major order."""
    if (frames.shape != (32, 64, 64) or frames.dtype != np.uint8 or cells.shape not in ((32, 1), (32, 16))
            or cells.dtype.kind not in "iu" or np.any((cells < 0) | (cells > 15))):
        raise ValueError("Expected 32 frames and 1 or 16 target cells per frame")
    ids, clear = read(np.repeat(frames, cells.shape[1], axis=0), cells.ravel(), 16)
    return Clip(frames, ids.reshape(cells.shape), clear.reshape(cells.shape))


def samples(folder, arm, corpus, ticks):
    data = D.exam(arm, corpus)

    def subset(file):
        x = np.load(folder / file, mmap_mode="r", allow_pickle=False)
        if x.shape != (512, 32, 64, 64) or x.dtype != np.uint8:
            raise ValueError(f"Wrong movie format in {file}")
        return x[list(CASES)]

    optical = subset("optical.npy")
    movies = {t: subset(f"forecast_{t}.npy") for t in ticks}
    rows = []
    for j, i in enumerate(CASES):
        cells = data["cells"][i].copy()
        actual = scan(data["future"][i].copy(), cells)
        np.testing.assert_array_equal(actual.ids, data["truth"][i])
        rows.append(Example(arm, int(data["recordings"][i]), int(data["starts"][i]),
                            data["history"][i].copy(), cells, actual, scan(optical[j], cells),
                            {t: scan(x[j], cells) for t, x in movies.items()}))
    return rows


def load(out, corpus):
    # The endpoint alone suffices for the still and video. Show other saved pairs when available.
    ticks = [t for t in D.SAVES if t == 48000 or all((out/a/f"forecast_{t}.npy").is_file() for a in D.ARMS)]
    pairs = list(zip(*(samples(out/arm, arm, corpus, ticks) for arm in D.ARMS), strict=True))
    for c, p in pairs:
        if (c.start, c.recording) != (p.start, p.recording):
            raise ValueError("Unpaired test passages")
        np.testing.assert_array_equal(c.actual.ids[:, 0], p.actual.ids[:2].ravel())
    return pairs


def symbol(code, short=False):
    if code == BLANK:
        return "·" if short else "Blank"
    ch = ALPHABET[code]
    if short:
        return {" ": "_", "\n": "↵"}.get(ch, ch)
    return {" ": "Space", "\n": "Newline"}.get(ch, f"‘{ch}’")


def first_eight(clip, truth, n=8):
    match = clip.ids.ravel()[:n] == truth.ids.ravel()[:n]
    return int(match.sum()), int((match & clip.clear.ravel()[:n]).sum())


def triplet(sample):
    return sample.actual, sample.optical, sample.forecasts[48000]


def point(d, x, y, side, cell, color):
    r, c = divmod(int(cell), 4)
    xx, yy = x+side//8+c*side//4, y+side//8+r*side//4
    d.polygon([(xx-5, y-8), (xx+5, y-8), (xx, y-1)], fill=color)
    d.polygon([(x-8, yy-5), (x-8, yy+5), (x-1, yy)], fill=color)


def ribbon(d, sample, x, y, n, small=False):
    """Reveal the same n characters for both arms. Page's first eight are all in frame 1."""
    ink, dim = (R.INK, R.MUTED_INK) if small else (INK, DIM)
    ok, bad = ("#006b5d", "#a43d12") if small else (GREEN, RED)
    dy, pitch, left, right = (29, 24, 135, 379) if small else (44, 48, 225, 655)
    size = 14 if small else 19
    label(d, x, y, f"First {n} shared symbol"+("s" if n > 1 else ""), size, ink, True)
    label(d, x+right, y, "Hits", size, dim, True, "mm")
    label(d, x+right+pitch*2, y, "Clear", size, dim, True, "mm")
    for j, (name, video) in enumerate(zip(PANEL_NAMES, triplet(sample))):
        line = y+(j+1)*dy
        label(d, x, line, name, size, ink, True)
        for k in range(8):
            mid = x+left+k*pitch
            d.rounded_rectangle((mid-pitch//2+2, line-dy//2+2, mid+pitch//2-2, line+dy//2-2),
                                3, fill=R.GRID if small else CARD)
            if k < n:
                code = video.ids.ravel()[k]
                color = ink if not j else ok if code == sample.actual.ids.ravel()[k] else bad
                label(d, mid, line, symbol(code, True), size+2, color, True, "mm")
        if j:
            for k, count in enumerate(first_eight(video, sample.actual, n)):
                label(d, x+right+2*pitch*k, line, f"{count}/{n}", size, ink, True, "mm")


def observations(im, sample, x, pos):
    d = ImageDraw.Draw(im)
    label(d, x, 207, "Current observation", 21, DIM)
    label(d, x+401, 207, "History in reading order", 21, DIM)
    im.paste(tile(sample.history[pos], 384), (x, 230))
    for i in range(24):
        xx, yy = x+401+64*(i%6), 265+80*(i//6)
        if i <= pos:
            im.paste(tile(sample.history[i], 60), (xx, yy))
        else:
            d.rectangle((xx, yy, xx+59, yy+59), fill=CARD)
        if i == pos:
            d.rectangle((xx-2, yy-2, xx+61, yy+61), outline=GOLD, width=2)
    message = ("Earlier letters stay visible until the page clears." if sample.arm == "Char" else
               "Read each new page left to right, then top to bottom.")
    label(d, x, 662, message, 21, INK)
    count = 1 if sample.arm == "Char" else 16
    label(d, x, 711, f"New characters    {(pos+1)*count}     /    Observations    {pos+1}", 20, DIM)


def future(im, sample, x, h):
    d = ImageDraw.Draw(im)
    t = h-1
    cell = sample.cells[t, 0]
    row, col = divmod(int(cell), 4)
    for j, (name, clip) in enumerate(zip(PANEL_NAMES, triplet(sample))):
        xx = x+j*264
        label(d, xx+128, 200, name, 21, GREEN if j == 2 else INK, True, "mm")
        pixels = clip.pixels[t]
        im.paste(tile(pixels, 256), (xx, 226))
        point(d, xx, 226, 256, cell, GOLD)
        im.paste(tile(pixels[row*16:row*16+16, col*16:col*16+16], 96), (xx, 503))
        code = clip.ids[t, 0]
        match = clip.ids[t] == sample.actual.ids[t]
        label(d, xx+108, 517, symbol(code), 22, INK, True)
        value = ("Target" if j == 0 else "Miss" if not match[0] else
                 "Clear hit" if clip.clear[t, 0] else "Unclear hit")
        label(d, xx+108, 551, value, 18, GOLD if not j else GREEN if match[0] else RED, True)
        if j and sample.arm == "Page":
            label(d, xx+108, 585, f"{match.sum()}/16 on page", 16, DIM)
    label(d, x, 636, "Marked cell    /    "+("New symbol" if sample.arm == "Char" else "First symbol of this page"),
          19, GOLD)
    ribbon(d, sample, x, 706, min(h, 8))


def frame(pair, number, h):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 38, "One character or a full page?", 34, INK, True)
    label(d, 1640, 38, f"Example {number} of 4    /    Recording {pair[0].recording}    /    48k training ticks",
          22, GOLD, True, "rm")
    title = f"Observation {h+24} of 24" if h <= 0 else f"Forecast +{h} of 32 frames"
    label(d, 24, 92, title, 24, INK, True)
    note = ("Real inputs only" if h <= 0 else "Block 1    /    Eight frames predicted together" if h <= 8 else
            f"Block {(h-1)//8+1}    /    Continues from predicted codes")
    label(d, 1640, 92, note, 22, DIM, anchor="rm")
    d.line((24, 119, 1640, 119), fill=CARD, width=2)
    d.line((832, 136, 832, 873), fill=CARD, width=2)
    for a, sample in enumerate(pair):
        x = 24+832*a
        width = sample.cells.shape[1]
        label(d, x, 154, "Page    /    16 new characters" if a else "Char    /    One new character", 25, INK, True)
        if h <= 0:
            observations(im, sample, x, h+23)
        else:
            units = f"Characters +{(h-1)*width+1} to +{h*width}" if a else f"Character +{h}"
            label(d, x+784, 154, units, 21, GOLD, True, "rm")
            future(im, sample, x, h)
    if h <= 0:
        label(d, 24, 824, "The first target character is identical for both models. Page moves through the text 16 times faster.",
              22, GOLD)
    else:
        label(d, 24, 894, "The reconstruction uses real future clips. Only the forecast relies on the past.",
              18, DIM)
        label(d, 1640, 894, "_   Space      ↵   Newline      ·   Blank", 19, DIM, anchor="rm")
    for b in range(4):
        x = 24+b*408
        active = b*8 < h <= (b+1)*8
        d.rounded_rectangle((x, 930, x+391, 1016), 6, fill=PANEL)
        title = "Joint forecast" if not b else f"Rollout block {b+1}"
        label(d, x+16, 957, title, 18, GREEN if active else DIM, True)
        label(d, x+375, 957, f"+{8*b+1} to +{8*b+8}", 18, INK, True, "rm")
        for k in range(8):
            v = b*8+k+1
            left = x+16+k*45
            d.rectangle((left, 987, left+41, 999), fill=GOLD if v == h else GREEN if v < h else CARD)
    return im


def sheet(pair, path):
    im = Image.new("RGB", (960, 1308), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 20, 26, "How far does one forecast frame take us?", 24, R.INK, True)
    label(d, 20, 60, f"48k training ticks    /    Recording {pair[0].recording}    /    Each model observes 24 frames.",
          16, R.MUTED_INK)
    for a, sample in enumerate(pair):
        x = 20+a*480
        label(d, x, 102, "Page    /    16 new characters" if a else "Char    /    One new character", 18, R.INK, True)
        label(d, x, 138, "Last six observations", 14, R.MUTED_INK)
        for j, pixels in enumerate(sample.history[-6:]):
            im.paste(tile(pixels, 64), (x+j*74, 159))
        for idx, h in enumerate((1, 8, 16, 32)):
            y = 309+idx*207
            d.line((x, y-66, x+436, y-66), fill=R.GRID, width=2)
            at = f"Characters {(h-1)*16+1}–{h*16}" if a else f"Character {h}"
            label(d, x, y-48, f"Frame +{h}    /    {at}", 16, R.INK, True)
            phase = "Joint" if h <= 8 else f"Rollout {h//8}"
            label(d, x+436, y-48, phase, 14, R.MUTED_INK, True, "rm")
            for j, (name, clip) in enumerate(zip(PANEL_NAMES, triplet(sample))):
                xx = x+5+150*j
                label(d, xx+64, y-21, name, 14, R.MUTED_INK, anchor="mm")
                im.paste(tile(clip.pixels[h-1], 128), (xx, y))
                point(d, xx, y, 128, sample.cells[h-1, 0], "#a43d12")
        ribbon(d, sample, x, 1080, 8, True)
    label(d, 20, 1209, "Pointers mark the new Char symbol and the first Page symbol. Only the reconstruction sees the true clip.",
          15, R.INK)
    label(d, 20, 1245, "The first eight symbols span eight Char frames and one Page frame. Clear hits need a close pixel match.",
          15, R.INK)
    label(d, 20, 1281, "_   Space      ↵   Newline      ·   Blank", 15, R.MUTED_INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast comparison")


def video(pairs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.mp4")
    writer = imageio_ffmpeg.write_frames(str(temp), SIZE, fps=12, codec="libx264", quality=None,
                                         output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for number, pair in enumerate(pairs, 1):
            for h, repeats in groupby(TIMING):
                rgb = frame(pair, number, h).tobytes()
                for _ in repeats:
                    writer.send(rgb)
    finally:
        writer.close()
    temp.replace(path)


def strip(frames):
    """PNG sheet with eight lossless 64 × 64 panels per row."""
    pixels = frames.reshape(-1, 8, 64, 64).transpose(0, 2, 1, 3).reshape(-1, 512)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "PNG")
    return b64encode(buf.getvalue()).decode("ascii")


def gallery(pairs, path):
    ticks = list(pairs[0][0].forecasts)

    def payload(s):
        shots = [dict(image=strip(c.pixels), ids=c.ids.tolist(), clear=c.clear.tolist())
                 for c in (s.actual, s.optical, *(s.forecasts[t] for t in ticks))]
        return dict(arm=s.arm, start=s.start, recording=s.recording, history=strip(s.history),
                    cells=s.cells[:, 0].tolist(), shots=shots)

    data = dict(ticks=ticks, cases=[[payload(s) for s in pair] for pair in pairs],
                letters=[symbol(k, True) for k in range(BLANK+1)])
    path.write_text(HTML.replace("PAYLOAD", json.dumps(data, separators=(",", ":"))), encoding="utf-8")


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One character or a full page?</title>
<style>
*{box-sizing:border-box}body{background:#101a24;color:#f5f9fb;font:16px/1.4 system-ui,sans-serif;margin:0}
main{max-width:1460px;padding:16px;margin:auto}h1,h2,h3,p{margin:0 0 .5rem}h1{font-size:clamp(24px,3vw,32px)}
p,small{color:#bccee1}small{display:block;margin-bottom:8px}b,output{color:#ffd16f}
select,button{background:#233548;color:inherit;border:1px solid #59728c;border-radius:5px;font:inherit;padding:6px}
button,select,input{cursor:pointer}button:hover{border-color:#54e5bd}input{accent-color:#ffd16f}
nav,.scrub,header{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-bottom:10px}
nav{margin:14px 0}output{flex:1;min-width:235px}input{flex:1 1 200px;height:28px}header{justify-content:space-between}
h2{font-size:22px;margin:0}h3{font-size:clamp(12px,1.4vw,17px);font-weight:600}
.grid,.panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.panels{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;text-align:center}
article{padding:14px;border-radius:10px;background:#192736}article p{font-size:15px}section{min-width:0}
canvas{image-rendering:pixelated;display:block;width:100%;margin:auto}
.detail{width:50%;margin:8px auto}.verdict{font:14px/1.4 system-ui;min-height:42px}
code{display:block;color:#54e5bd;letter-spacing:.12em;margin-top:8px;font-size:clamp(13px,1.4vw,19px)}
.good{color:#54e5bd}.bad{color:#ffac74}footer{margin-top:16px}
.large .grid{grid-template-columns:minmax(0,1fr)}
.observed .panels{grid-template-columns:minmax(0,340px);justify-content:center}
@media(max-width:960px){.grid{grid-template-columns:minmax(0,1fr)}main{padding:10px}article{padding:10px}}
@media(max-width:520px){main,article{padding:6px}.panels{gap:4px}.verdict{font-size:12px}input{order:-1;flex-basis:100%}
.large .panels{grid-template-columns:minmax(0,1fr)}h3{font-size:12px}select,button{padding:5px}}
</style></head><body><main>
<h1>One character or a full page?</h1>
<p>Both models observe 24 frames. The first target character is identical. Page advances 16 times faster.
Only the reconstruction sees true future clips.</p>
<nav><select id="example" aria-label="Example"></select><button id="equal">Equal ticks</button>
<button id="letters">Equal characters</button><button id="zoom" aria-pressed="false">Enlarge</button>
<output id="title" for="time"></output></nav>
<div class="scrub"><button id="back" aria-label="Previous frame">−</button>
<input id="time" aria-label="Frame" type="range" min="-23" max="32" value="1">
<button id="next" aria-label="Next frame">+</button>
<button data-h="-23">Inputs</button><button data-h="1">+1</button><button data-h="8">+8</button>
<button data-h="16">+16</button><button data-h="32">+32</button></div>
<p id="status">Preparing embedded frames…</p><div class="grid"></div>
<footer><p>Each detail shows the new Char symbol or the first Page symbol. Each score counts new symbols only.
A clear hit requires a close match to the glyph. The reconstruction and forecast are decoded from separate clips.</p>
<p>At +8 and later, the bottom rows compare the first eight shared symbols.
Char needs eight frames to show these. Page shows all eight in its first two rows.
<b>_</b> means space, <b>↵</b> means newline and <b>·</b> means blank.</p>
<p>Equal ticks compares both at 48k world ticks. Equal characters compares the first 48k training
characters at 48k Char ticks and 3k Page ticks. Each model updates its weights 469 times per 500 ticks.</p></footer>
<noscript>Enable JavaScript to scrub these offline examples.</noscript>
</main><script type="application/json" id="data">PAYLOAD</script><script>
const $=s=>document.querySelector(s), data=JSON.parse($('#data').textContent), ready=[];
function unpack(src){
 const im=new Image();im.src='data:image/png;base64,'+src;ready.push(im.decode());return im;
}
data.cases.forEach((pair,i)=>{
 $('#example').add(new Option('Example '+(i+1)+' · '+pair[0].recording,i));
 for(const s of pair){s.history=unpack(s.history);s.shots.forEach(c=>c.image=unpack(c.image))}
});
$('#example').value='1';
const panels=data.cases[0].map((s,a)=>{
 const box=document.createElement('article');$('.grid').append(box);
 box.innerHTML='<header><h2>'+s.arm+'</h2><label>Training ticks <select></select></label></header>'+
               '<p></p><div class="panels"></div>';
 const select=box.querySelector('select');
 data.ticks.forEach(t=>select.add(new Option(t?t/1000+'k':'0',t)));select.value='48000';
 const col=['Actual','Reconstruction','Forecast'].map(name=>{
  const item=document.createElement('section');box.querySelector('.panels').append(item);
  item.innerHTML='<h3>'+name+'</h3><canvas width="64" height="64"></canvas>'+
   '<div class="scores"><canvas width="16" height="16" class="detail"></canvas>'+
   '<div class="verdict"></div><code></code><small></small></div>';
  return item;
 });
 return {select,col,p:box.querySelector('p')};
});
function draw(canvas,im,t,cell){
 const n=canvas.width, x=64*(t%8)+n*(cell%4), y=64*Math.floor(t/8)+n*Math.floor(cell/4);
 canvas.getContext('2d').drawImage(im,x,y,n,n,0,0,n,n);
}
function display(){
 const h=Number($('#time').value), t=h-1, visible=Math.min(8,h);
 $('.grid').classList.toggle('observed',h<=0);
 $('#back').disabled=h===-23;$('#next').disabled=h===32;
 $('#title').textContent=h<=0?'Observation '+(h+24)+' / 24':'Forecast +'+h+' / 32 · '+
       (h<=8?'First joint block':'Rollout block '+Math.ceil(h/8));
 $('#status').textContent=h<=0?'Real input frames in reading order.':
    'Bottom row · First '+visible+' shared '+(visible===1?'symbol':'symbols')+' · Hits and clear hits';
 data.cases[$('#example').value].forEach((s,a)=>{
  const {select,col,p}=panels[a], truth=s.shots[0].ids, width=a?16:1;
  p.textContent=(h<=0?'Observed characters · '+(h+24)*width:a?
    'Characters +'+(16*t+1)+' to +'+(16*h)+' · Detail at top left':'Character +'+h+' · Detail at cell '+(s.cells[t]+1));
  const shots=[s.shots[0],s.shots[1],s.shots[2+data.ticks.indexOf(Number(select.value))]];
  col.forEach((item,j)=>{
   item.hidden=h<=0 && j>0;if(item.hidden)return;
   item.querySelector('.scores').hidden=h<=0;
   if(!j)item.querySelector('h3').textContent=h<=0?'Observed':'Actual';
   const c=shots[j], canvas=item.querySelector('canvas');
   if(h<=0){draw(canvas,s.history,h+23,0);return}
   draw(canvas,c.image,t,0);draw(item.querySelector('.detail'),c.image,t,s.cells[t]);
   const match=c.ids[t].map((v,k)=>v===truth[t][k]), verdict=item.querySelector('.verdict');
   const result=!j?'Target':!match[0]?'Miss':c.clear[t][0]?'Clear hit':'Unclear hit';
   verdict.textContent=data.letters[c.ids[t][0]]+' · '+result;
   verdict.className='verdict '+(!j?'':match[0]?'good':'bad');
   if(a&&j)verdict.append(document.createElement('br'),match.filter(Boolean).length+'/16 on page');
   const ids=c.ids.flat().slice(0,visible), hit=ids.map((v,k)=>v===truth.flat()[k]);
   item.querySelector('code').textContent=ids.map(v=>data.letters[v]).join('');
   item.querySelector('small').textContent=j?hit.filter(Boolean).length+'/'+visible+' hits · '+
       hit.filter((v,k)=>v&&c.clear.flat()[k]).length+' clear':'Shared text';
  });
 });
}
function jump(h){$('#time').value=h;display()}
function compare(t){panels[0].select.value=48000;panels[1].select.value=t;display()}
$('#equal').onclick=()=>compare(48000);$('#letters').onclick=()=>compare(3000);
$('#letters').disabled=!data.ticks.includes(3000);
$('#zoom').onclick=()=>{const big=document.body.classList.toggle('large');
 $('#zoom').textContent=big?'Fit':'Enlarge';$('#zoom').setAttribute('aria-pressed',big)};
$('#back').onclick=()=>jump(Number($('#time').value)-1);$('#next').onclick=()=>jump(Number($('#time').value)+1);
document.querySelectorAll('[data-h]').forEach(b=>b.onclick=()=>jump(b.dataset.h));
Promise.all(ready).then(()=>{document.addEventListener('input',display);display()});
</script></body></html>
"""


def render(out, corpus):
    pairs = load(out, corpus)
    sheet(pairs[1], out/"images"/"forecast.png")
    gallery(pairs, out/"comparison.html")
    video(pairs, out/"videos"/"forecast.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    render(args.out, args.corpus)
