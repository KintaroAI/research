"""Tasks 00241–243. Show the same shuffled ring, its target and frozen forecasts."""
import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import (ALPHABET, BG, BLANK, CARD, Clip, DIM, GOLD, GREEN, INK,
                         RED, label, strip, symbol, tile)
from held_media import scan, stage, timing
import readme_images as R
import shift_data as D


# One fixed index in each quarter, independent of all scores.
CASES = (0, 33, 66, 99)
SAVES = (0, 3000, 12000, 24000, 48000)
SIZE = (1664, 960)
GLYPHS = np.array([ALPHABET.index(ch) for ch in D.LETTERS])
TRACK = ALPHABET.index("a")


class Readout(NamedTuple):
    pixels: np.ndarray
    ids: np.ndarray
    clear: np.ndarray
    direct: np.ndarray | None


class Scene(NamedTuple):
    test: str
    mode: str
    phase: int
    recording: int
    history: np.ndarray
    order: np.ndarray
    actual: Clip
    optical: Readout
    forecasts: dict

    @property
    def returning(self):
        return 54000 in self.forecasts

    def displayed(self):
        if self.returning:
            return [(0, "Before left"), (48000, "48k left"), (54000, "6k back right")]
        return [(48000, "48k forecast")]

    def panels(self, h):
        t = h-1
        panels = [("Last input", self.history[-1], self.order[-1]),
                  ("Actual", self.actual.pixels[t], self.actual.ids[t]),
                  ("Reconstruction", self.optical.pixels[t], self.optical.ids[t])]
        for tick, title in self.displayed():
            c = self.forecasts[tick]
            panels.append((title, c.pixels[t], c.ids[t]))
        return panels


def clip(pixels, direct):
    external = scan(pixels)
    if direct is None:
        return Readout(*external, None)
    if (direct.shape != (8, 16) or direct.dtype.kind not in "iu"
            or np.any((direct < 0) | (direct >= 16))):
        raise ValueError("Expected 16 direct letter IDs per frame")
    return Readout(*external, GLYPHS[direct])


def load(out):
    folder = out/"Run"
    info = json.loads((folder/"info.json").read_text())
    tests, mode, saves = tuple(info["tests"]), info["mode"], tuple(info["saves"])
    if (mode not in ("Pixels", "Symbols") or tests not in (("right",), ("right", "left"))
            or saves != SAVES+((50000, 54000) if len(tests) == 2 else ())):
        raise ValueError("Unexpected shift protocol")
    examples = {}
    for test in tests:
        ref = D.exam(test)

        def archive(name):
            with np.load(folder/f"{test}_{name}.npz", allow_pickle=False) as data:
                x = data["pixels"]
                if x.shape != (7, 128, 8, 64, 64) or x.dtype != np.uint8:
                    raise ValueError("Invalid image archive")
                direct = data["direct"] if mode == "Symbols" else None
                if direct is not None and direct.shape != (7, 128, 8, 16):
                    raise ValueError("Invalid symbol archive")
                return [[clip(x[p, i].copy(), None if direct is None else direct[p, i])
                         for i in CASES] for p in range(7)]

        optical = archive("optical")
        forecasts = {t: archive(f"forecast_{t}") for t in saves}
        examples[test] = []
        for p in range(7):
            group = []
            for n, i in enumerate(CASES):
                past, future = ref["history"][p, i], ref["future"][p, i]
                order = GLYPHS[past]
                actual = scan(D.render(future))
                np.testing.assert_array_equal(actual.ids, GLYPHS[future])
                np.testing.assert_array_equal(actual.ids[6], np.roll(order[-1], 1 if test == "right" else -1))
                np.testing.assert_array_equal(actual.ids[6-p], actual.ids[6])
                group.append(Scene(test, mode, p, int(ref["recordings"][i]), D.render(past), order,
                                   actual, optical[p][n], {t: a[p][n] for t, a in forecasts.items()}))
            examples[test].append(group)
    return examples


def ring(d, x, y, width, ids, ref=None, light=False):
    """Unfold a page in reading order. Row boundaries retain a small gutter."""
    pitch = width//16
    for k, code in enumerate(ids):
        mid = x+pitch*k+pitch//2
        r = pitch//2-1
        ink, fill = (R.INK, R.GRID) if light else (INK, CARD)
        if ref is not None:
            ink = GREEN if code == ref[k] else RED
        elif code == TRACK:
            ink, fill = BG, GOLD
        d.rounded_rectangle((mid-r+2*(k%4 == 0), y-19, mid+r-2*(k%4 == 3), y+19), 4, fill=fill)
        label(d, mid, y, symbol(code, True), min(23, pitch-3), ink, True, "mm")


def caption(s):
    return s.mode+"    /    Hits use the same 65-glyph reader on rendered pixels"


def frame(s, h):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 40, f"One step {s.test} every seven ticks", 32, INK, True)
    label(d, 1640, 40, f"{s.mode}    /    Recording {s.recording}    /    Phase {s.phase}", 22, GOLD, True, "rm")
    label(d, 24, 99, "Read across each row. The end of the last row joins the start of the first.", 22, DIM)
    label(d, 1640, 99, f"First shift at +{7-s.phase}    /    Compare at +7", 22, GOLD, True, "rm")
    d.line((24, 134, 1640, 134), fill=CARD, width=2)
    if h <= 0:
        i = 23+h
        label(d, 40, 184, f"Observation {i+1} of 24", 23, INK, True)
        im.paste(tile(s.history[i], 448), (40, 220))
        label(d, 550, 184, "Observed pages in order", 23, INK, True)
        for k in range(24):
            x, y = 550+136*(k%8), 224+145*(k//8)
            if k <= i:
                im.paste(tile(s.history[k], 128), (x, y))
            else:
                d.rectangle((x, y, x+127, y+127), fill=CARD)
            if k == i:
                d.rectangle((x-3, y-3, x+130, y+130), outline=GOLD, width=3)
        label(d, 40, 742, "Follow the letter a", 22, INK, True)
        ring(d, 384, 742, 1216, s.order[i])
        label(d, 40, 843, "The model uses the 24 observed frames to predict eight frames together.", 23, DIM)
        return im
    name = {"Still visible": "Unchanged page", "New page": "First shift", "Following page": "Second shift"}
    label(d, 24, 176, f"Forecast +{h}    /    {name[stage(s.phase, h)]}", 24, GOLD, True)
    for k in range(1, 9):
        x = 856+99*(k-1)
        d.rounded_rectangle((x, 153, x+91, 198), 5, fill=GOLD if h == k else CARD)
        label(d, x+46, 175, f"+{k}", 20, BG if h == k else INK, True, "mm")
        if stage(s.phase, k) == "New page":
            d.rectangle((x, 202, x+91, 207), fill=GREEN)
    side, pitch = (256, 272) if s.returning else (320, 400)
    panels = s.panels(h)
    target = panels[1][2]
    for j, (title, pixels, ids) in enumerate(panels):
        x = (SIZE[0]-(len(panels)-1)*pitch-side)//2+pitch*j
        label(d, x+side//2, 254, title, 22, INK, True, "mm")
        im.paste(tile(pixels, side), (x, 287))
        if j >= 2:
            c = s.optical if j == 2 else s.forecasts[s.displayed()[j-3][0]]
            hits = ids == target
            value, color = f"{hits.sum()}/16 hits · {(hits & c.clear[h-1]).sum()} clear", GREEN
            if c.direct is not None:
                label(d, x+side//2, 659, f"{(c.direct[h-1] == target).sum()}/16 direct", 18, DIM, anchor="mm")
        else:
            value, color = f"‘a’ in cell {int(np.flatnonzero(ids == TRACK)[0])+1}", GOLD
        label(d, x+side//2, 626, value, 20, color, True, "mm")
    label(d, 36, 701, "Last input", 20, INK, True)
    label(d, 36, 752, "Actual", 20, INK, True)
    label(d, 36, 803, "After return" if s.returning else "48k forecast", 20, INK, True)
    for row, idx in enumerate((0, 1, -1)):
        ring(d, 328, 701+51*row, 1280, panels[idx][2], target if idx == -1 else None)
    label(d, 24, 869, caption(s), 20, DIM)
    label(d, 1640, 869, "Green letters match. Gold tracks ‘a’.", 20, DIM, anchor="rm")
    label(d, 24, 919, "The reconstruction uses true clips. Hits compare all 16 cells with the displayed target.",
          20, DIM)
    return im


def still(examples, path):
    im = Image.new("RGB", (960, 1120), R.SURFACE)
    d = ImageDraw.Draw(im)
    ret = len(examples) == 2
    cases = ([(test, age, n) for age, n in ((0, 2), (6, 1)) for test in examples] if ret else
             [("right", p, n) for n, p in enumerate((0, 2, 4, 6))])
    label(d, 20, 30, "Does a right shift survive learning a left shift?" if ret else
          "Can the model shift all 16 letters one place?", 24, R.INK, True)
    label(d, 20, 69, caption(examples["right"][0][0]), 16, R.MUTED_INK)
    for row, (test, p, n) in enumerate(cases):
        s = examples[test][p][n]
        y = 144+224*row
        label(d, 20, y-38, f"{test.title()}    /    Phase {p}    /    Recording {s.recording}", 17, R.INK, True)
        label(d, 940, y-38, f"Shift begins at +{7-p}    /    Shown at +7", 15, R.MUTED_INK, True, "rm")
        pitch = 156 if ret else 232
        for j, (name, pixels, ids) in enumerate(s.panels(7)):
            mid = (960-(5 if ret else 3)*pitch)//2+pitch*j
            label(d, mid, y-8, name, 14, R.INK, True, "mm")
            im.paste(tile(pixels, 128), (mid-64, y+10))
            value = f"{(ids == s.actual.ids[6]).sum()}/16 hits" if j >= 2 else f"‘a’ in cell {int(np.flatnonzero(ids == TRACK)[0])+1}"
            label(d, mid, y+155, value, 14, R.MUTED_INK, anchor="mm")
        d.line((20, y+172, 940, y+172), fill=R.GRID, width=2)
    label(d, 20, 1022, "Each letter moves one cell in reading order. The last and first cells are neighbors.", 16, R.INK)
    label(d, 20, 1057, "Only the reconstruction sees real future frames. Counts compare the 16 displayed cells with the actual page.",
          15, R.MUTED_INK)
    label(d, 20, 1092, "The final checkpoint follows 48k ticks of left training and 6k back on right." if ret else
          "Each prediction uses 24 observed frames and the model trained for 48k ticks.", 15, R.MUTED_INK)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Comparison exceeds 200 kB")


def gallery(examples, path):
    def pack(c):
        return dict(image=strip(c.pixels), ids=c.ids.tolist(), clear=c.clear.tolist(),
                    direct=c.direct.tolist() if getattr(c, "direct", None) is not None else None)

    def record(s):
        return dict(history=strip(s.history), order=s.order.tolist(),
                    clips=[pack(c) for c in (s.actual, s.optical, *s.forecasts.values())])

    first = examples["right"][0]
    data = dict(ticks=list(first[0].forecasts), mode=first[0].mode,
                letters=[symbol(i, True) for i in range(BLANK+1)], recordings=[s.recording for s in first],
                tests={k: [[record(s) for s in group] for group in rows] for k, rows in examples.items()})
    path.write_text(HTML.replace("PAYLOAD", json.dumps(data, separators=(",", ":"))), encoding="utf-8")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>One step every seven ticks</title>
<style>
*{box-sizing:border-box}body{background:#101923;color:#f4f8fc;font:16px/1.4 system-ui;max-width:1500px;margin:auto;padding:14px}
h1,h2,h3,p{margin:0 0 10px}h1{font-size:clamp(24px,3vw,32px)}h2{font-size:19px}h3{font-size:clamp(13px,1.5vw,17px)}
p{color:#becee1}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:12px 0}
select,button{border-radius:5px;background:#233749;color:inherit;font:inherit;padding:6px;border:1px solid #5b738e}
input,select,button{cursor:pointer}input{flex:1;min-width:140px;accent-color:#ffce71}button:hover{border-color:#54e5bd}
article{background:#182736;padding:12px;border-radius:10px;margin-bottom:14px}
section{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;text-align:center}
canvas{width:100%;max-width:320px;image-rendering:pixelated;display:block;margin:auto}
code{display:block;white-space:pre;font-size:clamp(14px,1.45vw,20px);letter-spacing:.16em;margin:8px auto}
mark{background:#ffce71}small{color:#bdcede}output,b{color:#ffce71}.hit{color:#54e5bd}.miss{color:#ffac74}
.big section{grid-template-columns:repeat(2,minmax(0,1fr))}.big canvas{max-width:600px}
.observed section{grid-template-columns:minmax(0,350px);justify-content:center}
@media(max-width:700px){body,article{padding:8px}section{grid-template-columns:repeat(2,minmax(0,1fr))}
.big section{grid-template-columns:1fr}input{flex-basis:100%;order:-1}nav{gap:6px}small{font-size:13px}}
</style>
<h1>One step every seven ticks</h1>
<p>Each letter moves one cell at a time. Read across all four rows, then wrap back to the first cell.
Every +7 target has shifted once. Earlier frames can still show the old page.</p>
<p id="training"></p>
<nav><label>Recording <select id="rec"></select></label><label>Phase <select id="phase"></select></label>
<label>Checkpoint <select id="tick"></select></label><button id="zoom">Enlarge</button><output id="status">Preparing frames…</output></nav>
<nav><button id="past">Inputs</button><input type="range" id="time" aria-label="Frame" min="-23" max="8" value="7">
<button id="first">+1</button><button id="onset">First shift</button><button id="target">Compare +7</button>
<button id="last">+8</button></nav><main></main>
<p>Gold follows the letter <b>a</b>. The two lines below each image show its 16 cells in reading order.
Green indicates a match. A dot means blank, an underscore means space and ↵ means newline.</p>
<p>The reconstruction uses true future clips. The forecast uses 24 inputs and predicts eight frames together.
Hits use the same reader on rendered pixels for both interfaces. Clear hits also require a close match to the glyph.
Direct counts use the highest scoring letter in each cell for Symbols.</p>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=s=>document.querySelector(s),data=JSON.parse($('#data').textContent),ready=[],ret=!!data.tests.left;
function decode(src){const im=new Image();im.src='data:image/png;base64,'+src;ready.push(im.decode());return im}
for(const test of Object.values(data.tests))for(const s of test.flat()){
 s.history=decode(s.history);s.clips.forEach(c=>c.image=decode(c.image))
}
data.recordings.forEach((v,i)=>$('#rec').add(new Option(v,i)));
for(let i=0;i<7;i++)$('#phase').add(new Option(i,i));
data.ticks.forEach((t,i)=>{
 const label=!ret?t/1000+'k right':t===0?'Before left':t<=48000?t/1000+'k left':(t-48000)/1000+'k back right';
 $('#tick').add(new Option(label,i));
});
$('#rec').value=2;$('#phase').value=3;$('#tick').value=data.ticks.length-1;
$('#training').textContent=data.mode+' · '+(ret?
 'Compare both directions on the same final input. The model trained right, then left for 48k ticks, then right for 6k more.':
 'Training shifts to the right for 48k ticks. Change checkpoint to inspect earlier forecasts.');
const views=Object.keys(data.tests).map(test=>{
 const article=document.createElement('article');$('main').append(article);
 article.innerHTML='<h2></h2><section></section>';
 const cols=['Last input','Actual','Reconstruction','Forecast'].map(title=>{
  const div=document.createElement('div');article.querySelector('section').append(div);
  div.innerHTML='<h3>'+title+'</h3><canvas width="64" height="64"></canvas><code></code><small></small>';
  return div;
 });return {article,cols,test};
});
function show(){
 const h=+$('#time').value,p=+$('#phase').value,tick=+$('#tick').value;
 $('main').classList.toggle('observed',h<=0);
 $('#status').textContent='Phase '+p+' · First shift at +'+(7-p);
 for(const {article,cols,test} of views){
  const s=data.tests[test][p][$('#rec').value],actual=s.clips[0].ids[h-1];
  const stage=h<=0?'Input '+(24+h)+' / 24':'Forecast +'+h+' · '+['Unchanged','First shift','Second shift'][Math.floor((p+h)/7)];
  article.querySelector('h2').textContent='Test moving '+test+' · '+stage;
  cols.forEach((el,j)=>{
   el.hidden=h<=0&&j>0;if(el.hidden)return;
   if(!j)el.querySelector('h3').textContent=h<=0?'Input':'Last input';
   const c=j?s.clips[j===3?2+tick:j-1]:null,t=j?h-1:23+Math.min(h,0),img=j?c.image:s.history;
   el.querySelector('canvas').getContext('2d').drawImage(img,64*(t%8),64*Math.floor(t/8),64,64,0,0,64,64);
   const code=el.querySelector('code'),note=el.querySelector('small'),ids=j?c.ids[t]:s.order[t];
   code.replaceChildren();
   ids.forEach((v,k)=>{
    const span=document.createElement(j<2&&data.letters[v]==='a'?'mark':'span');
    if(j>=2)span.className=v===actual[k]?'hit':'miss';
    span.textContent=data.letters[v];if(k===8)code.append(document.createElement('br'));code.append(span);
   });
   if(j<2){note.textContent='‘a’ in cell '+(ids.indexOf(data.letters.indexOf('a'))+1);return}
   const hits=ids.map((v,k)=>v===actual[k]);
   note.textContent=hits.filter(Boolean).length+'/16 hits · '+hits.filter((v,k)=>v&&c.clear[t][k]).length+' clear';
   if(c.direct)note.append(document.createElement('br'),c.direct[t].filter((v,k)=>v===actual[k]).length+'/16 direct');
  });
 }
}
function jump(h){$('#time').value=h;show()}
$('#past').onclick=()=>jump(-23);$('#first').onclick=()=>jump(1);$('#onset').onclick=()=>jump(7-Number($('#phase').value));
$('#target').onclick=()=>jump(7);$('#last').onclick=()=>jump(8);
$('#zoom').onclick=()=>{$('#zoom').textContent=$('main').classList.toggle('big')?'Fit':'Enlarge'};
Promise.all(ready).then(()=>{document.addEventListener('input',show);show()});
</script></html>"""


def render(out):
    examples = load(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    still(examples, out/"images"/"forecast.png")
    gallery(examples, out/"comparison.html")
    writer = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE,
                                         fps=12 if len(examples) == 1 else 16, codec="libx264", quality=None,
                                         output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for p in range(7):
            for scenes in examples.values():
                scene = scenes[p][p % len(CASES)]
                for h, repeats in groupby(timing(p)):
                    rgb = frame(scene, h).tobytes()
                    for _ in repeats:
                        writer.send(rgb)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
