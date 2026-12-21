"""Task 00273. Quarter-rate forecasts with and without stored Discs visits."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_data
import cross_discs
from folio_media import BG, CARD, DIM, GOLD, INK, label, strip, tile
from held_media import scan
import readme_images as P
from recovery_media import FOOD, PRIMARY, count_text, forecasts
import recovery_targets


TICKS = tuple(range(0, 1000001, 40000))
ARMS = ("QuarterLong", "Quarter")
TESTS = ("A", "Discs")
NAMES = ("No replay", "Replay")
COLORS = ("#ae461a", "#1268ad")
LIGHT = ("#ffac7f", "#83caff")
SIZE = (1792, 1088)


class Example(NamedTuple):
    name: str
    description: str
    panels: np.ndarray
    hits: list
    tile: int


class Data(NamedTuple):
    summary: dict
    scores: np.ndarray    # time, method, test
    history: np.ndarray   # age 0–6 or Discs, 24 input frames, y, x
    future: np.ndarray
    clips: np.ndarray     # time, method, age 0–6 or Discs, 8 forecasts, y, x
    hits: np.ndarray      # corresponding counts. Food is read at +8 only.
    selected: list        # additional food scenes at 1M, chosen by outcome


def exposure(index):
    """The replay comparison always precedes the next visit."""
    return max(index-1, 0)*1000


def percentages(summary):
    curve = summary["curve"]
    result = np.array([[[curve[str(t)][arm][test] for test in TESTS] for arm in ARMS]
                       for t in TICKS], float)
    if not np.all((0 <= result) & (result <= 100)) or not np.array_equal(result[:2, 0], result[:2, 1]):
        raise ValueError("Expected matched initial scores and valid percentages")
    return result


def selected_rows(hits):
    """First row in each direction where both targets were correct at the fork."""
    fork, without, replay = hits
    gain = replay.sum(1)-without.sum(1)
    result = []
    for sign, title in ((1, "Replay ahead"), (-1, "No replay ahead")):
        rows = np.flatnonzero(fork.all(1) & (sign*gain > 0))
        if len(rows):
            result.append((title, int(rows[0])))
    return result


def selected_examples(images, history, future):
    hits = np.stack([recovery_targets.read(frames) for frames in images])
    result = []
    for title, row in selected_rows(hits):
        seed = cross_discs.OPEN[row//256]
        result.append(Example(title, f"Selected · {seed}   /   Row {row%256+1}",
                              np.stack([history[row, -1], future[row, 7], *images[:, row]]),
                              hits[:, row].sum(1).tolist(), FOOD))
    return result


def load(out, recovery):
    summary = json.loads((out/"summary.json").read_text())
    scores = percentages(summary)
    ref = cross_data.exam("A")
    past, future = cross_discs.cases()
    history = np.concatenate([cross_data.render(ref["history"][:, 0]), past[:1]])
    actual = np.concatenate([cross_data.render(ref["future"][:, 0]), future[:1]])
    truth = [scan(x).ids for x in actual[:FOOD]]
    clips = np.empty((26, 2, 8, 8, 64, 64), np.uint8)
    hits = np.full(clips.shape[:-2], -1, np.int16)
    endpoints = []
    for j, t in enumerate(TICKS):
        folder = out/"QuarterLong"
        with np.load(folder/f"A_forecast_{t}.npz", allow_pickle=False) as f:
            pages = f["pixels"]
        with np.load(folder/f"Discs_forecast_{t}.npz", allow_pickle=False) as f:
            motion = f["pixels"]
        if (pages.shape != (7, 128, 8, 64, 64) or motion.shape != (1024, 8, 64, 64)
                or pages.dtype != np.uint8 or motion.dtype != np.uint8):
            raise ValueError(f"Invalid quarter-rate forecasts at {t}")
        clips[j, 0, :7], clips[j, 0, FOOD] = pages[:, 0], motion[0]
        if j in (0, 25):
            endpoints.append(motion[:, 7].copy())
        if j:
            path = recovery/"forecasts"/f"Quarter_{j:02d}_pre.npz"
            clips[j, 1] = forecasts(path)
            if j == 25:
                with np.load(path, allow_pickle=False) as f:
                    endpoints.append(f["Discs"])
        else:
            clips[j, 1] = clips[j, 0]
        for a in range(2):
            for p, target in enumerate(truth):
                hits[j, a, p] = (scan(clips[j, a, p]).ids == target).sum(1)
    np.testing.assert_array_equal(clips[1, 0], clips[1, 1])
    counts = cross_discs.read(np.zeros(52, int), clips[:, :, FOOD, 7].reshape(-1, 64, 64))["food"]
    if not np.all(counts["n"] == 2):
        raise ValueError("Missing food in the first open example")
    hits[:, :, FOOD, 7] = counts["hits"].reshape(26, 2)
    return Data(summary, scores, history, actual, clips, hits, selected_examples(np.stack(endpoints), past, future))


def limits(values):
    low, high = values.min(), values.max()
    step = next(s for s in (.2, .5, 1, 2, 5, 10, 20, 25, 50) if high-low <= 4*s)
    lo, hi = np.floor(low/step)*step, np.ceil(high/step)*step
    if lo == hi:
        lo, hi = lo-step, hi+step
    return np.linspace(lo, hi, round((hi-lo)/step)+1)


def accuracy(data, path):
    im = Image.new("RGB", (1920, 2952), P.SURFACE)
    d = ImageDraw.Draw(im)

    def text(x, y, msg, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(2*x), round(2*y), msg, 2*size, color, bold, anchor)

    def plot(y, values, title, names, colors):
        text(21, y-36, title, 18, P.INK, True)
        ticks = limits(values)
        x = np.linspace(78, 766, len(values))

        def pos(val):
            return y+155*(ticks[-1]-val)/(ticks[-1]-ticks[0])

        for start, end in ((6, 10), (21, 25)):
            d.rectangle((2*x[start]-12, 2*y, 2*x[end]+12, 2*(y+155)), fill="#e9eff3")
        for v in ticks:
            yy = round(2*pos(v))
            d.line((156, yy, 1532, yy), fill="#7c8b95" if abs(v) < 1e-8 else "#cbd5dc", width=2)
            text(66, pos(v), f"{round(v, 3):g}", 14, P.MUTED_INK, anchor="rm")
        for i in range(0, 26, 5):
            text(x[i], y+176, "1M" if i == 25 else f"{40*i}k" if i else "Start",
                 14, P.MUTED_INK, anchor="mm")
        for j, (name, color) in enumerate(zip(names, colors, strict=True)):
            xy = [(round(2*h), round(2*pos(v))) for h, v in zip(x, values[:, j], strict=True)]
            d.line(xy, fill=color, width=5)
            for h, v in xy:
                box = (h-6, v-6, h+6, v+6)
                if j == 0:
                    d.ellipse(box, fill=color)
                else:
                    d.rectangle(box, fill=color)
            text(801, y+19+87*j, name, 15, color, True)
            value = values[-1, j]
            result = f"{value:.2f}%" if colors == COLORS else f"{value:+.2f} pp"
            text(801, y+48+87*j, result, 19, color, True)

    text(22, 35, "Do Discs visits help at a lower rate?", 26, P.INK, True)
    text(22, 76, "Both predictors see the same letter shifts. Replay also sees 1,000 old Discs ticks after each 40k A ticks.", 16)
    text(22, 107, "Read just before each visit. Shading marks checks 6–10 and 21–25. The numbers at right are at 1M A ticks.",
         15, P.MUTED_INK)
    plot(182, data.scores[:, :, 1], "Food at +8   /   % within two pixels", NAMES, COLORS)
    plot(441, data.scores[:, :, 0], "Letters at +7   /   % correct", NAMES, COLORS)
    gains = data.scores[:, 1, ::-1]-data.scores[:, 0, ::-1]
    plot(700, gains, "Replay minus no replay   /   percentage points", ("Food", "Letters"), ("#0b7960", "#7850a4"))
    text(22, 934, "Which targets did the two predictors get right at 1M?", 22, P.INK, True)
    text(22, 972, "These four counts partition all open targets, including ones missed at the shared start.", 15, P.MUTED_INK)
    paired = data.summary["paired"]
    xs = (232, 407, 626, 842)
    for x, name in zip(xs, ("Both", "No replay only", "Replay only", "Neither"), strict=True):
        text(x, 1012, name, 16, P.MUTED_INK, True, "mm")
    for j, test in enumerate(("Discs", "A")):
        y = 1055+41*j
        d.line((44, y*2-42, 1876, y*2-42), fill=P.GRID, width=2)
        text(22, y, ("Food", "Letters")[j], 17, P.INK, True)
        for x, key in zip(xs, ("both", "without_only", "replay_only", "neither"), strict=True):
            text(x, y, f"{paired[test][key]:,}", 17, P.INK, True, "mm")
    text(22, 1150, "Of the targets correct at the start, how many are still correct?", 21, P.INK, True)
    for x, name in ((419, "Food"), (734, "Letters")):
        text(x, 1198, name, 16, P.MUTED_INK, True, "mm")
    for j, arm in enumerate((*ARMS, "Long", "Split")):
        y = 1240+40*j
        d.line((44, y*2-40, 1876, y*2-40), fill=P.GRID, width=2)
        name = ("Quarter · no replay", "Quarter · replay", "Fast + slow · no replay", "Fast + slow · replay")[j]
        text(22, y, name, 16, COLORS[j] if j < 2 else P.INK, True)
        for x, test in ((419, "Discs"), (734, "A")):
            record = paired[test]
            text(x, y, f"{record['from_fork'][arm]:,} / {record['fork']:,}", 17, P.INK, True, "mm")
    text(22, 1409, "Quarter uses ordinary AdamW at one fourth of the usual rate. The fast and slow rows provide context.", 15)
    text(22, 1441, "The final replay check includes 24k extra training ticks. One run per method. Lines connect measured scores.",
         15, P.MUTED_INK)
    im = im.resize((960, 1476), Image.Resampling.LANCZOS)
    im.quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def fixed(data, p):
    t = PRIMARY[p]
    frames = np.stack([data.history[p, -1], data.future[p, t], data.clips[0, 0, p, t],
                       *data.clips[-1, :, p, t]])
    hits = [data.hits[0, 0, p, t], *data.hits[-1, :, p, t]]
    name = "First Discs row" if p == FOOD else f"First grid · age {p}"
    return Example(name, "Fixed   /   Recording 1001", frames, hits, p)


def still(data, path):
    rows = [fixed(data, FOOD), *data.selected, fixed(data, 3), fixed(data, 0)]
    im = Image.new("L", (960, 255+len(rows)*177), 252)
    d = ImageDraw.Draw(im)
    label(d, 16, 29, "Quarter-rate forecasts after one million letter ticks", 25, 12, True)
    label(d, 16, 67, "The two predictors share the same start. Replay has also seen 24,000 old Discs ticks by this checkpoint.", 15, 64)
    for j, name in enumerate(("Last input", "Actual", "Start", "No replay", "Replay")):
        label(d, 313+141*j, 114, name, 16, 12, True, "mm")
    for i, row in enumerate(rows):
        y = 141+177*i
        label(d, 14, y+27, row.name, 17, 12, True)
        label(d, 14, y+61, row.description, 12, 68)
        label(d, 14, y+101, "Food +8" if row.tile == FOOD else "Letters +7", 15, 68)
        for j, pixels in enumerate(row.panels):
            x = 249+141*j
            im.paste(tile(pixels, 128), (x, y))
            if j >= 2:
                label(d, x+64, y+147, count_text(row.hits[j-2], row.tile), 14, 12, True, "mm")
        d.line((16, y+166, 944, y+166), fill=210, width=2)
    label(d, 16, im.height-77, "Selected rows show the first example favoring each method with both food discs correct at the start.", 15, 25)
    label(d, 16, im.height-46, "These illustrate outcomes. The accuracy figure counts all 2,048 food targets and 14,336 letters.", 15, 68)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast figure")


def chart(im, data, j, test, top):
    """Truncate the visible curves at the cursor, keeping the full time and accuracy scales."""
    d = ImageDraw.Draw(im)
    x0, x1 = 1212, 1726
    series = data.scores[:, :, test]
    ticks = limits(series)
    title = "Food within two pixels at +8" if test else "Exact letters at +7"
    label(d, x0-35, top, title, 21, INK, True)
    x = np.linspace(x0, x1, len(series))

    def y(v):
        return top+219-168*(v-ticks[0])/(ticks[-1]-ticks[0])

    for v in ticks:
        d.line((x0, y(v), x1, y(v)), fill="#41586d", width=2)
        label(d, x0-10, y(v), f"{round(v, 3):g}", 16, DIM, anchor="rm")
    for i in [0, 5, 10, 15, 20, 25]:
        label(d, x[i], top+248, "1M" if i == 25 else f"{40*i}k" if i else "0", 17, DIM, anchor="mm")
    d.line((x[j], top+41, x[j], top+229), fill=GOLD, width=2)
    for a, color in enumerate(LIGHT):
        points = list(zip(x[:j+1], y(series[:j+1, a])))
        if j:
            d.line(points, fill=color, width=4)
        for k, (h, v) in enumerate(points):
            r = 6 if k == j else 3
            box = (h-r, v-r, h+r, v+r)
            if a:
                d.rectangle(box, fill=color)
            else:
                d.ellipse(box, fill=color)
        label(d, x0+259*a, top+299, f"{NAMES[a]}   {series[j, a]:.2f}%", 20, color, True)
    delta = series[j, 1]-series[j, 0]
    label(d, x0, top+346, f"Replay difference   {delta:+.2f} points", 20, INK, True)


def frame(data, j, h):
    """Negative and zero show input. None freezes each example at its scoring horizon."""
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 44, "Quarter-rate learning with and without replay", 32, INK, True)
    label(d, 1768, 44, f"{TICKS[j]:,} letter ticks    /    {exposure(j):,} replay ticks", 23, GOLD, True, "rm")
    label(d, 24, 103, "Replay adds 1,000 previously seen Discs ticks after each 40k letter ticks. We compare just before each visit.",
          22, DIM)
    d.line((24, 143, 1768, 143), fill=CARD, width=2)
    phase = f"Input {h+24}/24" if h is not None and h <= 0 else "Scores" if h is None else f"Frame +{h}"
    label(d, 24, 192, phase, 21, GOLD, True)
    if h is not None and h <= 0:
        label(d, 321, 192, "Current input", 23, INK, True, "mm")
        label(d, 834, 192, "Observed frames in order", 23, DIM, True, "mm")
    else:
        for col, name in enumerate(("Actual", *NAMES)):
            label(d, 321+329*col, 192, name, 23, INK if not col else LIGHT[col-1], True, "mm")
    label(d, 1177, 192, "All open recordings   /   % correct", 23, INK, True)
    for i, p in enumerate((FOOD, 3)):
        top = 230+390*i
        label(d, 24, top+124, "Discs" if not i else "A · Shift", 22, INK, True)
        if h is not None and h <= 0:
            im.paste(tile(data.history[p, 23+h], 320), (161, top))
            for k in range(24):
                x, y = 514+80*(k%8), top+46+80*(k//8)
                if k <= h+23:
                    im.paste(tile(data.history[p, k], 64), (x, y))
                else:
                    d.rectangle((x, y, x+63, y+63), fill=CARD)
                if k == h+23:
                    d.rectangle((x-3, y-3, x+66, y+66), outline=GOLD, width=3)
        else:
            t = PRIMARY[p] if h is None else h-1
            label(d, 24, top+170, f"Frame +{t+1}", 20, DIM)
            im.paste(tile(data.future[p, t], 320), (161, top))
            for a in range(2):
                x = 490+329*a
                im.paste(tile(data.clips[j, a, p, t], 320), (x, top))
                label(d, x+160, top+346, count_text(data.hits[j, a, p, t], p), 20, INK, True, "mm")
        chart(im, data, j, 1-i, top+1)
    note = ("Both predictors see the same 24 inputs per world. Each forecasts eight frames together."
            if h is not None and h <= 0 else
            "The same first examples from recording 1001 repeat at every checkpoint. The letter page has age 3.")
    label(d, 24, 1042, note, 22, DIM)
    return im


def sequence():
    for h in range(-23, 1):
        yield 0, h, 1
    for j in range(26):
        if j in (0, 6, 15, 25):
            for h in range(1, 9):
                yield j, h, 4
        yield j, None, 36 if j in (0, 25) else 12


def movie(data, path):
    stream = imageio_ffmpeg.write_frames(str(path), SIZE, fps=12, codec="libx264", quality=None,
                                         output_params=["-crf", "10", "-threads", "2"])
    stream.send(None)
    try:
        for j, h, repeats in sequence():
            rgb = frame(data, j, h).tobytes()
            for _ in range(repeats):
                stream.send(rgb)
    finally:
        stream.close()


def payload(data):
    return dict(scores=data.scores.tolist(), hits=data.hits.tolist(), names=NAMES,
                history=[strip(x) for x in data.history], future=[strip(x) for x in data.future],
                clips=[[[strip(x) for x in row] for row in step] for step in data.clips],
                selected=[dict(title=s.name, source=s.description, hits=s.hits,
                               image=strip(np.pad(s.panels, ((0, 3), (0, 0), (0, 0))))) for s in data.selected])


def gallery(data, path):
    path.write_text(HTML.replace("PAYLOAD", json.dumps(payload(data), separators=(",", ":"))), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quarter-rate learning with and without replay</title>
<style>
*{box-sizing:border-box}
body{background:#101923;color:#f4f8fc;font:16px/1.45 system-ui;margin:auto;max-width:1140px;padding:1rem}
h1,h2,p{margin:.4rem 0}h1{line-height:1.15;font-size:clamp(1.55rem,4vw,2.2rem)}h2{font-size:1.1rem}
p,label,small{color:#bfd0de}nav{display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;margin:.75rem 0}
button,select{background:#23384d;border:1px solid #43617a;color:inherit;font:inherit;padding:.35rem .48rem;border-radius:.35rem}
button,summary{cursor:pointer}button:hover,[aria-pressed=true]{background:#18514b;border-color:#79ebd0}
[disabled]{opacity:.6;cursor:default}input{accent-color:#79ebd0;vertical-align:middle;max-width:100%}
#clock{color:#ffd48a}#track{display:block;cursor:pointer;width:100%;height:180px}
#time{flex:1;min-width:100px}#scores{display:flex;justify-content:space-between;flex-wrap:wrap;gap:.4rem;margin:.6rem 0}
#plain,.row figure:nth-child(4){color:#ffac7f}#replay,.row figure:nth-child(5){color:#83caff}
.row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.65rem}
figure{margin:0;text-align:center;background:#192938;border-radius:.32rem;padding:.4rem;min-width:0}
figure canvas{display:block;width:100%;height:auto;image-rendering:pixelated;margin:.35rem 0}
figcaption{font-weight:bold}small{display:block}
details,footer{padding:.85rem 0;border-top:1px solid #41586c;margin-top:.8rem}
summary{font-weight:bold;color:#ffd48a}.zoom .row{grid-template-columns:repeat(6,minmax(0,1fr))}
.zoom figure{grid-column:span 2}.zoom figure:nth-child(n+4){grid-column:span 3}
@media(max-width:760px){body{padding:.6rem;font-size:.92rem}nav{gap:.4rem}
.row{grid-template-columns:repeat(6,minmax(0,1fr));gap:.35rem}
figure{grid-column:span 2;font-size:.8rem;padding:.25rem}figure:nth-child(n+4){grid-column:span 3}
.zoom .row{display:block}.zoom figure{margin-bottom:.5rem}#track{height:140px}}
</style>
<h1>Quarter-rate learning with and without replay</h1>
<p>Both models train on the same letter shifts. Replay also revisits 1,000 old Discs frames after every 40,000 letters.
We compare them just before each visit, starting from the same trained model.</p>
<nav><label>World <select id="world"><option value="food">Discs</option><option value="letters">A · Shift</option></select></label>
<label id="ageLabel" hidden>Letter age <select id="age"></select></label><button id="start">Start</button>
<button id="first">Before visit 1</button><button id="end">1M letters</button></nav>
<h2 id="clock"></h2>
<canvas id="track" aria-label="Overall accuracy by letter training ticks"></canvas>
<nav><button id="prev" aria-label="Previous checkpoint">−</button>
<input type="range" id="time" aria-label="Training checkpoint" min="0" max="25" value="25">
<button id="next" aria-label="Next checkpoint">+</button></nav>
<div id="scores"><b id="plain"></b><b id="replay"></b><b id="diff"></b></div>
<p id="metric"></p>
<nav><label>Observation <input type="range" id="obs" min="1" max="24" value="24"></label>
<button id="last">Last input</button>
<label>Forecast <select id="h"><option value="0">Scoring frame</option></select></label>
<button id="zoom" aria-pressed="false">Zoom</button></nav>
<main class="row"></main>
<p id="case"></p>
<p>Choose any point on the chart. The model always sees all 24 observations.
The input slider changes the displayed observation only.</p>
<details id="extra"><summary>Selected food examples at one million letter ticks</summary>
<p>Fixed endpoint comparison, independent of the controls above. For each direction, show the first open row
where the method scored more hits and both discs were correct at the start. Counts use +8.</p></details>
<footer>Each trial uses one seed and AdamW at a quarter of the usual learning rate.
The final replay measurement includes 24,000 extra training ticks.</footer>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent),main=document.querySelector('main')
const colors=['#ffac7f','#83caff']
for(let i=0;i<7;i++)$('age').add(new Option(i,i))
for(let i=1;i<=8;i++)$('h').add(new Option('+'+i,i))
$('age').value=3
function make(name,parent,text=''){
 const el=document.createElement(name)
 el.textContent=text
 parent.append(el)
 return el
}
function panel(parent,name,src,k,count=''){
 const fig=make('figure',parent)
 make('figcaption',fig,name)
 const c=make('canvas',fig),im=new Image()
 c.width=c.height=64
 im.onload=()=>c.getContext('2d').drawImage(im,k%8*64,Math.floor(k/8)*64,64,64,0,0,64,64)
 im.src='data:image/png;base64,'+src
 if(count)make('small',fig,count)
}
function chart(j,test){
 const c=$('track'),ctx=c.getContext('2d'),w=c.clientWidth,h=c.clientHeight
 c.width=w*2;c.height=h*2
 ctx.scale(2,2)
 const ys=d.scores.flatMap(row=>row.map(x=>x[test]))
 const step=(Math.max(...ys)-Math.min(...ys))>10?5:1
 const lo=Math.floor(Math.min(...ys)/step)*step
 const hi=Math.max(lo+step,Math.ceil(Math.max(...ys)/step)*step)
 const x=i=>55+i*(w-75)/25,y=v=>h-29-(v-lo)*(h-42)/(hi-lo)
 function line(x1,y1,x2,y2,color){
  ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x2,y2);ctx.stroke()
 }
 ctx.font='12px system-ui';ctx.fillStyle='#bfd0de';ctx.textAlign='right'
 for(let k=0;k<=4;k++){
  const v=lo+(hi-lo)*k/4
  ctx.fillText(Number(v.toFixed(2))+'%',50,y(v)+4)
  line(x(0),y(v),x(25),y(v),'#405466')
 }
 ctx.textAlign='center'
 for(let i=0;i<=25;i+=5)ctx.fillText(i===25?'1M':i===0?'Start':40*i+'k',x(i),h-7)
 line(x(j),5,x(j),h-23,'#ffd48a')
 ctx.lineWidth=2
 colors.forEach((color,a)=>{
  ctx.fillStyle=color
  d.scores.forEach((row,i)=>{
   const v=y(row[a][test])
   if(i)line(x(i-1),y(d.scores[i-1][a][test]),x(i),v,color)
   const r=i===j?5:2.5
   if(a)ctx.fillRect(x(i)-r,v-r,2*r,2*r)
   else{ctx.beginPath();ctx.arc(x(i),v,r,0,2*Math.PI);ctx.fill()}
  })
 })
}
function draw(){
 const j=+$('time').value,food=$('world').value==='food',p=food?7:+$('age').value
 const h=+$('h').value||(food?8:7),obs=+$('obs').value
 $('prev').disabled=j===0
 $('next').disabled=j===25
 $('ageLabel').hidden=food
 $('clock').textContent=(j?'Before visit '+j:'Shared start')+'   /   '+(j*40000).toLocaleString('en-US')+
 ' letter ticks   /   '+(Math.max(0,j-1)*1000).toLocaleString('en-US')+' replay ticks'
 chart(j,food?1:0)
 const [a,b]=d.scores[j].map(x=>x[food?1:0])
 $('plain').textContent='No replay   '+a.toFixed(2)+'%'
 $('replay').textContent='Replay   '+b.toFixed(2)+'%'
 $('diff').textContent='Replay difference   '+(b>=a?'+':'')+(b-a).toFixed(2)+' points'
 $('metric').textContent=food?'All open recordings   /   Score 2,048 food targets within two pixels at +8.':
  'All open recordings   /   Score exact glyphs in 14,336 letter cells at +7.'
 $('case').textContent='First example of recording 1001. '+(food?'Solid discs are food. Checkered discs are poison.':
  'Letters shift one cell right every seven ticks. First shift at +'+(7-p)+'.')
 main.replaceChildren()
 panel(main,'Input '+obs,d.history[p],obs-1)
 panel(main,'Actual +'+h,d.future[p],h-1)
 for(const [name,i,m] of [['Start',0,0],['No replay',j,0],['Replay',j,1]]){
  const n=d.hits[i][m][p][h-1]
  panel(main,name,d.clips[i][m][p],h-1,n<0?'Scored at +8':n+(food?'/2 food':'/16 letters'))
 }
}
$('extra').hidden=!d.selected.length
for(const s of d.selected){
 make('h2',$('extra'),s.title+'   /   '+s.source)
 const row=make('div',$('extra'))
 row.className='row'
 ;['Last input','Actual','Start','No replay','Replay'].forEach((name,i)=>panel(row,name,s.image,i,i<2?'':s.hits[i-2]+'/2 food'))
}
for(const id of ['time','world','age','obs','h'])$(id).oninput=draw
for(const [id,value] of [['start',0],['first',1],['end',25]])$(id).onclick=()=>{$('time').value=value;draw()}
$('track').onclick=e=>{$('time').value=Math.round(25*(e.offsetX-55)/($('track').clientWidth-75));draw()}
$('prev').onclick=()=>{$('time').value--;draw()}
$('next').onclick=()=>{$('time').value++;draw()}
$('last').onclick=()=>{$('obs').value=24;draw()}
$('zoom').onclick=()=>$('zoom').setAttribute('aria-pressed',document.body.classList.toggle('zoom'))
window.onresize=()=>chart(+$('time').value,$('world').value==='food'?1:0)
draw()
</script></html>"""


def render(out, recovery):
    data = load(out, recovery)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    accuracy(data, out/"images"/"accuracy.png")
    still(data, out/"images"/"forecast.png")
    gallery(data, out/"comparison.html")
    movie(data, out/"videos"/"forecast.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    render(**vars(parser.parse_args()))
