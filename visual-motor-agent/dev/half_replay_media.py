"""Task 00274. Compare zero, one or two stored episodes per visit."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_discs
from folio_media import BG, CARD, DIM, GOLD, INK, label, strip, tile
from held_media import scan
import no_replay_media as baseline
from no_replay_media import Data, Example, SIZE, TESTS, TICKS, fixed, limits, sequence
import readme_images as P
from recovery_media import FOOD, PRIMARY, count_text
import recovery_targets


ARMS = ("QuarterLong", "HalfReplay", "Quarter")
NAMES = ("None", "Half", "Full")
COLORS = ("#ae461a", "#145fb1", "#08765c")
LIGHT = ("#ffac7f", "#83caff", "#79ebd0")


def exposure(j):
    """Half replay ticks accumulated just before visit j."""
    return max(0, j-1)*500


def percentages(summary):
    curve = summary["curve"]
    result = np.array([[[curve[str(t)][arm][test] for test in TESTS] for arm in ARMS]
                       for t in TICKS], float)
    if not np.all((0 <= result) & (result <= 100)) or not (result[:2] == result[:2, :1]).all():
        raise ValueError("Expected a shared first 40k and valid scores")
    return result


def selected_rows(hits):
    """Mutually exclusive contrasts. The first open row is already on display."""
    fork, none, half, full = hits.sum(2)
    eligible = (fork == 2) & (np.arange(len(fork)) != 0)
    result = []
    for title, condition in (("Half > Full", half > full), ("Full > Half", full > half),
                             ("Both > None", (half == full) & (half > none))):
        rows = np.flatnonzero(eligible & condition)
        if len(rows):
            result.append((title, int(rows[0])))
    return result


def selected_examples(out, none, recovery):
    images = []
    for folder, t in ((none/"QuarterLong", 0), (none/"QuarterLong", TICKS[-1]),
                      (out/"HalfReplay", TICKS[-1]+exposure(25))):
        with np.load(folder/f"Discs_forecast_{t}.npz", allow_pickle=False) as f:
            images.append(f["pixels"][:, 7].copy())
    with np.load(recovery/"forecasts"/"Quarter_25_pre.npz", allow_pickle=False) as f:
        images.append(f["Discs"])
    hits = np.stack([recovery_targets.read(frames) for frames in images])
    history, future = cross_discs.cases()
    result = []
    for name, row in selected_rows(hits):
        source = f"{cross_discs.OPEN[row//256]} · row {row%256+1}"
        panels = np.stack([history[row, -1], future[row, 7], *[x[row] for x in images]])
        result.append(Example(name, source, panels, hits[:, row].sum(1).tolist(), FOOD))
    return result


def load(out, none, recovery):
    summary = json.loads((out/"summary.json").read_text())
    scores = percentages(summary)
    controls = baseline.load(none, recovery)
    np.testing.assert_allclose(scores[:, ::2], controls.scores, rtol=0, atol=1e-10)
    clips = np.empty((26, 3, 8, 8, 64, 64), np.uint8)
    clips[:, ::2] = controls.clips
    hits = np.full(clips.shape[:-2], -1, np.int16)
    hits[:, ::2] = controls.hits
    truth = [scan(row).ids for row in controls.future[:FOOD]]
    for j, t in enumerate(TICKS):
        elapsed = t+exposure(j)
        for test, shape in (("Discs", (1024,)), ("A", (7, 128))):
            with np.load(out/"HalfReplay"/f"{test}_forecast_{elapsed}.npz", allow_pickle=False) as f:
                frames = f["pixels"]
            if frames.shape != (*shape, 8, 64, 64) or frames.dtype != np.uint8:
                raise ValueError(f"Unexpected {test} forecasts at {elapsed}")
            if test == "A":
                clips[j, 1, :FOOD] = frames[:, 0]
            else:
                clips[j, 1, FOOD] = frames[0]
        for p, target in enumerate(truth):
            hits[j, 1, p] = (scan(clips[j, 1, p]).ids == target).sum(1)
    np.testing.assert_array_equal(clips[:2, 1], clips[:2, 0])
    hits[:, 1, FOOD, 7] = cross_discs.read(np.zeros(26, int), clips[:, 1, FOOD, 7])["food"]["hits"]
    return Data(summary, scores, controls.history, controls.future, clips, hits,
                selected_examples(out, none, recovery))


def accuracy(data, path):
    im = Image.new("RGB", (1920, 2784), P.SURFACE)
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
                elif j == 1:
                    d.rectangle(box, fill=color)
                else:
                    d.polygon(((h, v-8), (h-8, v+6), (h+8, v+6)), fill=color)
            text(801, y+7+59*j, name, 15, color, True)
            value = values[-1, j]
            result = f"{value:.2f}%" if names == NAMES else f"{value:+.2f} pp"
            text(801, y+32+59*j, result, 18, color, True)

    text(22, 35, "Can one stored episode replace two?", 26, P.INK, True)
    text(22, 76, "After every 40k letter ticks, replay zero (None), one (Half) or two (Full) old Discs episodes. Each lasts 500 ticks.")
    text(22, 107, "Scores precede each visit. Shading marks checks 6–10 and 21–25. Values at right are at 1M letter ticks.",
         15, P.MUTED_INK)
    plot(182, data.scores[:, :, 1], "Food at +8   /   % within two pixels", NAMES, COLORS)
    plot(441, data.scores[:, :, 0], "Letters at +7   /   % correct", NAMES, COLORS)
    gains = data.scores[:, 1:2, 1]-data.scores[:, ::2, 1]
    plot(700, gains, "Food difference   /   percentage points", ("Half − None", "Half − Full"), COLORS[::2])
    text(22, 934, "How many targets were correct at 1M letter ticks?", 22, P.INK, True)
    paired = data.summary["paired"]
    records = paired["Discs"]["recordings"]
    xs = (394, 537, 697, 856)
    for x, name in zip(xs, ("Targets", *NAMES), strict=True):
        text(x, 982, name, 16, P.MUTED_INK, True, "mm")
    for i, (name, row) in enumerate([(f"Food · {n}", records[str(n)]) for n in cross_discs.OPEN] +
                                    [("All food", paired["Discs"]), ("All letters", paired["A"]),
                                     ("Food correct at start", paired["Discs"]),
                                     ("Letters correct at start", paired["A"])]):
        y = 1020+39*i
        d.line((44, y*2-39, 1876, y*2-39), fill=P.GRID, width=2)
        text(22, y, name, 16, P.INK, True)
        text(xs[0], y, f"{row['fork' if i >= 6 else 'total']:,}", 17, P.INK, True, "mm")
        for x, arm, color in zip(xs[1:], ARMS, COLORS, strict=True):
            text(x, y, f"{row['from_fork' if i >= 6 else 'hits'][arm]:,}", 17, color, True, "mm")
    text(22, 1338, "The last two rows count retained hits. Half uses the first episode of each Full pair. One seed per method.", 15)
    text(22, 1368, "Quarter-rate AdamW throughout. Half and Full have 12k and 24k extra training ticks at the last check.",
         15, P.MUTED_INK)
    im = im.resize((960, 1392), Image.Resampling.LANCZOS)
    im.quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def still(data, path):
    rows = [fixed(data, FOOD), *data.selected, fixed(data, 3), fixed(data, 0)]
    im = Image.new("L", (960, 255+len(rows)*177), 252)
    d = ImageDraw.Draw(im)
    label(d, 16, 29, "Forecasts after one million letter ticks", 25, 12, True)
    label(d, 16, 67, "Start is the shared predictor. None, Half and Full add 0, 1 or 2 stored Discs episodes per visit.", 16, 64)
    for j, name in enumerate(("Last input", "Actual", "Start", *NAMES)):
        label(d, 218+133*j, 114, name, 16, 12, True, "mm")
    for i, row in enumerate(rows):
        y = 141+177*i
        if row.tile == FOOD:
            name, source = ("First row", "1001 · row 1") if i == 0 else (row.name, row.description)
        else:
            name, source = "First grid", f"1001 · age {row.tile}"
        label(d, 12, y+27, name, 16, 12, True)
        label(d, 12, y+59, source, 13, 68)
        label(d, 12, y+89, "Selected" if 0 < i <= len(data.selected) else "Fixed", 13, 68)
        label(d, 12, y+121, "Food +8" if row.tile == FOOD else "Letters +7", 15, 12)
        for j, pixels in enumerate(row.panels):
            x = 154+133*j
            im.paste(tile(pixels, 128), (x, y))
            if j >= 2:
                label(d, x+64, y+147, count_text(row.hits[j-2], row.tile), 14, 12, True, "mm")
        d.line((16, y+166, 944, y+166), fill=210, width=2)
    label(d, 16, im.height-77, "Selected rows show the first match after row 1 with both targets correct at the start. Both means Half and Full tie.", 14, 25)
    label(d, 16, im.height-46, "These illustrate outcomes. The accuracy figure counts all 2,048 food targets and 14,336 letters.", 15, 68)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast figure")


def chart(im, data, j, test, top):
    """Truncate the visible curves at the cursor, keeping the full time and accuracy scales."""
    d = ImageDraw.Draw(im)
    x0, x1 = 1246, 1738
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
        label(d, x0-32+180*a, top+293, f"{NAMES[a]}  {series[j, a]:.2f}%", 19, color, True)
    gains = series[j, 1]-series[j, ::2]
    label(d, x0-32, top+335, f"Half − None   {gains[0]:+.2f}     /     Half − Full   {gains[1]:+.2f}   pp", 18, INK, True)


def frame(data, j, h):
    """Negative and zero show input. None freezes each example at its scoring horizon."""
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 44, "How many Discs episodes per visit?", 32, INK, True)
    label(d, 1768, 44, f"{TICKS[j]:,} letter ticks    /    Half adds {exposure(j):,} ticks    /    Full adds {2*exposure(j):,} ticks", 22, GOLD, True, "rm")
    label(d, 24, 103, "After every 40k letter ticks, replay zero (None), one (Half) or two (Full) stored episodes. Compare just before each visit.",
          22, DIM)
    d.line((24, 143, 1768, 143), fill=CARD, width=2)
    phase = f"Input {h+24}/24" if h is not None and h <= 0 else "Scores" if h is None else f"Frame +{h}"
    label(d, 24, 192, phase, 21, GOLD, True)
    if h is not None and h <= 0:
        label(d, 271, 192, "Current input", 23, INK, True, "mm")
        label(d, 834, 192, "Observed frames in order", 23, DIM, True, "mm")
    else:
        for col, name in enumerate(("Actual", *NAMES)):
            label(d, 271+266*col, 192, name, 23, INK if not col else LIGHT[col-1], True, "mm")
    label(d, 1211, 192, "All open recordings   /   % correct", 23, INK, True)
    for i, p in enumerate((FOOD, 3)):
        top = 250+380*i
        label(d, 24, top+100, "Discs" if not i else "A · Shift", 22, INK, True)
        if h is not None and h <= 0:
            im.paste(tile(data.history[p, 23+h], 256), (143, top))
            for k in range(24):
                x, y = 490+80*(k%8), top+16+80*(k//8)
                if k <= h+23:
                    im.paste(tile(data.history[p, k], 64), (x, y))
                else:
                    d.rectangle((x, y, x+63, y+63), fill=CARD)
                if k == h+23:
                    d.rectangle((x-3, y-3, x+66, y+66), outline=GOLD, width=3)
        else:
            t = PRIMARY[p] if h is None else h-1
            label(d, 24, top+145, f"Frame +{t+1}", 20, DIM)
            im.paste(tile(data.future[p, t], 256), (143, top))
            for a in range(3):
                x = 409+266*a
                im.paste(tile(data.clips[j, a, p, t], 256), (x, top))
                label(d, x+128, top+292, count_text(data.hits[j, a, p, t], p), 20, INK, True, "mm")
        chart(im, data, j, 1-i, top+1)
    note = ("The three models see the same 24 inputs per world. Each forecasts eight frames together."
            if h is not None and h <= 0 else
            "First examples of recording 1001. Solid discs are food. The letters shift at +4. Curves cover all four recordings.")
    label(d, 24, 1042, note, 22, DIM)
    return im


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
    contents = baseline.payload(data._replace(selected=[]))
    contents["names"] = NAMES
    contents["selected"] = [
        dict(title=s.name, source=s.description, hits=s.hits,
             image=strip(np.pad(s.panels, ((0, 2), (0, 0), (0, 0))))) for s in data.selected]
    return contents


def gallery(data, path):
    path.write_text(HTML.replace("PAYLOAD", json.dumps(payload(data), separators=(",", ":"))), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Can one stored episode replace two?</title>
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
#plain,.row figure:nth-child(4){color:#ffac7f}#half,.row figure:nth-child(5){color:#83caff}
#full,.row figure:nth-child(6){color:#79ebd0}#diff{font-size:.95rem}
.row{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.65rem}
figure{margin:0;text-align:center;background:#192938;border-radius:.32rem;padding:.4rem;min-width:0}
figure canvas{display:block;width:100%;height:auto;image-rendering:pixelated;margin:.35rem 0}
figcaption{font-weight:bold}small{display:block}
details,footer{padding:.85rem 0;border-top:1px solid #41586c;margin-top:.8rem}
summary{font-weight:bold;color:#ffd48a}.zoom .row{grid-template-columns:repeat(6,minmax(0,1fr))}
.zoom figure{grid-column:span 2}
@media(max-width:760px){body{padding:.6rem;font-size:.92rem}nav{gap:.4rem}
.row{grid-template-columns:repeat(6,minmax(0,1fr));gap:.35rem}
figure{grid-column:span 2;font-size:.8rem;padding:.25rem}
.zoom .row{display:block}.zoom figure{margin-bottom:.5rem}#track{height:140px}}
</style>
<h1>Can one stored episode replace two?</h1>
<p>Every 40,000 letter ticks, replay zero (None), one (Half) or two (Full) stored Discs episodes.
Half uses the first episode of each Full pair. Each lasts 500 ticks. We read scores just before each visit.</p>
<nav><label>World <select id="world"><option value="food">Discs</option><option value="letters">A · Shift</option></select></label>
<label id="ageLabel" hidden>Letter age <select id="age"></select></label><button id="start">Start</button>
<button id="first">Before visit 1</button><button id="end">1M ticks</button></nav>
<h2 id="clock"></h2>
<canvas id="track" aria-label="Overall accuracy by letter training ticks"></canvas>
<nav><button id="prev" aria-label="Previous checkpoint">−</button>
<input type="range" id="time" aria-label="Training checkpoint" min="0" max="25" value="25">
<button id="next" aria-label="Next checkpoint">+</button></nav>
<div id="scores"><b id="plain"></b><b id="half"></b><b id="full"></b></div>
<div id="diff"></div>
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
<p>Fixed endpoint comparison, independent of the controls above. We show the first row after the fixed example with each
listed outcome at +8 and both targets correct at the start. Both means Half and Full tie and beat None.</p></details>
<footer>Each trial uses one seed and AdamW at a quarter of the usual learning rate.
At one million letter ticks Half has trained on 12,000 extra ticks and Full on 24,000.</footer>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent),main=document.querySelector('main')
const colors=['#ffac7f','#83caff','#79ebd0']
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
 const fmt=n=>n.toLocaleString('en-US'),r=Math.max(0,j-1)*500
 $('clock').textContent=(j?'Before visit '+j:'Shared start')+'   /   '+fmt(j*40000)+' letter ticks   /   '+
  'Half adds '+fmt(r)+' ticks   /   Full adds '+fmt(2*r)+' ticks'
 chart(j,food?1:0)
 const values=d.scores[j].map(x=>x[food?1:0])
 const gap=i=>{const n=values[1]-values[i];return (n>=0?'+':'')+n.toFixed(2)}
 ;['plain','half','full'].forEach((id,i)=>$(id).textContent=d.names[i]+'   '+values[i].toFixed(2)+'%')
 $('diff').textContent='Half − None   '+gap(0)+' points     /     Half − Full   '+gap(2)+' points'
 $('metric').textContent=food?'All open recordings   /   Score 2,048 food targets within two pixels at +8.':
  'All open recordings   /   Score exact glyphs in 14,336 letter cells at +7.'
 $('case').textContent='First example of recording 1001. '+(food?'Solid discs are food. Checkered discs are poison.':
  'Letters shift one cell right every seven ticks. First shift at +'+(7-p)+'.')
 main.replaceChildren()
 panel(main,'Input '+obs,d.history[p],obs-1)
 panel(main,'Actual +'+h,d.future[p],h-1)
 for(const [name,i,m] of [['Start',0,0],...d.names.map((name,a)=>[name,j,a])]){
  const n=d.hits[i][m][p][h-1]
  panel(main,name,d.clips[i][m][p],h-1,n<0?'Scored at +8':n+(food?'/2 food':'/16 letters'))
 }
}
$('extra').hidden=!d.selected.length
for(const s of d.selected){
 make('h2',$('extra'),s.title+'   /   '+s.source)
 const row=make('div',$('extra'))
 row.className='row'
 ;['Last input','Actual','Start',...d.names].forEach((name,i)=>panel(row,name,s.image,i,i<2?'':s.hits[i-2]+'/2 food'))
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


def render(out, none, recovery):
    data = load(out, none, recovery)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    accuracy(data, out/"images"/"accuracy.png")
    still(data, out/"images"/"forecast.png")
    gallery(data, out/"comparison.html")
    movie(data, out/"videos"/"forecast.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--none", type=Path, required=True)
    parser.add_argument("--recovery", type=Path, required=True)
    render(**vars(parser.parse_args()))
