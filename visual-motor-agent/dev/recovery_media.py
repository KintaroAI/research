"""Task 00272. Follow the same open examples across 25 Discs replay visits."""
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


ARMS = ("Quarter", "Split", "Slow")
STEPS = ("pre", "0", "500", "2000", "10000")
HEADINGS = ("Before", "End", "+500", "+2k", "+10k")
TESTS = ("A", "Discs")
COLORS = ("#1864af", "#be4a14", "#7850a4")
LIGHT = ("#86c8ff", "#ffac7f", "#cfb1ff")
SIZE = (1792, 1408)
FOOD = 7  # Tiles 0–6 are the seven letter ages. Tile 7 is the first Discs origin.
PRIMARY = np.array([6]*7+[7])  # zero-based target frames


class Examples(NamedTuple):
    history: np.ndarray   # tile, observation, y, x
    future: np.ndarray    # tile, forecast frame, y, x
    forecasts: np.ndarray  # visit, arm, step, tile, forecast frame, y, x
    hits: np.ndarray       # visit, arm, step, tile, forecast frame
    scores: np.ndarray     # visit, arm, step, test, percentages on all open examples


def percentages(summary):
    def read(arm, visit, step):
        pct = summary["arms"][arm]["visits"][str(visit)][step]["pct"]
        return [pct[test] for test in TESTS]

    result = np.array([[[read(arm, j, step) for step in STEPS] for arm in ARMS]
                       for j in range(1, 26)], dtype=float)
    if not np.all((0 <= result) & (result <= 100)):
        raise ValueError("Invalid accuracy")
    return result


def forecasts(path):
    with np.load(path, allow_pickle=False) as bundle:
        letters, motion = bundle["A_video"], bundle["Discs_video"]
    if (letters.shape != (7, 8, 64, 64) or motion.shape != (8, 64, 64)
            or letters.dtype != np.uint8 or motion.dtype != np.uint8):
        raise ValueError(f"Invalid sample clips in {path}")
    return np.concatenate([letters, motion[None]])


def load(out):
    scores = percentages(json.loads((out/"summary.json").read_text()))
    data = cross_data.exam("A")
    past, future = cross_discs.cases()
    history = np.concatenate([cross_data.render(data["history"][:, 0]), past[:1]])
    targets = np.concatenate([cross_data.render(data["future"][:, 0]), future[:1]])
    truth = [scan(clip).ids for clip in targets[:FOOD]]
    movies = np.empty((25, 3, 5, 8, 8, 64, 64), np.uint8)
    hits = np.full(movies.shape[:-2], -1, np.int16)
    for j, a, k in np.ndindex(25, 3, 5):
        path = out/"forecasts"/f"{ARMS[a]}_{j+1:02d}_{STEPS[k]}.npz"
        block = movies[j, a, k] = forecasts(path)
        for p, expected in enumerate(truth):
            hits[j, a, k, p] = (scan(block[p]).ids == expected).sum(1)
    images = movies[:, :, :, FOOD, 7].reshape(-1, 64, 64)
    counts = cross_discs.read(np.zeros(len(images), int), images)["food"]
    if not np.all(counts["n"] == 2):
        raise ValueError("Expected two food targets in the first Discs example")
    hits[:, :, :, FOOD, 7] = counts["hits"].reshape(25, 3, 5)
    return Examples(history, targets, movies, hits, scores)


def recovery_counts(values):
    """Counts for a 25 × 5 matrix of food percentages. First recovery and final status differ."""
    delta = values-values[:, :1]
    dipped = delta[:, 1] <= -5
    back = delta[dipped, 2:] >= -2
    first = np.c_[back, np.ones(len(back), bool)].argmax(1)
    return [int(dipped.sum()), *np.bincount(first, minlength=4).tolist(), int((~back[:, -1]).sum())]


def accuracy(scores, path):
    """Plot absolute pre-visit scores, paired differences and first observed recoveries."""
    image = Image.new("RGB", (1920, 3060), P.SURFACE)
    d = ImageDraw.Draw(image)

    def text(x, y, message, size=16, color=P.INK, bold=False, anchor="lm"):
        label(d, round(2*x), round(2*y), message, size*2, color, bold, anchor)

    def mark(x, y, a, radius):
        x, y, r = round(x*2), round(y*2), round(radius*2)
        rect = (x-r, y-r, x+r, y+r)
        if a == 0:
            d.ellipse(rect, fill=COLORS[a])
        elif a == 1:
            d.rectangle(rect, fill=COLORS[a])
        else:
            d.polygon([(x, y-r-2), (x+r+2, y), (x, y+r+2), (x-r-2, y)], fill=COLORS[a])

    def graph(values, title, left, top, width, height, trajectory=False):
        text(left-42, top-32, title, 18, P.INK, True)
        low, high = values.min(), values.max()
        step = next(x for x in (.1, .2, .5, 1, 2, 5, 10, 20, 25, 50) if high-low <= 4*x)
        lo, hi = np.floor(low/step)*step, np.ceil(high/step)*step
        if hi == lo:
            lo, hi = lo-step, hi+step
        x = np.linspace(left, left+width, values.shape[1])

        def y(v):
            return top+height*(hi-v)/(hi-lo)

        for v in np.linspace(lo, hi, round((hi-lo)/step)+1):
            line = round(2*y(v))
            d.line((left*2, line, (left+width)*2, line), fill="#84919e" if abs(v) < 1e-8 else "#d4dce2", width=2)
            text(left-10, y(v), f"{round(v, 3):g}", 14, P.MUTED_INK, anchor="rm")
        for i, column in enumerate(x):
            if not trajectory or i in (0, 4, 9, 14, 19, 24):
                text(column, top+height+21, str(i+1) if trajectory else HEADINGS[i],
                     14, P.MUTED_INK, anchor="mm")
        for a, row in enumerate(values):
            points = list(zip(x, y(row)))
            d.line([(round(2*h), round(2*v)) for h, v in points], fill=COLORS[a], width=4)
            for h, v in points:
                mark(h, v, a, 3 if trajectory else 4)

    text(22, 32, "What changes after Discs replay?", 27, P.INK, True)
    text(22, 73, "Each visit replays 1,000 Discs ticks after 40,000 ticks of letter shifts. One training run per method.", 16)
    for i, (x, name) in enumerate(((30, "Quarter · lower rate"), (316, "Split · fast and slow"), (618, "Slow · Split’s slow weights"))):
        mark(x, 112, i, 5)
        text(x+14, 112, name, 17, COLORS[i], True)
    graph(scores[:, :, 0, 1].T, "Food before each visit   /   % within two pixels at +8", 73, 184, 846, 147, True)
    graph(scores[:, :, 0, 0].T, "Letters before each visit   /   % correct at +7", 73, 427, 846, 147, True)
    text(22, 638, "Change from the same visit’s starting score", 23, P.INK, True)
    text(22, 677, "Values are percentage points. End is immediately after replay. Later checks count further letter ticks.", 16)
    delta = scores-scores[:, :, :1]
    for j, (values, title) in enumerate(((delta.mean(0), "mean of 25 visits"), (delta[-1], "visit 25"))):
        for k, (name, test) in enumerate((("Food", 1), ("Letters", 0))):
            graph(values[:, :, test], name+"   /   "+title, 74+465*k, 753+233*j, 370, 142)
    text(22, 1206, "When did food accuracy recover?", 23, P.INK, True)
    text(22, 1245, "A dip is a drop of at least five points at replay end. Recovery means returning to within two points of baseline or higher.", 15)
    text(22, 1271, "The time columns count first observed recoveries. The last column counts dips still below the threshold at +10k.", 15, P.MUTED_INK)
    xs = (196, 316, 429, 545, 677, 844)
    for x, name in zip(xs, ("Dips", "+500", "+2k", "+10k", "No recovery", "Below at +10k"), strict=True):
        text(x, 1315, name, 15, P.MUTED_INK, True, "mm")
    for a, arm in enumerate(ARMS):
        top = 1357+44*a
        d.line((44, top*2-43, 1876, top*2-43), fill=P.GRID, width=2)
        text(23, top, arm, 17, COLORS[a], True)
        for x, count in zip(xs, recovery_counts(scores[:, a, :, 1]), strict=True):
            text(x, top, str(count), 17, P.INK, True, "mm")
    text(22, 1493, "The +10k follow-up after visit 25 extends past one million letter ticks. Lines connect measured checkpoints.",
         15, P.MUTED_INK)
    image = image.resize((960, 1530), Image.Resampling.LANCZOS)
    image.quantize(160, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def count_text(hits, p):
    if p == FOOD:
        return f"{hits}/2 food" if hits >= 0 else "Scored at +8"
    return f"{hits}/16 letters"


def still(data, path):
    im = Image.new("L", (960, 1550), 252)
    d = ImageDraw.Draw(im)
    label(d, 16, 28, "Visit 25 after one million letter ticks", 26, 12, True)
    label(d, 16, 66, "Before and End bracket 1,000 Discs replay ticks. Later checks follow 500, 2,000 and 10,000 letter ticks.", 15, 60)
    label(d, 16, 97, "Counts score this example. Percentages score all open examples at the same checkpoint.", 15, 60)
    for i, p in enumerate((FOOD, 3)):
        y = 204+665*i
        title = "Discs   /   Food at +8" if p == FOOD else "A   /   Letters at +7"
        label(d, 16, y-59, title, 19, 12, True)
        label(d, 944, y-59, "Recording 1001"+("" if p == FOOD else "   /   Letter age 3"), 15, 75, True, "rm")
        for j, heading in enumerate(("Actual", *HEADINGS)):
            label(d, 180+140*j, y-22, heading, 15, 15, True, "mm")
        t = PRIMARY[p]
        for a, arm in enumerate(ARMS):
            top = y+186*a
            label(d, 12, top+62, arm, 16, 12, True)
            im.paste(tile(data.future[p, t], 128), (116, top))
            for k in range(5):
                x = 256+140*k
                im.paste(tile(data.forecasts[-1, a, k, p, t], 128), (x, top))
                label(d, x+64, top+145, count_text(data.hits[-1, a, k, p, t], p), 14, 12, True, "mm")
                label(d, x+64, top+167, f"{data.scores[-1, a, k, 1-i]:.2f}% overall", 13, 68, anchor="mm")
        d.line((16, y+568, 944, y+568), fill=211, width=2)
    label(d, 16, 1473, "Quarter uses quarter-rate AdamW. Split combines fast and slow weights. Slow reads only Split’s slow weights.",
          15, 12)
    label(d, 16, 1510, "Food counts solid discs detected within two pixels. Letter scores count exact glyph matches.", 15, 68)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast figure")


def frame(data, p, h):
    """Visit 25 with the same held-out history for each model and training instant."""
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    name = "Discs · food at +8" if p == FOOD else f"A · letters at +7    /    Age {p}"
    label(d, 24, 46, "Visit 25 after one million letter ticks", 34, INK, True)
    label(d, 1768, 46, name, 26, GOLD, True, "rm")
    label(d, 24, 111, "Before and End bracket 1,000 Discs replay ticks. Later columns follow additional training on letters.", 23, DIM)
    d.line((24, 151, 1768, 151), fill=CARD, width=2)
    if h <= 0:
        label(d, 24, 219, f"Observation {24+h} of 24", 27, GOLD, True)
        label(d, 1768, 219, "Open recording 1001", 23, INK, True, "rm")
        im.paste(tile(data.history[p, 23+h], 704), (30, 284))
        for k in range(24):
            x, y = 793+161*(k%6), 323+161*(k//6)
            if k <= 23+h:
                im.paste(tile(data.history[p, k], 128), (x, y))
            else:
                d.rectangle((x, y, x+127, y+127), fill=CARD)
            if k == 23+h:
                d.rectangle((x-4, y-4, x+131, y+131), outline=GOLD, width=4)
        tip = ("Track the two solid food discs. Checkered discs are poison." if p == FOOD
               else f"Letters move one cell right in reading order. First shift at +{7-p}.")
        label(d, 30, 1077, tip, 28, INK, True)
        label(d, 30, 1162, "All 15 forecasts use these same observations. Each predicts eight frames together without further learning.",
              23, DIM)
    else:
        t = h-1
        primary = t == PRIMARY[p]
        label(d, 24, 196, f"Forecast +{h}", 25, GOLD, True)
        label(d, 1768, 196, "Scoring frame" if primary else "Open recording 1001", 23, GOLD if primary else DIM, True, "rm")
        for j, heading in enumerate(("Actual", *HEADINGS)):
            label(d, 308+268*j, 250, heading, 24, INK, True, "mm")
        for a, arm in enumerate(ARMS):
            y = 286+337*a
            label(d, 22, y+120, arm, 24, LIGHT[a], True)
            im.paste(tile(data.future[p, t], 256), (180, y))
            for k in range(5):
                x = 448+268*k
                im.paste(tile(data.forecasts[-1, a, k, p, t], 256), (x, y))
                label(d, x+128, y+279, count_text(data.hits[-1, a, k, p, t], p), 20, INK, True, "mm")
                if primary:
                    score = data.scores[-1, a, k, int(p == FOOD)]
                    label(d, x+128, y+309, f"{score:.2f}% overall", 19, LIGHT[a], True, "mm")
        label(d, 24, 1307, "Counts score the displayed example. Overall percentages use all four open recordings at the scoring frame.", 21, DIM)
    label(d, 24, 1360, "Quarter uses quarter-rate AdamW. Split combines fast and slow weights. Slow reads only Split’s slow weights.",
          22, INK)
    return im


def sequence():
    for p in (FOOD, 3, 0, 6):
        for h in range(-23, 1):
            yield p, h, 1
        for h in range(1, 9):
            yield p, h, 6+36*(h == PRIMARY[p]+1)


def movie(data, path):
    writer = imageio_ffmpeg.write_frames(str(path), SIZE, fps=12, codec="libx264", quality=None,
                                         output_params=["-crf", "10", "-threads", "2"])
    writer.send(None)
    try:
        for p, h, repeats in sequence():
            rgb = frame(data, p, h).tobytes()
            for _ in range(repeats):
                writer.send(rgb)
    finally:
        writer.close()


def payload(data):
    # Pack eight scored images per checkpoint. Only visit 25 also needs full video strips.
    return dict(arms=ARMS, times=HEADINGS, scores=data.scores.tolist(), hits=data.hits.tolist(),
                history=[strip(x) for x in data.history], future=[strip(x) for x in data.future],
                visits=[[[strip(clips[np.arange(8), PRIMARY]) for clips in row] for row in group]
                        for group in data.forecasts],
                final=[[[strip(movie) for movie in clips] for clips in row] for row in data.forecasts[-1]])


def gallery(data, path):
    path.write_text(HTML.replace("PAYLOAD", json.dumps(payload(data), separators=(",", ":"))), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Recovery after Discs replay</title>
<style>
*{box-sizing:border-box}
body{background:#101923;color:#f4f8fc;font:16px/1.45 system-ui;margin:auto;max-width:1140px;padding:1rem}
h1,h2,p{margin:.4rem 0}h1{line-height:1.15;font-size:clamp(1.5rem,4vw,2.2rem)}h2{font-size:1.15rem}
p,label,small{color:#bfd0de}nav{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;margin:.7rem 0}
label,select{max-width:100%}button,select{background:#23384d;border:1px solid #43617a;color:inherit;font:inherit;padding:.35rem .5rem;border-radius:.35rem}
button{cursor:pointer}button:hover,[aria-pressed=true]{background:#18514b;border-color:#79ebd0}
[disabled]{opacity:.6;cursor:default}input{accent-color:#79ebd0;vertical-align:middle;max-width:100%}
#context{display:flex;gap:.9rem;align-items:center;flex-wrap:wrap;border-top:1px solid #41586c;padding:1rem 0}
#context figure{width:min(18%,150px)}#notes{flex:1 1 240px}
figure{margin:0;text-align:center;background:#192938;border-radius:.3rem;padding:.3rem;min-width:0}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated;margin:.3rem 0}
figcaption{font-weight:bold}small,strong{display:block}#timing{color:#ffd48a}
#scroll{overflow:auto}main{display:grid;grid-template-columns:6rem repeat(5,minmax(0,1fr));gap:.6rem}
main>*{grid-row:var(--a);grid-column:var(--t)}
main b{align-self:center;text-align:center}main .arm{color:var(--color)}
main .arm,main .time{background:#101923;padding:.18rem;position:sticky;left:0}
main figure strong{color:var(--color)}
footer{padding:.6rem 0;border-top:1px solid #41586c;margin-top:.8rem}
body.zoom main{min-width:1470px}
@media(max-width:760px){
body{padding:.6rem;font-size:.9rem}
nav{gap:.42rem}#context{gap:.5rem}#context figure{width:35%;max-width:160px}
#notes{flex-basis:100%}
main{grid-template-columns:3.6rem repeat(3,minmax(0,1fr));gap:.32rem;font-size:clamp(.7rem,2.8vw,.9rem)}
main>*{grid-row:var(--t);grid-column:var(--a)}
body.zoom main{min-width:840px}figure{padding:.2rem}
}
</style>
<h1>Recovery after Discs replay</h1>
<p>Each visit replays 1,000 Discs ticks after 40,000 ticks of letter shifts.
Compare a model’s predictions just before replay, at its end and after more letter training.</p>
<nav><button id="prev" aria-label="Previous visit">−</button><label>Visit <select id="visit"></select></label>
<button id="next" aria-label="Next visit">+</button>
<label>World <select id="world"><option value="food">Discs</option><option value="letters">A · Shift</option></select></label>
<label id="ageLabel" hidden>Letter age <select id="age"></select></label>
<label>Frame <select id="h"><option value="0">Scoring frame</option></select></label>
<button id="zoom" aria-pressed="false">Zoom</button></nav>
<section id="context"><figure><figcaption id="observed"></figcaption><div id="input"></div></figure>
<figure><figcaption id="actual"></figcaption><div id="target"></div></figure>
<div id="notes"><h2 id="timing"></h2>
<p id="explain"></p>
<label>Observation <input type="range" id="obs" min="1" max="24" value="24"></label>
<button id="last">Last input</button>
<p>Every forecast uses all 24 observations. Visit 25 also lets you inspect all eight forecast frames.</p>
</div></section>
<div id="scroll"><main></main></div>
<footer>
<p>Counts use the first example of recording 1001. Percentages cover all four open recordings on the scoring frame.</p>
<p>Quarter uses quarter-rate AdamW. Split combines fast and slow weights. Slow reads only Split’s slow weights.</p>
<p>The +500, +2k and +10k checks count letter ticks since replay ended. Visit 25’s follow-up is beyond one million letter ticks.</p>
</footer>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent),main=document.querySelector('main')
const colors=['#86c8ff','#ffac7f','#cfb1ff']
for(let j=1;j<=25;j++)$('visit').add(new Option(j+' / 25',j))
for(let i=0;i<7;i++)$('age').add(new Option(i,i))
for(let i=1;i<=8;i++)$('h').add(new Option('+'+i,i))
$('visit').value=25
$('age').value=3
function make(tag,parent,text=''){
 const el=document.createElement(tag)
 el.textContent=text
 parent.append(el)
 return el
}
function picture(parent,src,k){
 const c=make('canvas',parent),im=new Image()
 c.width=c.height=64
 im.onload=()=>c.getContext('2d').drawImage(im,k%8*64,Math.floor(k/8)*64,64,64,0,0,64,64)
 im.src='data:image/png;base64,'+src
}
function place(el,a,t){
 el.style.setProperty('--a',a+2)
 el.style.setProperty('--t',t+2)
 if(a>=0)el.style.setProperty('--color',colors[a])
}
function draw(){
 const j=+$('visit').value-1,food=$('world').value==='food',p=food?7:+$('age').value
 const scoring=food?8:7,obs=+$('obs').value
 $('prev').disabled=j===0
 $('next').disabled=j===24
 $('ageLabel').hidden=food
 $('h').disabled=j!==24
 if(j!==24)$('h').value=0
 const h=+$('h').value||scoring
 $('observed').textContent='Input '+obs
 $('actual').textContent='Actual +'+h
 $('input').replaceChildren()
 $('target').replaceChildren()
 picture($('input'),d.history[p],obs-1)
 picture($('target'),d.future[p],h-1)
 $('timing').textContent='Visit '+(j+1)+'   /   '+((j+1)*40000).toLocaleString('en-US')+' letter ticks before replay'
 $('explain').textContent=food?'Score both solid food discs at +8 within two pixels of their true centers. Checkered discs are poison.':
  'Score 16 letters at +7. Letters move one cell right in reading order. First shift at +'+(7-p)+'.'
 main.replaceChildren()
 d.times.forEach((name,k)=>{const el=make('b',main,name);el.className='time';place(el,-1,k)})
 d.arms.forEach((name,a)=>{
  const heading=make('b',main,name)
  heading.className='arm'
  place(heading,a,-1)
  d.times.forEach((_,k)=>{
   const fig=make('figure',main)
   place(fig,a,k)
   if(j===24)picture(fig,d.final[a][k][p],h-1)
   else picture(fig,d.visits[j][a][k],p)
   const count=d.hits[j][a][k][p][h-1]
   make('small',fig,count<0?'Scored at +8':count+(food?'/2 food':'/16 letters'))
   if(h===scoring)make('strong',fig,d.scores[j][a][k][food?1:0].toFixed(2)+'%')
  })
 })
}
for(const id of ['visit','world','age','obs','h'])$(id).oninput=draw
$('prev').onclick=()=>{$('visit').value-- ;draw()}
$('next').onclick=()=>{$('visit').value++ ;draw()}
$('last').onclick=()=>{$('obs').value=24;draw()}
$('zoom').onclick=()=>$('zoom').setAttribute('aria-pressed',document.body.classList.toggle('zoom'))
draw()
</script></html>"""


def render(out):
    data = load(out)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    accuracy(data.scores, out/"images"/"accuracy.png")
    still(data, out/"images"/"forecast.png")
    gallery(data, out/"comparison.html")
    movie(data, out/"videos"/"forecast.mp4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
