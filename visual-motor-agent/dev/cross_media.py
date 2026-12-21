"""Tasks 00255–256. Matched examples before an absence, at its end and after return."""
import argparse
from itertools import groupby
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_data as D
from folio_media import BG, CARD, Clip, DIM, GOLD, GREEN, INK, label, strip, symbol, tile
from held_media import scan
import readme_images as R
import shift_media as M


SIZE = (1792, 1056)
SAVES = (960000, 1200000, 1206000)
STAGES = ("Before gap", "240k away", "6k back")
# The same shuffles as the earlier shift studies, plus one origin per open motion recording.
DISCS = (0, 273, 546, 819)
NAMES = {"A": "A · Shift", "D": "D · Replace", "Discs": "Discs"}


class Motion(NamedTuple):
    pixels: np.ndarray
    food: int
    eligible: int


class Sample(NamedTuple):
    test: str
    recording: int
    age: int
    history: np.ndarray
    actual: Clip | Motion
    optical: Clip | Motion
    forecasts: dict

    def clips(self):
        return self.actual, self.optical, *(self.forecasts[t] for t in SAVES)


def read_pages(folder, test, saves):
    ref = D.exam(test)

    def archive(source):
        with np.load(folder/f"{test}_{source}.npz", allow_pickle=False) as f:
            x = f["pixels"]
            if x.shape != (7, 128, 8, 64, 64) or x.dtype != np.uint8:
                raise ValueError("Invalid letter movie")
            return [[scan(x[p, i].copy()) for i in M.CASES] for p in range(7)]

    optical = archive("optical")
    forecasts = {t: archive(f"forecast_{t}") for t in saves}
    result = []
    for p in range(7):
        examples = []
        for k, i in enumerate(M.CASES):
            actual = scan(D.render(ref["future"][p, i]))
            np.testing.assert_array_equal(actual.ids, M.GLYPHS[ref["future"][p, i]])
            examples.append(Sample(test, int(ref["recordings"][i]), p, D.render(ref["history"][p, i]),
                                   actual, optical[p][k], {t: movies[p][k] for t, movies in forecasts.items()}))
        result.append(examples)
    return result


def read_discs(folder, saves):
    import cross_discs as discs

    indices = np.array(DISCS)

    def clips(x):
        if x.dtype != np.uint8 or x.shape != (1024, 8, 64, 64):
            raise ValueError("Invalid motion movie")
        subset = x[indices]
        food = discs.read(indices, subset[:, 7])["food"]
        return [Motion(movie, int(hits), int(n)) for movie, hits, n in
                zip(subset, food["hits"], food["n"], strict=True)]

    def archive(name):
        with np.load(folder/f"Discs_{name}.npz", allow_pickle=False) as f:
            return clips(f["pixels"])

    history, future = discs.cases()
    actual, optical = clips(future), archive("optical")
    predictions = {t: archive(f"forecast_{t}") for t in saves}
    # The letter age selector leaves the motion example fixed.
    return [[Sample("Discs", int(D.S.OPEN[i//256]), -1, history[i].copy(), actual[k], optical[k],
                    {t: shots[k] for t, shots in predictions.items()}) for k, i in enumerate(DISCS)]]


def load(out):
    folder = out/"Run"
    info = json.loads((folder/"info.json").read_text())
    tests, saves = info["tests"], info["saves"]
    if (tests not in (["A", "D"], ["A", "Discs"]) or saves != sorted(set(saves))
            or not set(SAVES).issubset(saves)):
        raise ValueError("Expected both tests and all three retention checkpoints")
    examples = {test: read_discs(folder, saves) if test == "Discs" else read_pages(folder, test, saves)
                for test in tests}
    for p in range(7):
        for i in range(len(M.CASES)):
            a, b = pair_at(examples, p, i)
            if a.recording != b.recording:
                raise ValueError("Mismatched recordings")
            if b.test == "D":
                np.testing.assert_array_equal(a.history[-1], b.history[-1])
    return examples


def pair_at(examples, p, i):
    return [rows[p if test != "Discs" else 0][i] for test, rows in examples.items()]


def paired(pair, h, tick):
    """Both predictions must be correct at a cell whose two targets differ."""
    a, d = pair
    x, y = (s.actual.ids[h-1] for s in pair)
    disagree = x != y
    hits = (x == a.forecasts[tick].ids[h-1]) & (y == d.forecasts[tick].ids[h-1])
    return int((hits & disagree).sum()), int(disagree.sum())


def note(s, clip, h):
    if s.test == "Discs":
        return f"{clip.food}/{clip.eligible} food" if h == 8 else "Scored at +8"
    hit = clip.ids[h-1] == s.actual.ids[h-1]
    return f"{hit.sum()}/16 · {(hit & clip.clear[h-1]).sum()} clear"


def title(other):
    return "When substitutions return" if other == "D" else "When moving discs return"


def timing(age):
    return list(range(-23, 1))+[h for h in range(1, 9)
                                for _ in range(4+6*(h == 7-age)+12*(h == 7)+10*(h == 8))]


def history(im, pair, h):
    d = ImageDraw.Draw(im)
    i = h+23
    for j, sample in enumerate(pair):
        x = 32+896*j
        label(d, x, 195, NAMES[sample.test], 27, INK, True)
        label(d, x+816, 195, f"Observation {i+1} of 24", 22, GOLD, True, "rm")
        im.paste(tile(sample.history[i], 384), (x, 245))
        for k in range(24):
            xx, yy = x+408+68*(k%6), 279+86*(k//6)
            d.rectangle((xx, yy, xx+63, yy+63), fill=CARD)
            if k <= i:
                im.paste(tile(sample.history[k], 64), (xx, yy))
            if k == i:
                d.rectangle((xx-2, yy-2, xx+65, yy+65), outline=GOLD, width=2)
    letters = pair[1].test == "D"
    label(d, 32, 716, "A moves every letter one cell to the right in reading order.", 22, INK, True)
    if letters:
        label(d, 928, 716, "D changes each letter in place. The cycle repeats.", 22, INK, True)
        label(d, 928, 792, " → ".join(D.S.LETTERS[i] for i in D.CYCLE), 20, GOLD, True)
        label(d, 32, 792, "Cell 16 wraps to cell 1.", 22, GOLD, True)
    else:
        label(d, 928, 716, "In Discs, follow the two solid food discs.", 22, INK, True)
        label(d, 928, 792, "Checkered discs are poison.", 22, GOLD, True)
        label(d, 32, 792, "Every seven ticks the page shifts.", 22, GOLD, True)
    label(d, 32, 910, "At each checkpoint the same predictor sees these 24 frames and forecasts eight together.",
          24, INK)
    label(d, 32, 978, "The inputs and targets stay fixed across training checkpoints. No learning occurs during these examples.",
          21, DIM)


def frame(pair, h):
    s, other = pair
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 45, title(other.test), 36, INK, True)
    label(d, 1768, 45, f"Recording {s.recording}    /    Letter age {s.age}    /    First change at +{7-s.age}",
          23, GOLD, True, "rm")
    label(d, 24, 107, f"Alternate A and {other.test} for 960k ticks. Train on A alone for 240k. Return to {other.test} for 6k.",
          23, DIM)
    d.line((24, 145, 1768, 145), fill=CARD, width=2)
    if h <= 0:
        history(im, pair, h)
        return im

    label(d, 24, 189, f"Frame +{h}", 22, GOLD, True)
    for j, text in enumerate(("Last input", "Actual", "Reconstruction", *STAGES)):
        mid = 308+268*j
        label(d, mid, 190, text, 23, GREEN if j >= 3 else INK, True, "mm")
        lower = ("Observed", f"Target +{h}", "True clip")[j] if j < 3 else f"{SAVES[j-3]:,} ticks"
        label(d, mid, 230, lower, 18, DIM, anchor="mm")
    for row, sample in enumerate(pair):
        y = 262+330*row
        label(d, 20, y+103, NAMES[sample.test], 21, INK, True)
        metric = "Food +8" if sample.test == "Discs" else "Letters +7"
        label(d, 20, y+144, metric, 18, GOLD, True)
        im.paste(tile(sample.history[-1], 256), (180, y))
        for j, c in enumerate(sample.clips(), 1):
            x = 180+268*j
            im.paste(tile(c.pixels[h-1], 256), (x, y))
            value = note(sample, c, h) if j >= 2 else f"Actual +{h}"
            label(d, x+128, y+280, value, 19, INK if j >= 2 else DIM, True, "mm")
    d.line((24, 911, 1768, 911), fill=CARD, width=2)
    if other.test == "D":
        label(d, 24, 951, "Correct under both rules where the targets differ", 22, INK, True)
        for j, tick in enumerate(SAVES):
            both, n = paired(pair, h, tick)
            label(d, 1112+268*j, 951, f"{both}/{n}" if n else "Same targets", 22, GREEN, True, "mm")
        foot = "At +7 every letter has changed once. Clear hits require a close pixel match to the correct letter."
    else:
        label(d, 24, 951, "Compare changed letters at +7 and food positions at +8. Each row has its own score.", 22, INK, True)
        foot = "Food counts locations within two pixels of the true centers. Clear letter hits require a close pixel match."
    label(d, 24, 1008, foot, 21, DIM)
    return im


def still(examples, path):
    im = Image.new("RGB", (960, 1152), R.SURFACE)
    d = ImageDraw.Draw(im)
    other = list(examples)[1]
    label(d, 16, 28, title(other), 25, R.INK, True)
    label(d, 16, 67, f"Alternate A and {other} for 960k ticks. Continue on A alone for 240k. Train on {other} for 6k more.",
          16, R.MUTED_INK)
    for i, (p, n) in enumerate(((0, 2), (6, 1))):
        pair = pair_at(examples, p, n)
        y = 187+i*471
        label(d, 16, y-78, f"Recording {pair[0].recording}    /    Letter age {p}    /    First change at +{7-p}",
              17, R.INK, True)
        for j, name in enumerate(("Last input", "Actual", "Rebuilt", *STAGES)):
            label(d, 180+140*j, y-41, name, 14, R.INK, True, "mm")
            if j >= 3:
                label(d, 180+140*j, y-18, f"{SAVES[j-3]:,} ticks", 13, R.MUTED_INK, anchor="mm")
        for a, s in enumerate(pair):
            top = y+172*a
            h = 8 if s.test == "Discs" else 7
            label(d, 10, top+43, NAMES[s.test], 13, R.INK, True)
            label(d, 10, top+77, f"Frame +{h}", 14, R.MUTED_INK)
            im.paste(tile(s.history[-1], 128), (116, top))
            for j, c in enumerate(s.clips(), 1):
                x = 116+140*j
                im.paste(tile(c.pixels[h-1], 128), (x, top))
                if j >= 2:
                    label(d, x+64, top+146, note(s, c, h), 13, R.INK, anchor="mm")
        if other == "D":
            label(d, 16, y+358, "Both correct where targets differ", 15, R.INK, True)
            for j, tick in enumerate(SAVES):
                count, total = paired(pair, 7, tick)
                label(d, 600+140*j, y+358, f"{count}/{total}", 15, R.INK, True, "mm")
        d.line((16, y+379, 944, y+379), fill=R.GRID, width=2)
    extra = ("D replaces letters in place." if other == "D" else "Discs counts food centers within two pixels at +8.")
    label(d, 16, 1068, "A shifts letters right around a ring. "+extra, 16, R.INK)
    label(d, 16, 1106, "Rebuilt shows the true future through the frozen codec. Clear hits require a close match to the correct glyph.",
          15, R.MUTED_INK)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast comparison")


def payload(sample, ticks):
    def pack(clip):
        info = dict(image=strip(clip.pixels))
        if isinstance(clip, Motion):
            info.update(food=clip.food, eligible=clip.eligible)
        else:
            info.update(ids=clip.ids.tolist(), clear=clip.clear.tolist())
        return info

    return dict(history=strip(sample.history), recording=sample.recording, age=sample.age,
                shots=[pack(c) for c in (sample.actual, sample.optical, *(sample.forecasts[t] for t in ticks))])


def gallery(examples, out):
    other = list(examples)[1]
    ticks = list(examples["A"][0][0].forecasts)
    tests = {test: [[payload(s, ticks) for s in row] for row in rows] for test, rows in examples.items()}
    scores = {}
    summary = out/"summary.json"
    if summary.exists():
        points = json.loads(summary.read_text())["Run"]["checkpoints"]
        for t in ticks:
            pt = points[str(t)]
            score = f"All open tests   ·   A at +7   {pt['pct']['A']:.1f}%"
            if other == "D":
                d = pt["pairs"]["disagree"]
                score += (f"   ·   D at +7   {pt['pct']['D']:.1f}%"
                          f"   ·   Both on differing targets   {100*d['both']/d['total']:.1f}%")
            else:
                score += f"   ·   Discs food at +8   {pt['pct']['Discs']:.1f}%"
            scores[t] = score
    data = dict(ticks=ticks, tests=tests, scores=scores, cycle=" → ".join(D.S.LETTERS[i] for i in D.CYCLE),
                names=NAMES, letters=[symbol(i, True) for i in range(M.BLANK+1)])
    html = HTML.replace("HEADLINE", title(other)).replace("PAYLOAD", json.dumps(data, separators=(",", ":")))
    (out/"comparison.html").write_text(html, encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HEADLINE</title>
<style>
*{box-sizing:border-box}
body{background:#101922;color:#eef4fc;font:16px/1.45 system-ui;margin:auto;max-width:1080px;padding:1rem}
h1,h2,p{margin:.4rem 0}h1{line-height:1.15;font-size:clamp(1.6rem,4vw,2.2rem)}h2{font-size:1.15rem}
p,label,small{color:#bfd0de}nav,header{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
nav{margin:.7rem 0}header{justify-content:space-between}strong{color:#79ebd0}
button,select{background:#23384d;border:1px solid #43617a;color:inherit;font:inherit;padding:.36rem;border-radius:.3rem;max-width:100%}
button{cursor:pointer}button:hover,[aria-pressed=true]{background:#18514b;border-color:#79ebd0}
input{accent-color:#79ebd0;vertical-align:middle;max-width:100%}
article{border-top:1px solid #41586c;padding:.5rem 0;margin-top:.75rem}
.row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem}
figure{min-width:0;margin:0;text-align:center;background:#192938;border-radius:.3rem;padding:.35rem}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated;margin:.3rem 0}
article>canvas{cursor:pointer}
figcaption{font-weight:bold}code{font-size:clamp(.85rem,2vw,1.1rem);color:#ffc286;letter-spacing:.16em;display:block}
code b{color:#79ebd0}small{display:block}#joint,#timing{color:#ffd48a}#score{display:block}
@media(max-width:680px){body{padding:.55rem;font-size:.9rem}.row{grid-template-columns:1fr 1fr;gap:.6rem}article>canvas{min-height:22px}}
body.zoom .row{grid-template-columns:1fr 1fr}
@media(max-width:680px){body.zoom .row{grid-template-columns:1fr}}
</style>
<h1>HEADLINE</h1>
<p id="intro"></p>
<nav><label>Recording <select id="rec"></select></label><label>Letter age <select id="age"></select></label>
<label>Training ticks <select id="tick"></select></label></nav>
<nav><button data-t="960000">Before gap</button><button data-t="1200000">240k away</button>
<button data-t="1206000">6k back</button><strong id="score"></strong></nav>
<nav><label>Input <input type="range" id="obs" min="1" max="24" value="24"></label>
<button id="last">Last input</button><label>Forecast <select id="h"><option value="0">Scoring frames</option></select></label>
<button id="onset">First letter change</button><button id="zoom" aria-pressed="false">Zoom</button></nav>
<p id="timing"></p><strong id="joint"></strong>
<main></main>
<p>Click any input strip to inspect one of the 24 observations. The model always sees the full strip.
Each forecast covers eight frames in one step. Reconstruction passes the true clip through the frozen codec.</p>
<p>The reader chooses among 65 glyphs and a blank at each cell in reading order. Green letters match the target.
A clear hit also requires a close pixel match. A dot marks a blank, an underscore a space and ↵ a line break.</p>
<p id="detail"></p>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id), d=JSON.parse($('data').textContent)
const other=Object.keys(d.tests)[1], motion=other==='Discs', main=document.querySelector('main')
$('intro').textContent='Alternate A and '+other+' every 500 ticks for 960k ticks. Train only on A for 240k. Return to '+other+' for 6k.'
$('detail').textContent=motion?'Discs stays fixed as letter age changes. At +8, each solid food disc counts if detected within two pixels of its center. Checkered discs are poison.':
'D replaces each letter in place and repeats the cycle   '+d.cycle
d.tests.A[0].forEach((s,i)=>$('rec').add(new Option(s.recording,i)))
for(let i=0;i<7;i++) $('age').add(new Option(i,i))
for(let i=1;i<=8;i++) $('h').add(new Option('+'+i,i))
for(const t of d.ticks){
 const stage=t===0?'start':t<960000?'alternating':t===960000?'before gap':
   t<=1200000?(t-960000)/1000+'k away':(t-1200000)/1000+'k back'
 $('tick').add(new Option(t.toLocaleString('en-US')+' · '+stage,t))
}
$('tick').value=960000
function make(tag,parent,text=''){
 const el=document.createElement(tag)
 el.textContent=text
 parent.append(el)
 return el
}
function picture(parent,src,pos,strip=false){
 const c=make('canvas',parent),ctx=c.getContext('2d'),im=new Image()
 c.width=strip?1536:64
 c.height=64
 im.onload=()=>{
  for(let i=0;i<(strip?24:1);i++){
   const k=strip?i:pos
   ctx.drawImage(im,k%8*64,Math.floor(k/8)*64,64,64,i*64,0,64,64)
  }
  if(strip){
   ctx.strokeStyle='#ffcc66'
   ctx.lineWidth=5
   ctx.strokeRect(pos*64+3,3,58,58)
  }
 }
 im.src='data:image/png;base64,'+src
 if(strip)c.onclick=e=>{
  $('obs').value=1+Math.floor(24*e.offsetX/c.clientWidth)
  draw()
 }
}
function draw(){
 const p=+$('age').value,rec=+$('rec').value,t=+$('tick').value,h=+$('h').value,i=+$('obs').value-1
 const j=d.ticks.indexOf(t)+2
 main.replaceChildren()
 $('score').textContent=d.scores[t]||''
 $('timing').textContent='First letter change at +'+(7-p)+'   ·   Input '+(i+1)+' of 24   ·   Forecast after '+t.toLocaleString('en-US')+' training ticks'
 for(const b of document.querySelectorAll('[data-t]')) b.setAttribute('aria-pressed',+b.dataset.t===t)
 for(const test of ['A',other]){
  const isDisc=test==='Discs',s=d.tests[test][isDisc?0:p][rec],k=(h||(isDisc?8:7))-1
  const section=make('article',main),head=make('header',section)
  make('h2',head,d.names[test]+'   /   +'+(k+1))
  make('small',head,isDisc?'Solid food discs · scored at +8':test==='A'?'Shift right with wrap · scored at +7':'Replace in place · scored at +7')
  picture(section,s.history,i,true)
  const row=make('div',section)
  row.className='row'
  const obs=make('figure',row)
  make('figcaption',obs,i===23?'Last input':'Input '+(i+1))
  picture(obs,s.history,i)
  for(const [index,name] of [[0,'Actual'],[1,'Reconstruction'],[j,'Forecast']]){
   const fig=make('figure',row),clip=s.shots[index]
   make('figcaption',fig,name)
   picture(fig,clip.image,k)
   if(isDisc){
    make('small',fig,k===7?clip.food+'/'+clip.eligible+' food':'Scored at +8')
   }else{
    let n=0,clear=0
    const text=make('code',fig)
    clip.ids[k].forEach((id,l)=>{
     const ok=id===s.shots[0].ids[k][l]
     if(ok){n++;if(clip.clear[k][l])clear++}
     if(l===8)make('br',text)
     make(ok?'b':'span',text,d.letters[id])
    })
    if(index)make('small',fig,n+'/16 · '+clear+' clear')
   }
  }
 }
 if(!motion){
  const [a,b]=[d.tests.A[p][rec].shots,d.tests.D[p][rec].shots],k=(h||7)-1
  let n=0,total=0
  a[0].ids[k].forEach((id,l)=>{
   const y=b[0].ids[k][l]
   if(id!==y){total++;if(a[j].ids[k][l]===id&&b[j].ids[k][l]===y)n++}
  })
  $('joint').textContent=total?'This example   ·   Both correct on '+n+'/'+total+' differing targets':'Both rules have the same targets in this frame.'
 }
}
for(const b of document.querySelectorAll('[data-t]')) b.onclick=()=>{$('tick').value=b.dataset.t;draw()}
for(const id of ['rec','age','tick','h','obs']) $(id).oninput=draw
$('last').onclick=()=>{$('obs').value=24;draw()}
$('onset').onclick=()=>{$('h').value=7-$('age').value;draw()}
$('zoom').onclick=()=>$('zoom').setAttribute('aria-pressed',document.body.classList.toggle('zoom'))
draw()
</script></html>"""


def render(out):
    examples = load(out)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    still(examples, out/"images"/"forecast.png")
    gallery(examples, out)
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                        quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for p in range(7):
            pair = pair_at(examples, p, p % len(M.CASES))
            for h, repeats in groupby(timing(p)):
                rgb = frame(pair, h).tobytes()
                for _ in repeats:
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
