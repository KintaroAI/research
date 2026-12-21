"""Tasks 00257–259. Fixed open examples of relearning, reverse practice and spaced visits."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_media as C
from folio_media import BG, BLANK, CARD, DIM, GOLD, GREEN, INK, label, symbol, tile
import readme_images as R


RECALL = ("Experienced", "Letters", "Fresh")
REVERSE = ("Reverse",)
VISITS = ("G240", "G120", "G60", "G40", "G20")
# One preselected example per open recording, including the two vm241 figure cases.
AGES = (3, 6, 0, 5)
TESTS = ("A", "Discs")
HORIZONS = (7, 8)
SIZE = C.SIZE


class Stage(NamedTuple):
    name: str
    keys: list
    headings: list


class Trial(NamedTuple):
    title: str
    description: str
    detail: str
    stages: list


def schedule(out):
    groups = [arms for arms in (RECALL, REVERSE, VISITS)
              if any((out/arm/"info.json").exists() for arm in arms)]
    if len(groups) != 1:
        raise ValueError("Expected one recall experiment")
    plan = {}
    for arm in groups[0]:
        saves = json.loads((out/arm/"info.json").read_text())["saves"]
        if arm in VISITS:
            gap = int(arm[1:])*1000
            expected = [0, *range(gap, 246000, gap+gap//40), 246000]
        elif arm in REVERSE:
            expected = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
        else:
            expected = [0, 500, 1000, 2000, 6000]
        if saves != expected:
            raise ValueError(f"Wrong checkpoint times for {arm}")
        plan[arm] = saves
    return plan


def trial(plan):
    if tuple(plan) == RECALL:
        stages = [Stage(name, [(arm, tick) for arm in plan], list(plan))
                  for name, tick in (("Start", 0), ("After 2k Discs ticks", 2000), ("After 6k Discs ticks", 6000))]
        return Trial("Does prior Discs training help?",
                     "Three predictors watch the same 6,000 Discs frames. All three start with reset optimizers.",
                     "Experienced saw shifts and Discs. Letters saw shifts and substitutions. Fresh starts untrained.", stages)
    if tuple(plan) == REVERSE:
        keys = [("Reverse", t) for t in (0, 12000, 48000, 96000, 240000)]
        return Trial("Do letters survive Discs practice?",
                     "One predictor continues from 960k ticks of alternating A and Discs. Only Discs appears for the next 240k.",
                     "Each column gives elapsed Discs training since the fork. The optimizer continues unchanged.",
                     [Stage("Discs training", keys, ["Start", "12k", "48k", "96k", "240k"])])
    stages = [Stage(name, [(arm, saves[index]) for arm, saves in plan.items()],
                    [arm[1:]+"k gap" for arm in plan])
              for name, index in (("Before last visit", -2), ("After last visit", -1))]
    return Trial("How far apart can Discs visits be?",
                 "Each predictor alternates a block of A with a short Discs visit. The headings give the length of each A block.",
                 "Prior Discs exposure varies before the last visit. All finish at 240k A ticks and 6k Discs ticks.", stages)


def load(out, plan):
    """Share targets, histories and optical controls across arms after checking equality."""
    examples = []
    for arm, saves in plan.items():
        pages = C.read_pages(out/arm, "A", saves)
        motion = C.read_discs(out/arm, saves)[0]
        for i, p in enumerate(AGES):
            pair = [pages[p][i], motion[i]]
            if pair[0].recording != pair[1].recording:
                raise ValueError("Unexpected example order")
            if i == len(examples):
                examples.append([s._replace(forecasts={}) for s in pair])
            for base, source in zip(examples[i], pair, strict=True):
                np.testing.assert_array_equal(base.history, source.history)
                np.testing.assert_array_equal(base.actual.pixels, source.actual.pixels)
                np.testing.assert_array_equal(base.optical.pixels, source.optical.pixels)
                base.forecasts.update({(arm, t): clip for t, clip in source.forecasts.items()})
    return examples


def checkpoint(key):
    arm, t = key
    if arm in VISITS:
        if t in (0, 246000):
            return f"{arm} · {'start' if not t else '246k endpoint'}"
        gap = int(arm[1:])*1000
        visits = t//(gap+gap//40)
        return f"{arm} · before visit {visits+1} · {t:,} ticks"
    return f"{arm} · {t:,} ticks"


def panels(sample, stage):
    # All layouts have six columns. Relearning includes two additional controls.
    items = [("Actual", sample.actual)]
    if len(stage.keys) == 3:
        items = [("Last input", None), *items, ("Rebuilt", sample.optical)]
    items.extend((name, sample.forecasts[key]) for name, key in zip(stage.headings, stage.keys, strict=True))
    return items


def row_data(sample, stage, h):
    for heading, clip in panels(sample, stage):
        if clip is None:
            yield heading, sample.history[-1], ""
        else:
            note = C.note(sample, clip, h) if heading != "Actual" else ""
            yield heading, clip.pixels[h-1], note


def still(spec, examples, path):
    groups = [(stage, examples[0]) for stage in spec.stages]
    if len(groups) == 1:
        groups.append((spec.stages[0], examples[2]))
    im = Image.new("RGB", (960, 215+426*len(groups)), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 16, 26, spec.title, 25, R.INK, True)
    for j, text in enumerate((spec.description, spec.detail)):
        label(d, 16, 64+26*j, text, 15, R.MUTED_INK)
    for i, (stage, pair) in enumerate(groups):
        y = 183+426*i
        label(d, 16, y-54, stage.name, 18, R.INK, True)
        label(d, 944, y-54, f"Recording {pair[0].recording}    /    Letter age {pair[0].age}",
              15, R.MUTED_INK, True, "rm")
        for a, (s, h) in enumerate(zip(pair, HORIZONS, strict=True)):
            top = y+172*a
            label(d, 12, top+48, "A · Shift" if a == 0 else "Discs", 15, R.INK, True)
            label(d, 12, top+78, f"Frame +{h}", 14, R.MUTED_INK)
            for j, (heading, pixels, note) in enumerate(row_data(s, stage, h)):
                x = 116+140*j
                if a == 0:
                    label(d, x+64, y-21, heading, 14, R.INK, True, "mm")
                im.paste(tile(pixels, 128), (x, top))
                if note:
                    label(d, x+64, top+146, note, 13, R.INK, anchor="mm")
        d.line((16, y+343, 944, y+343), fill=R.GRID, width=2)
    extra = ("Rebuilt shows the true future through the frozen codec." if len(spec.stages) == 3
             else "The examples show individual predictions. See the report for scores across all open recordings.")
    label(d, 16, im.height-71, "Clear letters closely match the correct glyph. Food counts centers within two pixels of the target.",
          15, R.INK)
    label(d, 16, im.height-36, extra, 15, R.MUTED_INK)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        # Preserve all 256 grayscale values in a single channel.
        im.convert("L").save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized forecast figure")


def frame(spec, pair, stage, h):
    """Negative through zero shows input. None shows each test's primary horizon."""
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    a = pair[0]
    label(d, 24, 45, spec.title, 34, INK, True)
    label(d, 1768, 45, f"Recording {a.recording}    /    Letter age {a.age}    /    First change at +{7-a.age}",
          22, GOLD, True, "rm")
    label(d, 24, 107, spec.description, 22, DIM)
    d.line((24, 145, 1768, 145), fill=CARD, width=2)
    if h is not None and h <= 0:
        for j, s in enumerate(pair):
            x = 32+896*j
            label(d, x, 205, C.NAMES[s.test], 27, INK, True)
            label(d, x+816, 205, f"Observation {h+24} of 24", 22, GOLD, True, "rm")
            im.paste(tile(s.history[h+23], 384), (x, 255))
            for k in range(24):
                xx, yy = x+408+68*(k%6), 283+86*(k//6)
                if k <= h+23:
                    im.paste(tile(s.history[k], 64), (xx, yy))
                else:
                    d.rectangle((xx, yy, xx+63, yy+63), fill=CARD)
                if k == h+23:
                    d.rectangle((xx-2, yy-2, xx+65, yy+65), outline=GOLD, width=2)
        label(d, 32, 731, "Every seven ticks the letters shift one cell right.", 23, INK, True)
        label(d, 928, 731, "Follow the two solid food discs.", 23, INK, True)
        label(d, 32, 802, "Cell 16 wraps to cell 1 in reading order.", 21, GOLD)
        label(d, 928, 802, "Checkered discs are poison.", 21, GOLD)
        label(d, 32, 889, "Each forecast uses the same 24 observations and predicts eight frames together.", 23, INK)
    else:
        label(d, 24, 185, stage.name, 25, GOLD, True)
        label(d, 1768, 185, "Scoring frames" if h is None else f"Forecast +{h}", 23, GOLD, True, "rm")
        for i, s in enumerate(pair):
            top = 265+330*i
            t = HORIZONS[i] if h is None else h
            label(d, 24, top+105, C.NAMES[s.test], 22, INK, True)
            label(d, 24, top+149, f"Frame +{t}", 20, GOLD, True)
            for j, (heading, pixels, note) in enumerate(row_data(s, stage, t)):
                x = 180+268*j
                if i == 0:
                    color = GREEN if j >= 6-len(stage.keys) else INK
                    label(d, x+128, 232, heading, 23, color, True, "mm")
                im.paste(tile(pixels, 256), (x, top))
                if note:
                    label(d, x+128, top+280, note, 19, INK, True, "mm")
        label(d, 24, 939, "Score letters at +7 and food locations at +8. Clear hits closely match the correct glyph. Food must be within two pixels.",
              21, DIM)
    label(d, 24, 1004, spec.detail, 22, INK)
    return im


def gallery(spec, examples, path):
    keys = list(examples[0][0].forecasts)
    stages = spec.stages
    focus = stages[1] if len(stages) == 3 else stages[0]
    first, second = focus.keys[0], focus.keys[1 if len(stages) == 3 else -1]
    data = dict(description=spec.description, detail=spec.detail,
                keys=keys, names=[checkpoint(key) for key in keys],
                focus=[keys.index(first), keys.index(second)],
                examples=[[C.payload(s, keys) for s in pair] for pair in examples],
                letters=[symbol(i, True) for i in range(BLANK+1)])
    html = HTML.replace("HEADLINE", spec.title).replace("PAYLOAD", json.dumps(data, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>HEADLINE</title>
<style>
*{box-sizing:border-box}
body{background:#101922;color:#eef4fc;font:16px/1.45 system-ui;margin:auto;max-width:1200px;padding:1rem}
h1,h2,p{margin:.4rem 0}h1{line-height:1.15;font-size:clamp(1.6rem,4vw,2.2rem)}h2{font-size:1.15rem}
p,label,small{color:#bfd0de}nav{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap;margin:.7rem 0}
label,select{max-width:100%}button,select{background:#23384d;border:1px solid #43617a;color:inherit;font:inherit;padding:.35rem;border-radius:.35rem}
button{cursor:pointer}button:hover,[aria-pressed=true]{background:#18514b;border-color:#79ebd0}
input{accent-color:#79ebd0;vertical-align:middle;max-width:100%}
article{border-top:1px solid #41586c;padding:.5rem 0;margin-top:.75rem}
.row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:.6rem}
figure{margin:0;text-align:center;background:#192938;border-radius:.3rem;padding:.3rem}
canvas{display:block;width:100%;height:auto;image-rendering:pixelated;margin:.3rem 0}
figcaption{font-weight:bold}code{font-size:clamp(.85rem,2vw,1.1rem);color:#ffc286;letter-spacing:.1em;display:block}
code b,strong{color:#79ebd0}small{display:block}#timing{color:#ffd48a}
body.zoom .row{grid-template-columns:repeat(6,minmax(0,1fr))}
body.zoom figure{grid-column:span 2}body.zoom figure:nth-child(n+4){grid-column:span 3}
@media(max-width:820px){body{padding:.55rem;font-size:.9rem}.row{grid-template-columns:repeat(6,minmax(0,1fr));gap:.4rem}
figure{grid-column:span 2;font-size:.8rem}figure:nth-child(n+4){grid-column:span 3}
body.zoom .row{display:block}body.zoom figure{margin-bottom:.6rem}}
</style>
<h1>HEADLINE</h1>
<p id="intro"></p><p id="detail"></p>
<nav><label>Recording <select id="rec"></select></label>
<label>Input <input type="range" id="obs" min="1" max="24" value="24"></label>
<button id="last">Last input</button><label>Forecast <select id="h"><option value="0">Scoring frames</option></select></label>
<button id="onset">First shift</button><button id="zoom" aria-pressed="false">Zoom</button></nav>
<nav><label>Left <select id="left"></select></label><label>Right <select id="right"></select></label></nav>
<div id="timing"></div><main></main>
<p>Only the selected observation changes when you move the input slider. Each forecast always uses all 24 observations
and predicts eight frames together. Rebuilt passes the true clip through the frozen codec.</p>
<p>Green letters match the target. The main letter score uses +7. Clear hits also require a close pixel match.
The reader checks 65 glyphs and a blank in reading order. A dot marks a blank, an underscore a space and ↵ a line break.
At +8, each solid food disc counts if detected within two pixels. Checkered discs are poison.</p>
<p>Each score is for the displayed example. All checkpoints use the same open examples.</p>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id),d=JSON.parse($('data').textContent),main=document.querySelector('main')
$('intro').textContent=d.description
$('detail').textContent=d.detail
d.examples.forEach(([s],i)=>$('rec').add(new Option(s.recording+' · age '+s.age,i)))
for(let i=1;i<=8;i++)$('h').add(new Option('+'+i,i))
for(const id of ['left','right'])d.names.forEach((name,i)=>$(id).add(new Option(name,i)))
$('left').value=d.focus[0]
$('right').value=d.focus[1]
function make(tag,parent,text=''){
 const el=document.createElement(tag)
 el.textContent=text
 parent.append(el)
 return el
}
function panel(row,heading,src,pos){
 const fig=make('figure',row)
 make('figcaption',fig,heading)
 const c=make('canvas',fig),im=new Image()
 c.width=c.height=64
 im.onload=()=>c.getContext('2d').drawImage(im,pos%8*64,Math.floor(pos/8)*64,64,64,0,0,64,64)
 im.src='data:image/png;base64,'+src
 return fig
}
function description(index){
 const [arm,t]=d.keys[index]
 if(arm.startsWith('G')){
  const gap=Number(arm.slice(1))*1000
  const a=t===246000?240000:Math.ceil(t/(gap+gap/40))*gap
  return arm+' · '+a.toLocaleString('en-US')+' A + '+(t-a).toLocaleString('en-US')+' Discs'
 }
 return d.names[index]
}
function draw(){
 const pair=d.examples[+$('rec').value],h=+$('h').value,obs=+$('obs').value
 main.replaceChildren()
 $('timing').textContent='Input '+obs+' of 24   ·   First shift at +'+(7-pair[0].age)
 pair.forEach((s,test)=>{
  const k=(h||(test?8:7))-1,section=make('article',main)
  make('h2',section,(test?'Discs':'A · Shift')+'   /   +'+(k+1))
  const row=make('div',section)
  row.className='row'
  panel(row,'Input '+obs,s.history,obs-1)
  for(const [idx,name] of [[0,'Actual'],[1,'Rebuilt'],[2+Number($('left').value),'Left'],[2+Number($('right').value),'Right']]){
   const clip=s.shots[idx],fig=panel(row,name,clip.image,k)
   if(test){
    make('small',fig,k===7?clip.food+'/'+clip.eligible+' food':'Scored at +8')
   }else{
    const text=make('code',fig)
    let n=0,clear=0
    clip.ids[k].forEach((id,l)=>{
     const ok=id===s.shots[0].ids[k][l]
     if(ok){n++;if(clip.clear[k][l])clear++}
     if(l===8)make('br',text)
     make(ok?'b':'span',text,d.letters[id])
    })
    if(idx)make('small',fig,n+'/16 · '+clear+' clear')
   }
   if(idx>=2)make('strong',fig,description(idx-2))
  }
 })
}
for(const id of ['rec','obs','h','left','right'])$(id).oninput=draw
$('last').onclick=()=>{$('obs').value=24;draw()}
$('onset').onclick=()=>{$('h').value=7-d.examples[+$('rec').value][0].age;draw()}
$('zoom').onclick=()=>$('zoom').setAttribute('aria-pressed',document.body.classList.toggle('zoom'))
draw()
</script></html>"""


def sequence(spec):
    for h in range(-23, 1):
        yield None, h, 1
    for stage in spec.stages:
        for h in range(1, 9):
            yield stage, h, 3
        yield stage, None, 24


def render(out):
    plan = schedule(out)
    spec, examples = trial(plan), load(out, plan)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    still(spec, examples, out/"images"/"forecast.png")
    gallery(spec, examples, out/"comparison.html")
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                        quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for pair in examples:
            for stage, h, repeats in sequence(spec):
                rgb = frame(spec, pair, stage, h).tobytes()
                for _ in range(repeats):
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
