"""Task 00279. Inspect one archived pair, without running the predictor."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, strip, tile


SIZE = (1472, 880)
NAMES = ("A · Shift", "D · Substitute")


def views(history):
    """Onsets of the last three successive displays, in observed frames only."""
    changes = np.flatnonzero((history[1:] != history[:-1]).any(axis=(1, 2))) + 1
    if len(changes) < 2:
        raise ValueError("Expected at least three different successive views")
    return np.r_[0, changes][-3:]


def apply_routes(page, sources):
    cells = page.reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).reshape(16, 16, 16)
    return cells[sources].reshape(4, 4, 16, 16).transpose(0, 2, 1, 3).reshape(64, 64)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    for key, n in (("history", 24), ("future", 8), ("forecast", 8)):
        x = data[key]
        if x.dtype != np.uint8 or x.shape != (2, n, 64, 64):
            raise ValueError(f"Expected two {n}-frame {key} clips")
    routes = data["routes"]
    if routes.dtype.kind not in "iu" or routes.shape != (2, 16) or not np.all((routes >= 0) & (routes < 16)):
        raise ValueError("Expected 16 zero-based source indices for each rule")
    history, future = data["history"], data["future"]
    if not np.array_equal(history[0, -1], history[1, -1]):
        raise ValueError("Expected the same final page W")
    for row in history:
        if not np.array_equal(views(row), [9, 16, 23]):
            raise ValueError("Expected the first age-zero example")
    if not np.array_equal(future[:, 6], future[:, 7]):
        raise ValueError("Expected the same target at +7 and +8")
    return data


def payload(data):
    rows = []
    for i, history in enumerate(data["history"]):
        u, v, w = views(history)
        sources = data["routes"][i]
        # The illustration uses only the observed pages and the archived routes.
        result = apply_routes(history[w], sources)
        pages = np.stack([history[u], history[v], history[w], result])
        rows.append(dict(name=NAMES[i], routes=sources.tolist(),
                         diagram=strip(np.pad(pages, ((0, 4), (0, 0), (0, 0)))),
                         history=strip(history), forecast=strip(data["forecast"][i]),
                         future=strip(data["future"][i])))
    return rows


def gallery(data, path):
    serialized = json.dumps(payload(data), separators=(",", ":"))
    path.write_text(HTML.replace("PAYLOAD", serialized), encoding="utf-8")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two histories, one last page</title>
<style>
*{box-sizing:border-box}
body{margin:auto;max-width:1080px;padding:1rem;background:#101923;color:#f3f7fc;font:16px/1.42 system-ui}
h1,h2,h3,p{margin:.35rem 0}h1{font-size:clamp(1.65rem,4vw,2.35rem);line-height:1.1}
h2{font-size:1.38rem}h3{font-size:1.05rem}p,small{color:#b9cde0}small{display:block}
strong,.to{color:#69ead0}.from{color:#ffd48a}
header{margin-bottom:.8rem}section,footer{border-top:1px solid #385169;padding-top:.8rem;margin-top:1rem}
nav,.head{display:flex;gap:.45rem;align-items:center;flex-wrap:wrap}
nav{margin:.8rem 0}.head{justify-content:space-between;margin-bottom:.42rem}
button,select{cursor:pointer;color:#ecf4fd;background:#20354b;border:1px solid #527089;border-radius:.45rem;padding:.4rem .6rem;font:inherit}
button:hover,button[aria-pressed=true]{background:#155344;border-color:#64e6bd}
input{accent-color:#69ead0;min-width:110px}
article{padding:.85rem 1rem;border-radius:.65rem;background:#182738;margin:.68rem 0}
figure{margin:0;min-width:0;text-align:center}figcaption{font-size:.95rem;margin:.22rem 0}
.group,.pair,.actual{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.5rem}
.pair{grid-template-columns:1fr 6.5% 1fr;gap:0;align-items:center}
.actual{grid-template-columns:repeat(4,minmax(0,1fr));gap:1rem}
.board{display:block;position:relative;width:100%;aspect-ratio:1}
canvas{width:100%;height:auto;display:block;image-rendering:pixelated}
.board i{position:absolute;width:25%;height:25%;pointer-events:none;box-shadow:inset 0 0 0 3px currentColor}
.board.pick{cursor:crosshair}
svg{width:100%;height:auto;display:block;transform:translateY(-.88rem)}
#scrub{flex:1}output{min-width:9rem;font-weight:bold}
@media(max-width:650px){body{font-size:15px;padding:.65rem}article{padding:.7rem}
.group{grid-template-columns:1fr;gap:.6rem}.actual{grid-template-columns:1fr 1fr;gap:.55rem}
figcaption{font-size:.83rem}.head{font-size:.9rem}}
</style>
<header><small>vm-00263 · 48k D ticks · Recording 1001 · First grid · Age zero</small>
<h1>Two histories, one last page</h1>
<p>Both sequences end on the same grid W. A shifts the letters one place to the right in reading order.
D replaces each letter in place. The next grids differ.</p></header>
<h2>Trace a patch</h2>
<p>U, V and W are the last three distinct views. Match a <b class="to">destination</b> in V to a
<b class="from">source</b> in U by its pixels. Use that same pair of cell positions to move a patch from W.</p>
<p><strong>This diagram is a separate calculation.</strong> It shows one way to use the history.
The model’s internal computation remains unknown.</p>
<nav><button id="prev" aria-label="Previous destination">−</button>
<label>Destination <select id="cell"></select></label><button id="next" aria-label="Next destination">+</button>
<button id="mark" aria-pressed="true">Show marks</button><a href="#comparison" style="color:#90cfff">See model forecasts ↓</a></nav>
<small>Pick a cell in any grid. Cell 1 is at the top left. A row contains four cells.</small>
<div id="routes"></div>
<section id="comparison"><h2>What the model predicted</h2>
<p>The model produced all eight frames together, using 24 observations per history.
The true page changes at +7 and stays the same at +8. A difference between these forecasts cannot come from a new observation.</p>
<nav><label for="scrub">Time</label><input id="scrub" type="range" min="-23" max="8" value="7">
<output id="time" for="scrub"></output>
<button data-time="-14">U</button><button data-time="-7">V</button><button data-time="0">W</button>
<button data-time="7">+7</button><button data-time="8">+8</button></nav>
<div id="model"></div></section>
<footer><small>These are archived images enlarged without smoothing. The marks link the chosen destination across views.
Moving the time slider changes the displayed frame only. All forecasts and targets remain fixed.</small></footer>
<script type="application/json" id="data">PAYLOAD</script>
<script>
const $=id=>document.getElementById(id),rows=JSON.parse($('data').textContent)
function add(tag,parent,text='',cls=''){
 const el=document.createElement(tag)
 el.textContent=text;el.className=cls;parent.append(el);return el
}
function choose(k){$('cell').value=(k+16)%16;draw()}
function board(parent,image,k,caption,cell,cls='',select=null){
 if(!select)select=s=>s
 const box=add('figure',parent),wrap=add('div',box,'','board pick')
 const c=add('canvas',wrap)
 c.width=c.height=64
 c.getContext('2d').drawImage(image,(k%8)*64,Math.floor(k/8)*64,64,64,0,0,64,64)
 wrap.onclick=e=>{
  const r=wrap.getBoundingClientRect()
  const a=Math.floor(4*(e.clientX-r.left)/r.width),b=Math.floor(4*(e.clientY-r.top)/r.height)
  if(a>=0&&a<4&&b>=0&&b<4)choose(select(4*b+a))
 }
 if(cell!=null&&$('mark').getAttribute('aria-pressed')==='true'){
  const m=add('i',wrap,'',cls)
  m.style.left=25*(cell%4)+'%';m.style.top=25*Math.floor(cell/4)+'%'
 }
 add('figcaption',box,caption,cls)
}
function arrow(pair,from,to){
 const y=25*Math.floor(from/4)+12.5,z=25*Math.floor(to/4)+12.5
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg')
 svg.setAttribute('viewBox','0 0 32 230')
 const a=y*2.3,b=z*2.3
 svg.innerHTML='<path d="M 1 '+a+' C 18 '+a+' 10 '+b+' 25 '+b+'" stroke="#93adbf" stroke-width="2.5" fill="none"/>'+
 '<path d="M 22 '+(b-6)+' L 31 '+b+' L 22 '+(b+6)+' Z" fill="#69ead0"/>'
 if($('mark').getAttribute('aria-pressed')==='false')svg.style.visibility='hidden'
 pair.append(svg)
}
function diagram(r,i){
 const from=r.routes[i],a=add('article',$('routes')),head=add('div',a,'','head')
 add('h3',head,r.name)
 const line=add('div',head)
 add('b',line,'Source '+(from+1),'from');add('b',line,' → Destination '+(i+1),'to')
 const group=add('div',a,'','group')
 for(const k of [0,2]){
  const pair=add('div',group,'','pair')
  board(pair,r.diagram,k,k?'W · Current':'U · Earlier',from,'from',s=>r.routes.includes(s)?r.routes.indexOf(s):i)
  arrow(pair,from,i)
  board(pair,r.diagram,k+1,k?'Calculated next':'V · Following',i,'to',s=>s)
 }
}
function model(r,i,h){
 const a=add('article',$('model'));add('h3',a,r.name)
 const group=add('div',a,'','actual')
 if(h<=0){
  for(const k of [9,16,23,23+h])board(group,r.history,k,['U','V','W'][group.children.length]||'Selected input',i,'to')
 }else{
  board(group,r.future,h-1,'Actual +'+h,i,'to')
  board(group,r.forecast,h-1,'Forecast +'+h,i,'to')
  const other=h===8?7:8
  board(group,r.future,other-1,'Actual +'+other,i,'to')
  board(group,r.forecast,other-1,'Forecast +'+other,i,'to')
 }
}
function draw(){
 const k=+$('cell').value,h=+$('scrub').value
 $('routes').replaceChildren();$('model').replaceChildren()
 $('time').value=h<=0?'Input '+(h+24)+' of 24':'Forecast +'+h
 for(const b of document.querySelectorAll('[data-time]'))b.setAttribute('aria-pressed',+b.dataset.time===h)
 for(const r of rows){diagram(r,k);model(r,k,h)}
}
async function start(){
 for(let k=0;k<16;k++)$('cell').add(new Option(k+1,k))
 await Promise.all(rows.flatMap(r=>['diagram','history','forecast','future'].map(async key=>{
  const image=new Image();image.src='data:image/png;base64,'+r[key];await image.decode();r[key]=image
 })))
 $('prev').onclick=()=>choose(+$('cell').value-1)
 $('next').onclick=()=>choose(+$('cell').value+1)
 $('mark').onclick=()=>{$('mark').setAttribute('aria-pressed',$('mark').getAttribute('aria-pressed')==='false');draw()}
 $('scrub').oninput=$('cell').oninput=draw
 for(const b of document.querySelectorAll('[data-time]'))b.onclick=()=>{$('scrub').value=b.dataset.time;draw()}
 choose(rows[0].routes.findIndex((v,k)=>v!==rows[1].routes[k]))
}
start()
</script></html>"""


def sequence():
    """Show the original order, then freeze the simultaneous +7 and +8 forecasts."""
    for h in range(-23, 1):
        yield h, 2 if h else 14
    for h in range(1, 9):
        yield h, 5 if h < 7 else 18
    yield None, 72


def frame(data, h):
    im = Image.new("RGB", SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 40, "Two histories, one last page", 33, INK, True)
    label(d, 1448, 40, "vm-00263    /    48k D ticks    /    Recording 1001", 21, DIM, True, "rm")
    inputs = h is not None and h <= 0
    if inputs:
        subtitle = "A shifts letters right in reading order. D replaces letters in place. Their last visible grids match."
        stage = f"Input {h+24} of 24"
        headings = ("U · Earlier", "V · Following", "W · Last", "Current input")
    elif h is None:
        subtitle = "The target stays the same at +7 and +8. Both forecasts came from the same 24 observations."
        stage = "Compare"
        headings = ("Last input W", "Actual +7 and +8", "Forecast +7", "Forecast +8")
    else:
        subtitle = "The model predicted all eight frames together. The next grid arrives at +7."
        stage = f"Frame +{h}"
        headings = ("Previous V", "Last input W", f"Actual +{h}", f"Forecast +{h}")
    label(d, 24, 96, subtitle, 22, DIM)
    d.line((24, 132, 1448, 132), fill=CARD, width=2)
    label(d, 24, 177, stage, 20, GOLD, True)
    for k, title in enumerate(headings):
        color = GOLD if "Forecast" in title else GREEN if "Actual" in title else INK
        label(d, 340+315*k, 177, title, 22, color, True, "mm")
    for i, name in enumerate(NAMES):
        y = 220+284*i
        label(d, 24, y+128, name, 21, INK, True)
        history, actual, forecast = (data[k][i] for k in ("history", "future", "forecast"))
        if inputs:
            panels = [history[k] if k <= h+23 else None for k in (9, 16, 23, h+23)]
        elif h is None:
            panels = (history[-1], actual[6], forecast[6], forecast[7])
        else:
            panels = (history[16], history[-1], actual[h-1], forecast[h-1])
        for k, pixels in enumerate(panels):
            x = 212+315*k
            if pixels is None:
                d.rectangle((x, y, x+255, y+255), fill=CARD)
                label(d, x+128, y+128, "Not seen yet", 19, DIM, anchor="mm")
            else:
                im.paste(tile(pixels, 256), (x, y))
    for k in range(32):
        x = 25+44*k+(14 if k >= 24 else 0)
        fill = CARD if h is not None and k > h+23 else GOLD if k >= 24 else GREEN
        d.rectangle((x, 791, x+38, 803), fill=fill)
    label(d, 24, 839, "First grid at age zero    /    24 observations", 20, DIM)
    label(d, 1435, 839, "8 simultaneous forecasts", 20, GOLD, True, "rm")
    return im


def render(out):
    data = load(out/"example.npz")
    gallery(data, out/"routing.html")
    (out/"videos").mkdir(exist_ok=True)
    stream = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "11", "-preset", "veryfast", "-threads", "2"])
    stream.send(None)
    try:
        for h, repeats in sequence():
            rgb = frame(data, h).tobytes()
            for _ in range(repeats):
                stream.send(rgb)
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
