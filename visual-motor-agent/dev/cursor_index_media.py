"""Task 00504. Browse verified records and replay two independently timed sparse lookups."""
import base64
import json

import numpy as np
from PIL import Image

from boardvision_media import NOTE, TEXT, save_chart, sheet
import cursor_index as study
import cursor_index_codec as codec
import cursor_memory as memory
from cursor_memory_media import AMBER, BLUE, GRID, MINT, WORDS, atlas
from cursortemp_media import video
from priming_audit import require

FORMATS = ("Index", "Stream", "Full", "Zlib")
COLORS = (MINT, BLUE, AMBER, NOTE)
CAPTIONS = {"Clean": "No flashes", "Single": "One-frame flashes", "Paired": "Two-frame flashes"}


def strip(raw, h):
    return np.frombuffer(raw, "u1").reshape(h//4, 12, 4, 4).swapaxes(1, 2).reshape(h, 48)


def example(blob, i, original, sizes):
    p = (4, 7)[i%2]
    wire = codec.record(blob, i)
    truth = original[p:p+56]
    np.testing.assert_array_equal(codec.decode(wire, "Index"), original)
    lamps, bars, touches = [], [], []
    for t in range(p, p+56):
        a, n = codec.query(blob, "Index", i, t, study.LAMPS)
        b, m = codec.query(blob, "Index", i, t, study.BAR)
        lamps.append(strip(a, 8))
        bars.append(strip(b, 4))
        touches.append((n, m))
    np.testing.assert_array_equal(lamps, truth[:, 4:12, 8:56])
    np.testing.assert_array_equal(bars, truth[:, :4, 8:56])
    shown = memory.read_frames(truth)
    payload = dict(record=base64.b64encode(wire).decode("ascii"), source=atlas(truth),
                   command=shown[:, 3].tolist(), lit=(truth[:, :4, 8:56] == 255).all((1, 2)).tolist(),
                   origin=p, bytes=sizes, touches=touches)
    return dict(truth=truth, lamps=lamps, bars=bars, data=payload)


def collect(out, source):
    study.admitted(out, source)
    report = json.loads((out / "verified.json").read_text())
    require(report == json.loads((out / "summary.json").read_text()), "Unverified scores")
    frames = memory.read_arrays(source)["frames"]
    groups = {}
    for label, width in study.flash.WIDTH.items():
        clips = study.histories(frames, width)
        lengths = {}
        for arm in FORMATS:
            path = out / label / (arm+".bin")
            require(memory.digest(path) == report["results"][label][arm]["sha256"], "Changed bytes")
            payload = path.read_bytes()
            lengths[arm] = np.diff(codec.bounds(payload, study.N))+4
            lengths[arm][0]+=4
            if arm == "Index":
                blob = payload
        groups[label] = [example(blob, i, clips[i], [int(lengths[k][i]) for k in FORMATS])
                         for m in memory.EXAMPLES for i in range(4*m, 4*m+4)]
        del clips
    return report, groups


def chart(report):
    p = sheet((960, 640))
    p.text(26, 30, "VM 00489    /    VISUAL MEMORY", 15, MINT, True)
    p.text(26, 74, "Storage and the cost of one late question", 26, TEXT, True)
    p.text(26, 112, "Mean bytes per record and per random 4 × 4 lookup. Smaller bars use fewer bytes.", 17, NOTE)
    source = report["results"]
    for col, title in enumerate(("Stored bytes", "Lookup bytes")):
        x = 205+383*col
        p.text(x, 155, title, 18, TEXT, True)
        def cost(label, arm):
            row = source[label][arm]
            return row["file_bytes"]/study.N if col == 0 else row["touch"]["point"]["mean"]
        scale = max(cost(k, a) for k in CAPTIONS for a in FORMATS)
        for j, label in enumerate(CAPTIONS):
            y = 188+132*j
            if not col:
                p.text(26, y, CAPTIONS[label], 15, TEXT, True)
            for i, (arm,color) in enumerate(zip(FORMATS, COLORS, strict=True)):
                mid = y+24+23*i
                amount = cost(label, arm)
                if not col:
                    p.text(50, mid, arm, 15, color, True)
                p.box(x, mid-6, 255, 12, GRID, 3)
                p.box(x, mid-6, max(1, round(255*amount/scale)), 12, color, 3)
                p.text(x+346, mid, f"{amount:,.1f}", 15, TEXT, True, "rm")
    p.box(25, 570, 910, 1, GRID)
    p.text(26, 595, "Every lookup includes two offsets. Zlib inflates the full record for each independent question.", 16, NOTE)
    p.text(26, 620, "Each column has its own scale. Logical reads exclude disk traffic and cache effects.", 16, NOTE)
    return p


def scene(case, label, i, t):
    p = sheet((1280, 720))
    u = 55-t
    data = case["data"]
    maze = memory.EXAMPLES[i//4]
    layout = "Spread" if maze%2 else "Crowded"
    order = ("Move first", "Wall first")[i//2%2]
    p.text(28, 35, "VM 00489    /    VISUAL MEMORY", 17, MINT, True)
    p.text(1250, 35, f"Maze {maze+1}   ·   {layout}   ·   {order}   ·   {memory.ALIGN[i%2]}", 17, NOTE, True, "rm")
    p.text(28, 85, "Two questions for the same recording", 30, TEXT, True)
    p.text(1250, 85, CAPTIONS[label], 20, AMBER, True, "rm")
    for j, (at, color, field) in enumerate(((t, MINT, "Command"), (u, AMBER, "Flash"))):
        x = 28+414*j
        p.text(x, 140, f"{field} at frame {at+1} / 56", 20, color, True)
        p.tile(x, 165, 384, case["truth"][at])
        a, b = ((4, 12), (0, 4))[j]
        p.pen.rectangle((x+46, 165+6*a-2, x+337, 165+6*b+1), outline=color, width=2)
        y = 193+179*j
        desc = WORDS[data["command"][at]] if j == 0 else ("On" if data["lit"][at] else "Off")
        p.text(870, y, f"{field}   ·   {desc}", 23, color, True)
        band = (case["lamps"], case["bars"])[j][at]
        p.image.paste(Image.fromarray(band).resize((384, 8*len(band)), Image.Resampling.NEAREST), (870, y+31))
        p.text(870, y+118, f"{data['touches'][at][j]} encoded bytes read", 17, NOTE)
    p.text(28, 579, "The left clock runs forward and the right clock runs backward. Each strip comes from a fresh index lookup.", 18, NOTE)
    p.box(28, 610, 1224, 1, GRID)
    p.text(28, 653, "Stored bytes", 18, TEXT, True)
    for k, (name, color) in enumerate(zip(FORMATS, COLORS, strict=True)):
        p.text(220+263*k, 653, f"{name}   {data['bytes'][k]:,}", 20, color, True)
    p.text(28, 693, "Observed frames only    ·    The reference boards show where the selected pixels came from.", 16, NOTE)
    return p


def dashboard(report, groups):
    content = {}
    for label, cases in groups.items():
        r = report["results"][label]
        content[label] = dict(examples=[v["data"] for v in cases],
                              costs=[[r[k]["touch"][q]["mean"] for q in ("all", "point")] for k in FORMATS])
    data = dict(groups=content, names=FORMATS, mazes=[i+1 for i in memory.EXAMPLES], words=WORDS)
    return HTML.replace("EMBEDDED_BYTES", json.dumps(data, allow_nan=False, separators=(",", ":")))


def render(out, source):
    report, groups = collect(out, source)
    (out / "images").mkdir(exist_ok=True)
    (out / "videos").mkdir(exist_ok=True)
    save_chart(chart(report).image, out / "images/bytes.png")
    (out / "comparison.html").write_text(dashboard(report, groups))
    sequence = (("Clean", 0), ("Single", 2), ("Paired", 1), ("Paired", 7))
    video(out, ((scene(groups[label][i], label, i, t),
                 8 if t in (0, 55) else 5 if groups[label][i]["data"]["command"][t] != 4 else 2)
                for label, i in sequence for t in range(56)))


HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two questions for one visual memory</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#f1f5f8;font:16px/1.5 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:clamp(10px,3vw,36px)}h1{font-size:clamp(25px,4.5vw,44px);letter-spacing:-.04em;line-height:1.1;margin:12px 0}
p{color:#adc0ce;margin:8px 0 20px}.tag{font-size:13px;font-weight:750;letter-spacing:.13em;color:#66e8c1}
.tools,.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}select,button{font:inherit;color:inherit;background:#24323e;border:1px solid #3b5466;border-radius:7px;padding:8px 12px;cursor:pointer;max-width:100%}
button:hover{background:#334b5e}button:disabled{opacity:.45;cursor:default}.tools label{color:#adc0ce;font-size:13px;flex:1 1 140px}
select{display:block;font-size:15px;width:100%;margin-top:5px}.tools{gap:14px;margin:22px 0 4px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.panel{background:#18212b;border:1px solid #2c3b49;border-radius:12px;padding:clamp(10px,2.2vw,22px);margin:12px 0}
.panel h2{font-size:19px;margin:0;font-weight:680}.mint{color:#66e8c1}.gold{color:#fbc677}.panel p{margin:6px 0 12px;font-size:14px}
canvas{image-rendering:pixelated;background:#080c11}.board{display:block;width:min(100%,300px);height:auto;margin:14px auto}.band{width:100%;display:block}
#left{cursor:crosshair}input{width:100%;accent-color:#66e8c1;cursor:pointer;margin:14px 0}#flash{accent-color:#fbc677}
b{font-variant-numeric:tabular-nums}.row{margin:8px 0 15px}.row button{font-size:14px}#point{width:74px;min-width:52px}
.point{display:flex;gap:16px;align-items:center}.point div{flex:1}.point p{margin-bottom:0}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
th,td{padding:8px;text-align:right;border-bottom:1px solid #304150}td:first-child,th:first-child{text-align:left}
th{font-size:13px;color:#adc0ce}.panel .desc{margin:15px 0 0}#status{color:#9fc2d5}
@media(max-width:660px){.grid{grid-template-columns:minmax(0,1fr);gap:0}.panel{margin:8px 0}th,td{padding:6px 3px;font-size:13px}.tools{gap:8px}.tools label{flex-basis:115px}}
</style><main>
<div class="tag">VISUAL MOTOR &nbsp; / &nbsp; 00489</div>
<h1>Two questions for one visual memory</h1>
<p>Choose when to read the command and when to check the flash. The boards show the originals. Each strip below comes directly from the saved index.</p>
<div class="tools">
<label>Lighting<select id="light"><option value="Paired">Two-frame flashes</option><option value="Single">Isolated flashes</option><option value="Clean">No flashes</option></select></label>
<label>Maze<select id="maze"></select></label>
<label>Order<select id="order"><option value="0">Move first</option><option value="1">Wall first</option></select></label>
<label>Packing<select id="pack"><option value="0">Aligned</option><option value="1">Shifted</option></select></label>
</div>
<div class="grid">
<section class="panel"><h2 class="mint">Which command? &nbsp; <b id="action"></b></h2>
<p id="aclock"></p><canvas class="board" id="left" width="256" height="256" tabindex="0" aria-label="Source. Click a patch or move with arrow keys"></canvas>
<input type="range" id="time" min="0" max="55" aria-label="Command frame">
<div class="row"><button id="play">Play</button><button id="next">Next action</button></div>
<canvas class="band" id="lamps" width="48" height="8"></canvas><p class="desc" id="lampCost"></p></section>
<section class="panel"><h2 class="gold">Was the bar lit? &nbsp; <b id="state"></b></h2>
<p id="bclock"></p><canvas class="board" id="right" width="256" height="256"></canvas>
<input type="range" id="flash" min="0" max="55" aria-label="Flash frame">
<div class="row"><button id="lit">Next flash</button><button id="sync">Match command time</button></div>
<canvas class="band" id="bar" width="48" height="4"></canvas><p class="desc" id="barCost"></p></section>
</div>
<div class="panel point"><canvas id="point" width="4" height="4"></canvas><div><h2 id="address"></h2>
<p>Click the command board or use its arrow keys to inspect another 4 × 4 patch.</p><p id="status"></p></div></div>
<section class="panel"><h2>Encoded bytes</h2><p>Storage for this clip includes its share of the file directory. Lookup means cover all 1,152 records under this lighting.</p>
<table><thead><tr><th>Reader</th><th>This clip</th><th>Per query</th><th>Per point</th></tr></thead><tbody id="rows"></tbody></table>
<p class="desc">One query can request several patches. Each point asks for just one. Reads include two offsets and the encoded fields used by the lookup. Zlib inflates the whole clip. This page embeds sample records for exploration.</p></section>
</main><script>
const D=EMBEDDED_BYTES, $=id=>document.getElementById(id);
let sample,wire,atlas,timer,patch=32+13;
const lampIds=Array.from({length:24},(_,i)=>18+i+4*Math.floor(i/12));
const barIds=Array.from({length:12},(_,i)=>2+i);
function lookup(t,ids){
 let n=8,changes=0;
 const byte=i=>{n++;return wire[i]}, word=i=>byte(i)+256*byte(i+1);
 const book=new Map(),result=[];
 for(const id of ids){
  let tag=word(2*id);
  if(tag>=32768){
   let p=512+3*(tag-32768),lo=0,hi=1+byte(p);
   changes+=hi-1;
   while(lo+1<hi){let mid=(lo+hi)>>1;
    if(byte(p+3*mid)<=t+sample.origin)lo=mid;else hi=mid}
   tag=word(p+3*lo+1);
  }
  if(!book.has(tag)){
   const start=wire.length-16*(tag+1);
   book.set(tag,Array.from({length:16},(_,i)=>byte(start+i)));
  }
  result.push(...book.get(tag));
 }
 return {pixels:result,n,changes};
}
function draw(id,values){
 const canvas=$(id),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height,img=ctx.createImageData(w,h);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  let k=((y>>2)*(w>>2)+(x>>2))*16+(y%4)*4+x%4,i=(y*w+x)*4;
  img.data.set([values[k],values[k],values[k],255],i);
 }
 ctx.putImageData(img,0,0);
}
function board(id,t){
 let ctx=$(id).getContext('2d');
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(atlas,(t%14)*64,Math.floor(t/14)*64,64,64,0,0,256,256);
 ctx.lineWidth=2;ctx.strokeStyle=id==='left'?'#66e8c1':'#fbc677';
 ctx.strokeRect(31,id==='left'?15:1,194,id==='left'?34:16);
 if(id==='left'){ctx.strokeStyle='#a2c5ff';ctx.strokeRect(16*(patch%16)+1,16*(patch>>4)+1,14,14)}
}
function display(){
 if(!atlas?.naturalWidth)return;
 const t=+$('time').value,u=+$('flash').value;
 board('left',t);board('right',u);
 const a=lookup(t,lampIds),b=lookup(u,barIds),p=lookup(t,[patch]);
 draw('lamps',a.pixels);draw('bar',b.pixels);draw('point',p.pixels);
 const img=$('lamps').getContext('2d').getImageData(0,0,48,8).data;
 let votes=Array(5).fill(0);
 for(let j=0;j<5;j++)for(let i=0;i<64;i++)votes[j]+=img[4*((i>>3)*48+10*j+i%8)];
 const move=votes.indexOf(Math.max(...votes)),on=b.pixels.every(v=>v===255);
 if(move!==sample.command[t]||on!==sample.lit[u]||a.n!==sample.touches[t][0]||b.n!==sample.touches[u][1])throw Error("Index disagreement");
 $('action').textContent=D.words[move];$('state').textContent=on?'Yes':'No';
 $('aclock').textContent='Frame '+(t+1)+' of 56';$('bclock').textContent='Frame '+(u+1)+' of 56';
 $('lampCost').textContent='24 patches · '+a.n+' encoded bytes read';
 $('barCost').textContent='12 patches · '+b.n+' encoded bytes read';
 $('address').textContent='Patch '+(patch+1)+' of 256';
 $('status').textContent=p.changes+' changes in 64 frames · '+p.n+' bytes read';
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function load(reset=false){
 stop();const group=D.groups[$('light').value];
 sample=group.examples[4*(+$('maze').value)+2*(+$('order').value)+ +$('pack').value];
 wire=Uint8Array.from(atob(sample.record),x=>x.charCodeAt(0));
 if(reset){$('time').value=Math.max(0,sample.command.findIndex(x=>x!==4));
 $('flash').value=Math.max(0,sample.lit.indexOf(true))}
 $('lit').disabled=!sample.lit.some(Boolean);
 $('rows').innerHTML=D.names.map((k,i)=>'<tr><td>'+k+'</td><td>'+sample.bytes[i].toLocaleString('en-US')+'</td><td>'+group.costs[i][0].toFixed(1)+'</td><td>'+group.costs[i][1].toFixed(1)+'</td></tr>').join('');
 atlas=new Image();atlas.onload=display;atlas.src='data:image/png;base64,'+sample.source;
}
$('maze').innerHTML=D.mazes.map((n,i)=>'<option value="'+i+'">'+n+(n%2?'   ·   Crowded':'   ·   Spread')+'</option>').join('');
for(let id of ['maze','order','pack','light'])$(id).onchange=()=>load(id==='maze');
for(let id of ['time','flash'])$(id).oninput=display;
function jump(id,values,ok){
 const start=+$(id).value;
 for(let k=1;k<=56;k++){const i=(start+k)%56;
 if(ok(values[i],i)){ $(id).value=i;break }}
 display();
}
$('next').onclick=()=>jump('time',sample.command,(v,i)=>v!==4&&i%2===0);
$('lit').onclick=()=>jump('flash',sample.lit,(v,i)=>v&&(!i||!sample.lit[i-1]));
$('sync').onclick=()=>{$('flash').value=$('time').value;display()};
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';
timer=setInterval(()=>{$('time').value=(+$('time').value+1)%56;display()},280)};
$('left').onclick=e=>{const box=$('left').getBoundingClientRect();
 const cell=v=>Math.max(0,Math.min(15,Math.floor(v*16)));
 patch=cell((e.clientX-box.x)/box.width)+16*cell((e.clientY-box.y)/box.height);display()};
$('left').onkeydown=e=>{const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-16,ArrowDown:16}[e.key];
 if(delta){e.preventDefault();patch=(patch+delta+256)%256;display()}};
load(true);
</script></html>"""


if __name__ == "__main__":
    render(**vars(study.patch.arguments(None)))
