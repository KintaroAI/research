"""Build C113's self-contained replay of the held images, plane and predictions."""
import argparse
import base64
import json
from pathlib import Path

import numpy as np


def binary(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def payload(out):
    summary = json.loads((out/"summary.json").read_text())
    verified = json.loads((out/"run_verified.json").read_text())
    data = {}
    for seed, results in summary.items():
        with np.load(out/f"{seed}_data.npz") as src:
            # Quantize only the displayed background. Model results are the archived floats.
            frames = np.rint((src["background"]+1)*127.5).astype("uint8")
            view = dict(backgrounds=binary(frames), poses=src["offsets"].tolist(), arms={})
        for arm, result in results.items():
            key = f"{seed}_{arm}"
            if verified[key]["signs_disagree"]:
                raise ValueError("unverified result")
            with np.load(out/f"{key}_pred.npz") as src:
                plane = src["plane"].astype("<f4")
                view["arms"][arm] = dict(plane=binary(plane),
                                          logits=binary(src["logits_768"].astype("<f4")),
                                          low=plane.min(axis=(0, 1)).tolist(),
                                          high=plane.max(axis=(0, 1)).tolist(),
                                          result=result)
        data[seed] = view
    return json.dumps(data, separators=(",", ":"))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>C113 · Two planes of attention</title>
<style>
*{box-sizing:border-box}
:root{--ink:#1a2836;--quiet:#536273;--rule:#cad4db;--accent:#005d62;--bad:#a12e24}
body{margin:0;background:#f4f2ed;color:var(--ink);font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1230px;margin:auto;padding:26px clamp(14px,3vw,40px) 50px}
h1,h2,p{margin:0}h1{font:normal clamp(32px,4.6vw,61px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:10px 0}
h2{font-size:21px;letter-spacing:-.025em}p{max-width:75ch;color:var(--quiet)}header>p{font-size:17px}
.kicker,small{font-size:12px;font-weight:750;letter-spacing:.12em;text-transform:uppercase;color:var(--accent)}
header{border-top:3px solid var(--ink);padding:16px 0 22px}
select,button,input{font:inherit;color:inherit;cursor:pointer}
button,select{border:1px solid var(--rule);border-radius:7px;background:white;min-height:36px;padding:5px 10px}
button:hover,select:hover{border-color:var(--accent)}button:focus-visible,select:focus-visible{outline:3px solid #d5901d}
button[aria-pressed=true],.active{color:white;background:var(--accent);border-color:var(--accent)}
button:disabled{opacity:.45;cursor:default}
.bar{display:flex;align-items:center;flex-wrap:wrap;gap:10px 22px;border-top:1px solid var(--rule);padding:14px 0}
.bar label{display:flex;gap:8px;align-items:center}.bar input{accent-color:var(--accent)}
.small{font-size:14px;color:var(--quiet)}.steps{display:flex;gap:8px;align-items:center}
.grid{background:white;border:1px solid var(--rule);border-radius:12px;display:grid;grid-template-columns:1fr 1fr 1.2fr;overflow:hidden}
article{padding:20px;min-width:0}article+article{border-left:1px solid var(--rule)}
article h2{margin:4px 0}article p{font-size:14px;min-height:48px}
.square{max-width:305px;width:100%;aspect-ratio:1;display:block;margin:12px auto}
canvas{image-rendering:pixelated;cursor:crosshair}
#grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px}
#grid button{min-width:0;font:clamp(11px,1vw,15px) ui-monospace,monospace;padding:0;border:0;color:var(--ink)}
#grid button.chosen{outline:3px solid #20272e;outline-offset:-2px}
#flips,#channels{display:flex;gap:5px;justify-content:center;padding:4px 0 13px}
#flips button{font-size:14px;min-width:19%;padding:4px}
#channels button{font-size:14px;min-width:23%}
.readout{margin-top:6px;min-height:4em;font:13px/1.55 ui-monospace,monospace}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}
th{font-weight:600;color:var(--quiet);font-size:13px}td,th{padding:10px 4px;border-bottom:1px solid var(--rule);white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td.ok{font-weight:700;color:var(--accent)}td.no{font-weight:700;color:var(--bad)}
#routes tr:nth-child(5) td{border-top:2px solid var(--ink)}
#routes td:first-child{font-size:13px}#routes span{color:var(--quiet);font-size:12px}
#routes{margin:9px 0}.note{margin-top:16px;font-size:14px}.break{display:flex;align-items:center;gap:10px;margin-top:16px;font-weight:600;color:var(--accent)}
.break input{width:18px;height:18px;accent-color:var(--accent)}
.foot{display:grid;grid-template-columns:1.3fr 1fr;gap:30px;margin-top:22px}
#scores tr.selected{background:#dcedec}
.overflow{overflow:auto}summary{cursor:pointer;font-weight:bold}
details{margin-top:16px}details p{margin-top:9px}
@media(max-width:880px){.grid{grid-template-columns:1fr 1fr}article:nth-child(3){grid-column:1/-1;border-left:0;border-top:1px solid var(--rule)}.foot{grid-template-columns:auto}.square{max-width:290px}}
@media(max-width:560px){.grid,.foot{display:block}article+article{border-left:0;border-top:1px solid var(--rule)}article{padding:15px}.foot>div{margin-bottom:22px}.bar{gap:10px}.bar label{font-size:14px}#grid button{font-size:13px}#scores{font-size:13px}header>p{font-size:16px}article p{min-height:auto}}
</style></head>
<body><main>
<header>
<div class="kicker">C113 &nbsp; / &nbsp; Interactive replay &nbsp; · &nbsp; Step 768</div>
<h1>Which stripes disagree?</h1>
<p>Flip one marker and watch four overlapping patches change. The second cell reads two groups of patches and decides whether the markers have opposite stripes.</p>
</header>
<div class="bar">
<label>Sender <select id="arm"><option>Contrast</option><option>Random</option><option>Linear</option></select></label>
<label>Start <select id="seed"><option>11301</option><option>11302</option></select></label>
<div class="steps"><button id="prev" aria-label="Previous scene">←</button><label>Scene <select id="scene"></select> / 120</label><button id="next" aria-label="Next scene">→</button></div>
<button id="error">Show a wiring error</button>
</div>
<section class="grid">
<article><small>01 &nbsp; Input</small><h2>40 × 40 pixels</h2>
<p>Click a marker or use a corner button. The yellow square is the patch selected on the plane.</p>
<canvas width="400" height="400" class="square" id="frame" aria-label="Four markers with one selected patch"></canvas>
<div id="flips"></div><div class="small">0 = white first &nbsp; · &nbsp; 1 = black first</div>
<div class="readout" id="patch"></div>
</article>
<article><small>02 &nbsp; Messages</small><h2>4 × 4 × 3 plane</h2>
<p>Select any of the 16 cells to trace its input. Each number is one learned activation.</p>
<div class="square" id="grid"></div><div id="channels"></div>
<div id="range" class="small"></div><div class="readout" id="vector" aria-live="polite"></div>
</article>
<article><small>03 &nbsp; Decisions</small><h2>Do the stripes differ?</h2>
<p>Each row reads eight messages. The last two rows test connections absent from training.</p>
<table><thead><tr><th>Pair read</th><th>Target</th><th>Guess</th><th>P(diff.)</th></tr></thead><tbody id="routes"></tbody></table>
<label class="break"><input type="checkbox" id="broken"> Replace second marker</label>
<p class="note" id="reason"></p>
</article>
</section>
<div class="foot">
<div><h2>Held side accuracy by update</h2>
<div class="overflow"><table><thead><tr><th>Sender · start</th><th>0</th><th>64</th><th>256</th><th>768</th></tr></thead><tbody id="scores"></tbody></table></div>
<p class="note">Each start has 120 backgrounds × 16 assignments. Each column counts 7,680 decisions with intact wiring. Broken wiring gives 50% in every column. The replay above shows the last checkpoint.</p></div>
<div><h2>What changed?</h2><p id="method" class="note"></p>
<details><summary>How to read the replay</summary>
<p>These are saved final predictions for every held image. Each click chooses another real evaluation. The background is shown in eight-bit gray. Channel colors run from blue through neutral to orange from the lowest to the highest held value for that sender, start and channel.</p>
<p>The task supplies the location of each pair. Both stages train together on the four side labels. Diagonals were scored with the same trained receiver. All combinations of marker states were practiced, while every held marker placement was new.</p>
<p>The plane shows features with no assigned meanings. Channel 1 of one run need not have the same function or sign in another. The probability of different stripes comes from the saved logit and is rounded for display.</p>
</details></div>
</div>
</main><script>
const db=__DATA__;
const el=id=>document.getElementById(id);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
for(const record of Object.values(db)){
 record.backgrounds=bytes(record.backgrounds);
 for(const a of Object.values(record.arms)){
  a.plane=new Float32Array(bytes(a.plane).buffer);
  a.logits=new Float32Array(bytes(a.logits).buffer);
 }
}
const corners=['NW','NE','SW','SE'], routes=['Top','Bottom','Left','Right','NW–SE','SW–NE'];
const pairs=[[0,1],[2,3],[0,2],[1,3],[0,3],[2,1]], substitute=[2,0,1,0,1,0];
const names=['Contrast','Random','Linear'];
const methods=[
 'Contrast starts with one query attracted to white pixels and the other to black. Both are free to change.',
 'Random starts with the usual random query biases. The other initial weights match Contrast.',
 'Linear replaces the patch cell with a learned affine map of 256 intensities. It uses the same upper cell.'
];
let selected=5, code=6, channel=0;
const bit=(k,c=code)=>(c>>k)&1;
const label=(r,c=code)=>bit(pairs[r][0],c)^bit(pairs[r][1],c);
const percent=(n,d)=>n===d?'100%':(n*100/d).toFixed(1)+'%';
const current=()=>db[el('seed').value].arms[el('arm').value];
for(let i=0;i<120;i++)el('scene').add(new Option(i+1,i));
for(let k=0;k<4;k++){
 const b=document.createElement('button');b.onclick=()=>{code^=(1<<k);draw()};
 b.setAttribute('aria-label','Flip '+corners[k]);el('flips').append(b);
}
for(let i=0;i<16;i++){
 const b=document.createElement('button');b.onclick=()=>{selected=i;draw()};
 el('grid').append(b);
}
for(let c=0;c<3;c++){
 const b=document.createElement('button');b.onclick=()=>{channel=c;draw()};
 b.textContent='Ch. '+(c+1);el('channels').append(b);
}
function draw(){
 const seed=el('seed').value,arm=el('arm').value,scene=Number(el('scene').value);
 const d=db[seed],a=current(),row=scene*16+code,broken=el('broken').checked;
 const canvas=el('frame'),ctx=canvas.getContext('2d');
 for(let i=0;i<1600;i++){
  const v=d.backgrounds[1600*scene+i];ctx.fillStyle='rgb('+v+','+v+','+v+')';
  ctx.fillRect(i%40*10,Math.floor(i/40)*10,10,10);
 }
 for(let k=0;k<4;k++){
  const [dy,dx]=d.poses[scene][k],x=10*(8+16*(k%2)+dx),y=10*(8+16*(k>>1)+dy);
  for(let h=0;h<2;h++){
   ctx.fillStyle=(bit(k)^h)?'#000':'#fff';ctx.fillRect(x,y+20*h,40,20);
  }
  const b=el('flips').children[k];b.textContent=corners[k]+' '+bit(k);
  b.setAttribute('aria-pressed',Boolean(bit(k)));
 }
 const x=selected%4*8,y=(selected>>2)*8;
 ctx.strokeStyle='#ffe67e';ctx.lineWidth=4;ctx.strokeRect(x*10+2,y*10+2,156,156);
 el('patch').textContent='Pixels x '+x+'–'+(x+15)+', y '+y+'–'+(y+15)+' (from 0)';
 const lo=a.low[channel],hi=a.high[channel];
 for(let i=0;i<16;i++){
  const b=el('grid').children[i],v=a.plane[row*48+i*3+channel],s=(v-lo)/(hi-lo)*2-1;
  const end=s<0?[34,105,146]:[193,78,28],t=Math.abs(s);
  const rgb=end.map((e,j)=>Math.round(e*t+[239,241,235][j]*(1-t)));
  b.style.background='rgb('+rgb.join(',')+')';b.style.color=t>.67?'white':'#10202d';
  b.textContent=v.toFixed(2);b.className=i===selected?'chosen':'';
  b.setAttribute('aria-pressed',i===selected);
  b.setAttribute('aria-label','Row '+(1+(i>>2))+', column '+(1+i%4)+', '+b.textContent);
 }
 for(let c=0;c<3;c++)el('channels').children[c].setAttribute('aria-pressed',channel===c);
 el('range').innerHTML='<b style="color:#226992">Blue '+lo.toFixed(2)+'</b> &nbsp; → &nbsp; <b style="color:#ad4518">Orange '+hi.toFixed(2)+'</b>';
 const start=row*48+selected*3;
 el('vector').textContent='Row '+(1+(selected>>2))+', column '+(1+selected%4)+' · ['+
   Array.from(a.plane.slice(start,start+3),v=>v.toFixed(3)).join(', ')+']';
 let html='',right=0;
 for(let k=0;k<6;k++){
  const logit=a.logits[row*12+k+(broken?6:0)],guess=Number(logit>=0),truth=label(k);
  const correct=truth===guess;if(k<4&&correct)right++;
  const received=corners[pairs[k][0]]+'–'+corners[broken?substitute[k]:pairs[k][1]];
  html+='<tr><td>'+routes[k]+'<br><span>'+received+'</span></td><td>'+(truth?'Diff.':'Same')+
  '</td><td class="'+(correct?'ok':'no')+'">'+(guess?'Diff.':'Same')+
  '</td><td>'+(100/(1+Math.exp(-logit))).toFixed(1)+'%</td></tr>';
 }
 el('routes').innerHTML=html;
 el('reason').textContent=right+' of 4 sides correct. '+(broken?
 'The small text shows the substituted pair. Targets stay fixed. Over all assignments, the missing marker makes half the guesses wrong.':
 'Switch the wiring to give each reader an unrelated marker while keeping the original target.');
 html='';
 for(const s of Object.keys(db)){
  for(const m of names){
   const scores=db[s].arms[m].result.scores;
   html+='<tr class="'+(s===seed&&m===arm?'selected':'')+'"><td>'+m+' · '+s+'</td>'+
   [0,64,256,768].map(step=>'<td>'+percent(scores[step].sides,7680)+'</td>').join('')+'</tr>';
  }
 }
 el('scores').innerHTML=html;
 el('method').textContent=methods[names.indexOf(arm)]+' The sender uses '+a.result.sender+
 ' weights and biases, the receiver '+a.result.receiver+'. At step 768 this start got '+
 a.result.scores[768].whole.toLocaleString('en-US')+' of 1,920 whole images and '+
 a.result.scores[768].diagonal.toLocaleString('en-US')+' of 3,840 diagonals correct.';
}
el('frame').onclick=e=>{
 const r=el('frame').getBoundingClientRect();
 const k=Number(e.clientX>r.x+r.width/2)+2*Number(e.clientY>r.y+r.height/2);
 code^=1<<k;draw();
};
for(const key of ['arm','seed','scene','broken'])el(key).onchange=draw;
for(const [key,delta] of [['prev',-1],['next',1]]){
 el(key).onclick=()=>{el('scene').value=(Number(el('scene').value)+delta+120)%120;draw()};
}
el('error').onclick=()=>{
 const old=Number(el('scene').value)*16+code;
 for(let d=1;d<=1920;d++){
  const row=(old+d)%1920;
  if([0,1,2,3].some(k=>(current().logits[row*12+6+k]>=0)!==Boolean(label(k,row%16)))){
   el('broken').checked=true;code=row%16;el('scene').value=Math.floor(row/16);draw();return;
  }
 }
};
draw();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    dest = folder/"comparison.html"
    dest.write_text(HTML.replace("__DATA__", payload(folder)))
    print(dest, dest.stat().st_size, "bytes")
