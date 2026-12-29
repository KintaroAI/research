"""Export a self-contained F178 attention microscope using a saved QKV pack."""
import base64
import json
from pathlib import Path
import sys

import numpy as np

from attention_replay import evaluate, load_head

FIRST, COUNT, REMOTE = 4096, 64, 3968
END = FIRST + COUNT
METHODS = ('Full', 'Tree', 'Recent', 'Mean', 'Time8', 'Lag', 'Local')


def encode(weights):
    """Float32 run lengths. Repeated summary values and masked cells are common."""
    rows = np.asarray(weights, dtype='<f4')
    if rows.shape != (COUNT, 8192) or not np.isfinite(rows).all() or (rows < 0).any():
        raise ValueError('unexpected attention rows')
    np.testing.assert_allclose(rows.sum(1, dtype='f8'), 1, atol=2e-6, rtol=0)
    if np.any(rows[np.arange(rows.shape[1]) > np.arange(FIRST, END)[:, None]]):
        raise ValueError('unexpected future mass')
    packed = []
    for row in rows[:, :END]:
        # Encode the exclusive endpoint and weight of each constant run.
        ends = np.flatnonzero(np.r_[row[:-1] != row[1:], True])+1
        parts = np.empty(len(ends), [('end', '<u2'), ('value', '<f4')])
        parts['end'], parts['value'] = ends, row[ends-1]
        packed.append(parts.tobytes())
    return base64.b64encode(b''.join(packed)).decode('ascii')


def capture(out):
    qkv, text = load_head(out/'pack', 'report-1461', layer=2, head=1)
    pos = np.arange(FIRST, END)
    result = evaluate(qkv, pos, METHODS)
    methods = {}
    full = np.asarray(result['Full']['weights'], dtype=np.float64)
    values = qkv[:END, 2].astype(np.float64)
    ref = full[:, :END] @ values
    for name in METHODS:
        item = result[name]
        weights = np.asarray(item['weights'], dtype=np.float64)
        delta = np.abs(full-weights).sum(1)/2
        np.testing.assert_allclose(delta, item['tv'], rtol=1e-5, atol=1e-6)
        # Check that expanded summary rows reproduce the value read.
        err = np.linalg.norm((full[:, :END]-weights[:, :END]) @ values, axis=1)
        relative = err / np.linalg.norm(ref, axis=1)
        np.testing.assert_allclose(relative, item['rrmse'], rtol=1e-4, atol=2e-5)
        np.testing.assert_array_equal(item['local_reads'], pos-REMOTE+1)
        methods[name] = dict(weights=encode(weights), tv=delta.tolist(),
                             rms=np.asarray(item['rrmse']).tolist(),
                             far=weights[:, :REMOTE].sum(1).tolist(),
                             exact=item['exact_reads'].astype(int).tolist(),
                             summaries=item['summaries'].astype(int).tolist(),
                             coverage=item['remote_mass'].tolist())
    return dict(first=FIRST, rows=COUNT, remote=REMOTE, text=text[:END].tolist(), methods=methods)


def main(out):
    data = json.dumps(capture(out), separators=(',', ':'), allow_nan=False)
    html = PAGE.replace('/*RESULTS*/', data.replace('<', r'\u003c'))
    if len(html.encode('utf-8')) >= 4_000_000:
        raise ValueError('page exceeds portable size limit')
    (out/'comparison.html').write_text(html, encoding='utf-8')


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where attention goes · F178</title>
<style>
:root{--bg:#f5f6f2;--fg:#102932;--soft:#4c646c;--teal:#00665d;--stroke:#d7e0df;
--mono:ui-monospace,Consolas,'Liberation Mono',monospace;--paper:#fff;--fog:#f1f5f4}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,sans-serif}
h1,h2,h3,p{margin:0}
main{width:min(1240px,94%);margin:30px auto 52px}
header{margin:0 0 18px}
.overline{font:600 12px/1.5 var(--mono);letter-spacing:.095em;text-transform:uppercase;color:var(--teal)}
h1{font:normal clamp(36px,5vw,56px)/1.06 Georgia,serif;letter-spacing:-.035em;margin:7px 0 10px}
h2{font-size:19px;letter-spacing:-.02em}
h3{font-size:15px;font-weight:650}
header p{max-width:90ch}
small,.small{font-size:14px;color:var(--soft)}
button,select{padding:7px 11px;font:inherit;line-height:1.3;color:inherit;cursor:pointer;
  border:1px solid #b8c8c9;border-radius:7px;background:white}
button:hover,select:hover{background:#edf6f2}
button:disabled{opacity:.45;cursor:default}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
:focus-visible{outline:3px solid #236acf;outline-offset:3px}
button,select,input{accent-color:var(--teal)}
.card{background:var(--paper);border:1px solid var(--stroke);border-radius:14px;padding:20px;min-width:0}
.grid{display:grid;grid-template-columns:1.95fr 1fr;gap:14px;margin:12px 0}
.flex,.spread,.control{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.spread{justify-content:space-between}
#actions{padding:13px 16px;font-size:14px}
#actions select{font-weight:650}
#description{flex:1 1 250px;color:var(--soft)}
#compare{min-width:105px}
.control{gap:4px}
#maps{position:relative}
.bar{font-size:14px;margin-bottom:12px}
#scope{margin-top:5px;font-size:14px;color:var(--soft)}
#legend{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:10px 0 3px;font-size:12px;color:var(--soft)}
.ramp{flex:1;min-width:300px}
#scale{height:9px;border-radius:3px}
.labels{position:relative;height:16px;font-size:11px;font-variant-numeric:tabular-nums}
.labels b{position:absolute;top:0;font-weight:500}
.labels b:not(:first-child):not(:last-child){transform:translateX(-50%)}
.labels b:nth-child(2){left:25%}
.labels b:nth-child(3){left:50%}
.labels b:nth-child(4){left:75%}
.labels b:last-child{right:0}
#legend span::before{content:'';display:inline-block;width:10px;height:10px;border-radius:2px;
   background:var(--swatch);margin-right:4px}
.plane{margin-top:14px}
.matrix{position:relative;margin:5px 0 0 39px;cursor:crosshair}
.axis{position:absolute;left:-39px;top:0;bottom:0;font:12px var(--mono);
 display:flex;flex-direction:column;justify-content:space-between;color:var(--soft)}
.xaxis{margin:3px 0 0 39px;color:var(--soft);font:12px var(--mono);display:flex;justify-content:space-between}
canvas{width:100%;height:clamp(163px,15vw,240px);display:block;image-rendering:pixelated;background:#171c32}
.cursor{position:absolute;pointer-events:none;inset:0}
.cursor div,.cursor b,.cursor i{pointer-events:none;position:absolute}
.cursor div{height:1px;left:0;right:0;background:#fffb;box-shadow:0 1px #1520377a}
.cursor b{width:1px;top:0;bottom:0;background:#fffb;box-shadow:1px 0 #1520377a}
.cursor i{border:2px solid white;box-shadow:0 0 0 1px #122331;border-radius:50%;width:10px;height:10px;
 transform:translate(-50%,-50%)}
#live{margin-top:12px;padding:7px 9px;border-radius:7px;background:var(--fog);font-size:13px;font-variant-numeric:tabular-nums}
#counts{font-size:13px;margin-top:9px;color:var(--soft)}
#maps footer{font-size:13px;color:var(--soft);margin-top:12px}
#inspector{font-size:14px}
#inspector h2{margin-bottom:5px}
#inspector hr{border:none;border-top:1px solid var(--stroke);margin:16px 0}
.shuttle{display:grid;grid-template-columns:36px 1fr 36px;gap:10px;align-items:center;margin:9px 0}
.shuttle button{padding:5px;font-size:16px}
.shuttle input{width:100%;min-width:0;margin:0}
.text{font:14px/1.5 var(--mono);background:var(--fog);border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;padding:11px 12px}
mark{background:#ffe295;color:var(--fg);border-radius:1px}
#selection{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:12px}
#selection b{display:block;font-size:clamp(17px,1.7vw,22px);font-variant-numeric:tabular-nums;letter-spacing:-.04em;font-weight:650}
#selection small{font-size:13px}
#picked{color:var(--teal)}
#clarify{margin:5px 0 12px;color:var(--soft);font-size:13px}
#shortcuts{gap:6px}
#shortcuts button{padding:7px 9px;font-size:13px}
#rowStats{font-size:14px;font-variant-numeric:tabular-nums}
#rowStats .spread{margin-bottom:5px}
#rowStats b{font-weight:600}
#comparison{display:grid;grid-template-columns:2.1fr 1fr;gap:28px;align-items:start}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;width:100%;margin-top:9px}
th,td{text-align:right;border-bottom:1px solid var(--stroke);padding:8px 6px}
th{color:var(--soft);font-weight:550;font-size:13px}
th:first-child,td:first-child{text-align:left}
tr.highlight{color:var(--teal);font-weight:700;background:#eef7f3}
tr button{background:none;border:0;padding:3px 0;text-decoration:underline;text-underline-offset:3px}
#comparison p{font-size:14px;margin:6px 0 10px;color:var(--soft)}
#note{font-size:13px;margin:16px 4px;color:var(--soft)}
@media(max-width:965px){
.grid,#comparison{grid-template-columns:1fr}
#inspector{display:grid;grid-template-columns:1fr 1fr;gap:18px}
#inspector hr{display:none}
#rowStats{grid-column:1/-1}
}
@media(max-width:600px){
main{width:94%;margin-top:20px}
.card{padding:14px}
body{font-size:15px}
#inspector{display:block}
#inspector hr{display:block}
#actions{padding:12px}
#actions>.flex{width:100%}
#actions select{flex:1}
#description{font-size:13px}
.bar .control{flex-wrap:nowrap}
.bar button{padding:7px 8px;font-size:13px}
.matrix,.xaxis{margin-left:34px}
.axis{left:-34px;font-size:11px}
.xaxis{font-size:11px}
#legend{gap:5px 10px}
.ramp{flex-basis:100%;min-width:0}
.labels{font-size:10px}
.overline{letter-spacing:.045em}
#scope{font-size:13px}
canvas{height:150px}
th,td{padding:7px 2px;font-size:12px}
#comparison{gap:16px}
}
@media(max-width:354px){.labels b:nth-child(2){display:none}}
</style>
</head>
<body>
<main>
<header>
<div class="overline">F178 · TinyStories · Layer&nbsp;2 · Head&nbsp;1</div>
<h1>Where attention goes</h1>
<p>Every new byte asks a question about the text so far. Compare the full set of attention weights with a reconstruction from the same recorded keys and values.</p>
</header>
<section class="card spread" id="actions">
<div class="flex"><label for="compare">Compare full attention with</label><select id="compare"></select></div>
<p id="description"></p>
</section>
<div class="grid">
<section class="card" id="maps">
<div class="spread bar">
<div class="control" id="mode" aria-label="Key range">
<button id="all">Overview</button><button id="near">Near</button><button id="zoom">Zoom</button>
</div>
<div class="control">
<button id="back" aria-label="Previous key range">←</button>
<button id="next" aria-label="Next key range">→</button>
</div>
</div>
<p id="scope"></p>
<div id="legend">
<div class="ramp"><div id="scale"></div><div class="labels"><b>0.000001%</b><b>0.0001%</b><b>0.01%</b><b>1%</b><b>100%</b></div></div>
<span style="--swatch:#080c19">Zero</span><span style="--swatch:#dbe2e2">Future</span>
</div>
<div class="plane">
<div class="spread"><h3>Full attention</h3><small id="fullLabel"></small></div>
<div class="matrix">
<div class="axis"><span>4096</span><span>4159</span></div>
<canvas id="ref" aria-label="Full attention weights. Use the query and key controls to inspect a cell."></canvas>
<div class="cursor"><div></div><b></b><i></i></div>
</div>
<div class="xaxis"></div>
</div>
<div class="plane">
<div class="spread"><h3 id="testLabel"></h3><small id="selectedLabel"></small></div>
<div class="matrix">
<div class="axis"><span>4096</span><span>4159</span></div>
<canvas id="test" aria-label="Reconstructed attention weights. Use the query and key controls to inspect a cell."></canvas>
<div class="cursor"><div></div><b></b><i></i></div>
</div>
<div class="xaxis"></div>
</div>
<div id="live" class="spread"><b id="where"></b><span id="selected"></span></div>
<footer>Choose a cell in either map. Rows are successive queries. Columns run from earlier to later keys. Color shows attention probability on a shared logarithmic scale.</footer>
</section>
<aside class="card" id="inspector">
<div>
<div class="overline">Inspect the selected row</div>
<h2 id="queryTitle"></h2>
<div class="shuttle">
<button id="prevQ" aria-label="Previous query">←</button>
<input id="query" type="range" min="4096" max="4159" aria-label="Query byte">
<button id="nextQ" aria-label="Next query">→</button>
</div>
<div id="qText" class="text"></div>
</div>
<hr>
<div>
<h2 id="keyTitle"></h2>
<div class="shuttle">
<button id="prevK" aria-label="Previous key or group">←</button>
<input id="key" type="range" min="0" aria-label="Key byte or group">
<button id="nextK" aria-label="Next key or group">→</button>
</div>
<div id="kText" class="text"></div>
<div id="selection">
<div><small>Full attention</small><b id="base"></b></div>
<div><small id="label"></small><b id="picked"></b></div>
</div>
<p id="clarify"></p>
<div class="flex" id="shortcuts">
<button id="peak">Distant peak</button><button id="miss">Largest gap</button><button id="inspect">Inspect byte</button>
</div>
</div>
<hr>
<div id="rowStats">
<div class="spread"><span>Probability shifted</span><b id="rowTV"></b></div>
<div class="spread"><span>Output error</span><b id="rowError"></b></div>
<div id="counts"></div>
</div>
</aside>
</div>
<section class="card" id="comparison">
<div>
<h2 id="tableTitle"></h2>
<p>Choose a method in the table to see its reconstructed map. Each row below uses the selected query.</p>
<table>
<thead><tr><th>Method</th><th>Distant<br>weight</th><th>Probability<br>shifted</th><th>Output<br>error</th></tr></thead>
<tbody id="results"></tbody>
</table>
</div>
<div>
<h2>How to read the scores</h2>
<p><b>Flat bands</b> can come from compressed passages. A summary gives each byte an equal share of its weight. Zoom to inspect individual bytes.</p>
<p><b>Distant weight</b> adds all probability assigned to bytes 0–3967. The previous 128-byte block and the current block up to the query are local.</p>
<p><b>Probability shifted</b> is total variation distance. It tells how much attention would have to move to recover the full row.</p>
<p><b>Output error</b> compares the weighted value vectors. It divides the length of their difference by the length of the full output. A large change in the map can still give a similar output.</p>
</div>
</section>
<p id="note">F157 Dense · Seed 1461 · F146 open report row 32 · Zero-based byte positions. This illustration replays 64 consecutive queries. The main study samples every 32nd query over a longer stretch. Every estimate uses a dense model’s recorded states. It measures attention inside one head. It cannot establish whole-model language quality or speed. The page shows probabilities at float32 precision. The score table uses the original float64 calculations. Spaces and line breaks in a one-byte selection appear as ␣ and ↵.</p>
</main>
<script>
'use strict';
const data=/*RESULTS*/;
const $=id=>document.getElementById(id), all=sel=>document.querySelectorAll(sel);
const {first,rows,remote,methods}=data, end=first+rows, raw=Uint8Array.from(data.text);
const details={
 Tree:'Search by average key, open four 32-byte leaves and keep one summary for every skipped branch.',
 Recent:'Open the four most recent distant leaves. Keep one summary per skipped branch.',
 Mean:'Use the same search as Tree, then discard every skipped branch. Only the opened leaves and local bytes contribute.',
 Time8:'Use the same search as Tree. Divide each skipped branch into eight consecutive groups and average each group separately.',
 Lag:'Run the Tree search and read with the previous query. The keys and values still include the current byte.',
 Local:'Read only the preceding 128-byte block and the current block up through the query.'
};
const fmt=x=>Math.abs(x)<1e-11?'0%':(100*x).toFixed(2)+'%';
function exact(x){
 if(!x)return '0%';
 const digits=Math.min(8,Math.max(2,2-Math.floor(Math.log10(x*100))));
 return (100*x).toFixed(digits)+'%';
}
const clip=(x,a,b)=>Math.min(b,Math.max(a,x));
const sum=(xs,i,j)=>{let s=0;for(let t=i;t<j;t++)s+=xs[t];return s};
function unpack(encoded){
 const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)), v=new DataView(bytes.buffer);
 let i=0;
 const result=Array.from({length:rows},()=>{
   let j=0;
   const line=new Float32Array(end);
   while(j<end){
     const finish=v.getUint16(i,true);
     if(finish> end || finish<=j)throw Error('Invalid weight extent');
     line.fill(v.getFloat32(i+2,true),j,finish);
     i+=6;j=finish;
   }
   if(Math.abs(sum(line,0,end)-1)>2e-6)throw Error('Invalid probability sum');
   return line;
 });
 if(i!==bytes.length)throw Error('Extra weights');
 return result;
}
for(const [name,d] of Object.entries(methods)){
 d.weights=unpack(d.weights);
 if(d.weights.some((w,r)=>Math.abs(sum(w,0,remote)-d.far[r])>2e-6))throw Error('Invalid distant weight');
 if(name!=='Full')$('compare').add(new Option(name,name));
}
const palette=[[32,29,68],[51,58,125],[56,95,161],[26,143,174],[15,176,153],[119,205,132],[215,225,106],[255,203,83],[255,130,52]];
$('scale').style.background='linear-gradient(to right,'+palette.map(c=>'rgb('+c.join(',')+')').join(',')+')';
function rgb(p){
 if(p===0)return [8,12,25,255];
 const t=clip(Math.log10(p)+8,0,8);
 const i=Math.min(7,Math.floor(t));
 return [...palette[i].map((x,j)=>Math.round(x+(t-i)*(palette[i+1][j]-x))),255];
}
let row=31, key=0, method='Tree', mode='all', start=0, step=32, size=end;
const positions=()=>size/step;
const full=methods.Full.weights;
function draw(id,weights){
 const canvas=$(id);
 canvas.width=positions();canvas.height=rows;
 const ctx=canvas.getContext('2d'), img=ctx.createImageData(canvas.width,canvas.height);
 let i=0;
 for(let r=0;r<rows;r++){
   for(let k=start;k<start+size;k+=step){
     const color=k>first+r?[219,226,226,255]:rgb(sum(weights[r],k,k+step));
     img.data.set(color,i);i+=4;
   }
 }
 ctx.putImageData(img,0,0);
}
function showMaps(){
 $('compare').value=method;
 $('description').textContent=details[method];
 $('testLabel').textContent=method+' reconstruction';
 for(const id of ['all','near','zoom'])$(id).setAttribute('aria-pressed',id===mode);
 const group=step===1?'One byte per column.':'Each column sums attention over 32 bytes.';
 $('scope').textContent='Queries 4096–4159 × keys '+start+'–'+(start+size-1)+'. '+group;
 $('back').disabled=mode==='all'||start===0;
 $('next').disabled=mode==='all'||start+size===end;
 $('key').min=start;
 $('key').max=start+size-step;
 $('key').step=step;
 draw('ref',full);
 draw('test',methods[method].weights);
 for(const a of all('.xaxis')){
   a.replaceChildren();
   for(const item of [start,'Key byte →',start+size-1]){
     const s=document.createElement('span');s.textContent=item;a.append(s);
   }
 }
 show();
}
function context(id,k,n,left,right){
 const text=(a,b)=>new TextDecoder().decode(raw.subarray(a,b));
 const mark=document.createElement('mark');
 const s=text(k,k+n);
 mark.textContent=n===1?s.replace(' ','␣').replace('\n','↵'):s;
 $(id).replaceChildren((left>0?'…':'')+text(left,k),mark,text(k+n,right));
}
function populateTable(){
 const body=$('results');body.replaceChildren();
 $('tableTitle').textContent='Seven methods at query byte '+(first+row);
 for(const [name,item] of Object.entries(methods)){
   const tr=body.insertRow();
   if(name===method)tr.className='highlight';
   const cell=tr.insertCell();
   if(name==='Full')cell.textContent=name;
   else {
     const b=document.createElement('button');
     b.textContent=name;
     b.onclick=()=>{method=name;showMaps();$('actions').scrollIntoView({block:'start'})};
     cell.append(b);
   }
   for(const metric of [item.far,item.tv,item.rms])tr.insertCell().textContent=fmt(metric[row]);
 }
}
function show(){
 const t=first+row, last=Math.min(t+1,key+step), item=methods[method];
 $('queryTitle').textContent='Query byte '+t;
 $('query').value=t;
 $('prevQ').disabled=row===0;
 $('nextQ').disabled=row===rows-1;
 $('prevK').disabled=key===start;
 $('nextK').disabled=key===start+size-step;
 $('key').value=key;
 $('keyTitle').textContent=step===1?'Key byte '+key:'Keys '+key+'–'+(key+step-1);
 context('qText',t,1,t-71,t+1);
 if(key>t)$('kText').textContent='Future bytes are unavailable at this query.';
 else context('kText',key,last-key,Math.max(0,key-25),Math.min(last+25,t+1));
 const a=sum(full[row],key,last), b=sum(item.weights[row],key,last);
 $('base').textContent=exact(a);
 $('picked').textContent=exact(b);
 $('label').textContent=method;
 $('where').textContent='Query '+t+' · '+(step===1?'key '+key:'keys '+key+'–'+(key+step-1));
 $('selected').textContent='Full '+exact(a)+'   ·   '+method+' '+exact(b);
 $('clarify').textContent=key>t?'Masked in both maps.':step===1?
  'Weight assigned to this individual byte.':
  'Total weight of '+(last-key)+' visible bytes. Inspect the strongest byte in this group.';
 $('inspect').hidden=step===1;
 $('inspect').disabled=key>t;
 $('rowTV').textContent=fmt(item.tv[row]);
 $('rowError').textContent=fmt(item.rms[row]);
 $('counts').textContent=method+' reads '+item.exact[row]+' distant bytes directly and uses '+item.summaries[row]+' summaries. The exact distant bytes account for '+fmt(item.coverage[row])+' of the full model’s distant attention.';
 $('fullLabel').textContent=fmt(methods.Full.far[row])+' distant';
 $('selectedLabel').textContent=fmt(item.far[row])+' distant';
 const x=100*(key-start+step/2)/size+'%',y=100*(row+.5)/rows+'%';
 for(const cross of all('.cursor')){
   cross.children[0].style.top=y;
   cross.children[1].style.left=x;
   cross.children[2].style.left=x;
   cross.children[2].style.top=y;
 }
 populateTable();
}
function focusRange(next,k,offset=null){
 mode=next;
 size=mode==='all'?end:mode==='near'?end-remote:128;
 start=mode==='all'?0:mode==='near'?remote:clip(offset??(Math.floor(k/32)*32-32),0,end-size);
 step=mode==='all'?32:1;
 key=clip(Math.floor(k/step)*step,start,start+size-step);
 showMaps();
}
function strongest(a,b,measure){
 let winner=a, high=-1;
 for(let k=a;k<b;k++){
   const s=measure(k);
   if(s>high){winner=k;high=s}
 }
 return winner;
}
function chooseByte(){
 const k=strongest(key,key+step,i=>full[row][i]);
 focusRange('zoom',k);
}
$('inspect').onclick=chooseByte;
$('all').onclick=()=>focusRange('all',key);
$('near').onclick=()=>focusRange('near',key<remote?first+row:key);
$('zoom').onclick=chooseByte;
$('compare').onchange=e=>{method=e.target.value;showMaps()};
$('query').oninput=e=>{row=Number(e.target.value)-first;show()};
$('key').oninput=e=>{key=Number(e.target.value);show()};
for(const [id,d] of [['prev',-1],['next',1]]){
 $(id+'Q').onclick=()=>{row=clip(row+d,0,rows-1);show()};
 $(id+'K').onclick=()=>{key=clip(key+d*step,start,start+size-step);show()};
}
function page(d){
 const a=clip(start+d*128,0,end-128);
 focusRange('zoom',a+Math.min(key-start,127),a);
}
$('back').onclick=()=>page(-1);
$('next').onclick=()=>page(1);
$('peak').onclick=()=>focusRange('zoom',strongest(0,remote,k=>full[row][k]));
$('miss').onclick=()=>focusRange('zoom',strongest(0,first+row+1,k=>Math.abs(full[row][k]-methods[method].weights[row][k])));
for(const c of all('canvas')){
 function select(e){
   const r=c.getBoundingClientRect();
   const x=clip(Math.floor((e.clientX-r.left)/r.width*positions()),0,positions()-1);
   row=clip(Math.floor((e.clientY-r.top)/r.height*rows),0,rows-1);
   key=start+x*step;
   show();
 }
 c.addEventListener('click',select);
 c.addEventListener('pointermove',e=>{if(e.pointerType==='mouse'&&(e.buttons&1))select(e)});
}
const distant=strongest(0,remote,k=>full[row][k]);
focusRange('all',distant);
</script>
</body>
</html>
"""


if __name__ == '__main__':
    main(Path(sys.argv[1]))
