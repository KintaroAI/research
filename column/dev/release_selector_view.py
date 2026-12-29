"""C117. Inspect every saved choice and the relationship between updates and answers offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import greyscale, pack
from check_cue_endpoints import DESTINATION, ROUTES
from check_release_selector import ARMS, ORIGINS, STEPS
from check_patch_logic import load


def export(out):
    summary = json.loads((out/"summary.json").read_text())
    audit = json.loads((out/"run_verified.json").read_text())
    records = summary["results"]
    count = 0
    for seed, base in ORIGINS.items():
        folder = out/str(seed)
        row = records[str(seed)]
        row["symbols"] = DESTINATION[base-200]
        row["tiles"] = greyscale(np.stack([load(folder/f"held_{r}.npz")["tiles"] for r in "AB"], 1))
        for arm in ARMS:
            decisions = load(folder/f"{arm}_routes.npz")
            for item, data in decisions.items():
                row[arm][item] = pack(data, "uint8")
                count += data.size
            timeline = row[arm]["timeline"]
            ordered = (decisions["routes"] == np.arange(0, 12, 2)).sum((1, 3))
            addresses = (decisions["addresses"] == row["symbols"]).sum((1, 3))
            np.testing.assert_array_equal(ordered, timeline["ordered"])
            np.testing.assert_array_equal(addresses, timeline["addresses"])
    if count != audit["addresses"]+audit["routes"]:
        raise ValueError("incomplete time series")
    result = dict(rows=records, arms=ARMS, steps=STEPS, pairs=ROUTES)
    return json.dumps(result, separators=(",", ":"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C117 · When can the selector learn again?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#122c3a;--soft:#465e6e;--line:#ccd9d9;--paper:#f5f4ee;--green:#086b58;--rust:#b03c23;--blue:#395e92}
body{margin:0;color:var(--ink);background:var(--paper);font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:26px clamp(12px,3vw,38px) 40px}
header{border-top:3px solid var(--ink);padding:15px 0}
h1,h2,p{margin:0}
h1{font:normal clamp(33px,4.1vw,56px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:6px 0}
h2{font-size:21px;letter-spacing:-.025em}
p{color:var(--soft)}
header p{max-width:92ch;font-size:17px}
small{font-size:12px;color:var(--green);letter-spacing:.1em;text-transform:uppercase;font-weight:750}
button,select,input{font:inherit;color:inherit;accent-color:var(--green);cursor:pointer}
button,select{background:white;border-radius:6px;border:1px solid var(--line);padding:5px 10px;min-height:35px}
button:hover,select:hover{border-color:var(--green)}
:focus-visible{outline:3px solid #c67c14;outline-offset:2px}
:disabled{color:#8c989f;cursor:default}
.controls,.inline,label,.legend{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.controls{gap:12px 16px;font-size:15px;border-top:1px solid var(--line);padding:12px 0}
.controls span{color:var(--soft)}
.inline{justify-content:space-between}
.surface{background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden}
article{min-width:0;padding:15px 18px}
.chart{display:grid;grid-template-columns:1.6fr 1fr}
.chart article+article{border-left:1px solid var(--line)}
.legend{gap:8px 16px;font-size:14px}
.Frozen{color:var(--blue)}.Immediate{color:var(--rust)}.Delayed{color:var(--green)}
.legend b:before{display:inline-block;content:"";margin-right:6px;width:15px;height:3px;vertical-align:middle;background:currentColor}
svg{width:100%;height:194px;display:block;overflow:visible;touch-action:none;cursor:crosshair}
svg text{font:12px system-ui,sans-serif;fill:var(--soft)}
#slider{width:100%;margin:5px 0 8px}
.muted,.explain{font-size:14px;color:var(--soft);margin:7px 0 0}
section{margin-top:16px}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:right;padding:7px 4px;border-bottom:1px solid var(--line);white-space:nowrap}
tr>th:first-child{text-align:left}
th{font-size:14px}
.status th,.status td{padding:7px 3px;font-size:14px}
#score{margin-top:10px}
.focus{background:#def1e9}
.duo{display:grid;grid-template-columns:1fr 1.24fr}
.duo article+article{border-left:1px solid var(--line)}
canvas{width:31px;height:31px;image-rendering:pixelated;vertical-align:middle}
.correct{color:var(--green)}
.error{color:var(--rust);background:#fce9dd}
#selection{margin-bottom:10px}
#cut{font-weight:700}
.now{font-size:17px;font-weight:700}
.status{margin:10px 0 12px}
.align{margin:10px 0 0}
.scroller{overflow:auto}.matrix th:first-child{position:sticky;left:0;background:white}
.counters{font-size:14px}
@media(max-width:1040px){
 .chart{grid-template-columns:1fr}
 .chart article+article{border:0;border-top:1px solid var(--line)}
 .status{max-width:620px}
}
@media(max-width:820px){
 .duo{display:block}
 .duo article+article{border:0;border-top:1px solid var(--line)}
 .matrix{table-layout:auto;font-size:clamp(11px,2.5vw,15px)}
 .matrix th,.matrix td{padding:6px 2px;font-size:inherit}
}
@media(max-width:540px){
 body{font-size:15px}
 article{padding:13px 11px}
 .controls{gap:9px}
 td,th,.status th,.status td{font-size:12px;padding:7px 2px}
 .duo th,.duo td{font-size:clamp(11px,3vw,14px)}
 .matrix th,.matrix td{font-size:clamp(10px,2.8vw,13px)}
 .inline{gap:9px}
 .legend{gap:9px}
 button,select{font-size:14px}
}
</style></head>
<body><main>
<header><small>Column lab · C117 &nbsp; / &nbsp; Visual routing over 240 updates</small>
<h1>When can the selector learn again?</h1>
<p>Two boards share a fitted selector that reads pictures as corner addresses. A new reader learns to compare the boards. Try updating the selector from the beginning, waiting 48 steps, or keeping it fixed.</p></header>
<div class="controls">
<label>Start <select id="seed"><option value="11601">11601 · known</option><option value="11602">11602 · known</option><option value="11701">11701 · fresh</option><option value="11702">11702 · fresh</option></select></label>
<label>Measure <select id="metric"><option value="ordered">Ordered requests</option><option value="addresses">Single addresses</option><option value="unordered">Unordered pairs</option><option value="distinct">Distinct selected pairs</option><option value="displacement">Selector movement</option></select></label>
<label>Show <select id="range"><option value="240">All 240 updates</option><option value="72">First 72 updates</option></select></label>
<button id="reset">Reset</button></div>
<div class="surface chart">
<article>
<div class="inline"><h2 id="title">Routing</h2><div class="legend"><b class="Frozen">Frozen</b><b class="Immediate">Immediate</b><b class="Delayed">Delayed</b></div></div>
<svg id="plot" role="img" aria-label="Recorded selector trajectories by update"></svg>
<input type="range" min="0" max="240" value="24" id="slider" aria-label="Training update">
<div class="inline"><span class="now" id="current"></span><div class="inline">
<button id="back" aria-label="Previous update">−</button><button id="forward" aria-label="Next update">+</button>
<button id="loss">Immediate loss</button><button id="later">Delayed loss</button><button id="release">Release</button></div></div>
<p class="explain" id="metricInfo"></p>
</article>
<article><h2>Across all held boards</h2>
<table class="status" id="status"></table><p id="threshold" class="counters" aria-live="polite"></p>
<p class="explain" id="meaning"></p>
<p class="explain">Delayed takes its first selector step at 49. The upper optimizer keeps running. Routes are evaluated at every step, including 0.</p>
</article>
</div>
<section><div class="inline" id="selection"><h2>Where does each cue lead?</h2>
<div class="inline"><label>Board <select id="role"><option>A</option><option>B</option></select></label><label>Scene <select id="scene"></select></label></div></div>
<div class="surface duo">
<article><small>Single symbols</small><table id="symbols"></table>
<p class="explain">Each picture should identify one corner. Red cells show mistakes.</p></article>
<article><small>Pairs of symbols</small><table id="choices"></table>
<p class="explain">Each row asks for two different corners. Either order gives the same comparison. Ordered scores also check which cue supplied each address.</p></article>
</div></section>
<section>
<div class="inline"><h2>Did the upper reader get the right answer?</h2>
<label>Request pairings <select id="split"><option>withheld</option><option>practiced</option></select></label></div>
<div id="score" class="surface"><article>
<div class="scroller"><table class="matrix" id="matrix"></table></div>
<p class="explain" id="detail"></p>
<p class="explain">Full answers were scored only at the saved checkpoints. The highlight follows the most recent checkpoint at or before the slider. Withheld questions use a pair of requests from the same family. Practiced questions combine two different families.</p>
</article></div></section>
<p class="explain align">Fresh starts change the upper weights and images. The two fitted selectors and the symbol meanings stay the same. This test cannot tell whether a selector could learn a changed mapping.</p>
</main><script type="application/json" id="records">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {rows,arms,steps,pairs}=JSON.parse(el("records").textContent);
const corners=["NW","NE","SW","SE"];
const labels=pairs.map(pair=>pair.map(k=>corners[k]).join("→"));
const colors=["#395e92","#b03c23","#086b58"];
const maxes={ordered:288,addresses:192,unordered:288,distinct:6};
const captions={
 ordered:"Correct ordered requests",addresses:"Correct individual addresses",
 unordered:"Correct unordered pairs",distinct:"Distinct selected pairs",displacement:"Selector movement"
};
const info={
 ordered:"288 choices per step. The two pictured symbols must reach their intended corners in order.",
 addresses:"192 symbols per step. Every tile is decoded independently.",
 unordered:"288 choices per step. Reversing the corners counts as correct here.",
 distinct:"How many of the six pairs are used at least once? A value of one marks a collapse.",
 displacement:"Euclidean distance from the original selector weights. A moving selector can keep all its addresses."
};
for(const row of Object.values(rows)){
 row.tiles=atob(row.tiles);
 for(const mode of arms)for(const key of ["addresses","routes"])row[mode][key]=atob(row[mode][key]);
}
el("scene").innerHTML=Array.from({length:24},(_,i)=>'<option>'+(i+1)+'</option>').join("");
const sum=v=>Array.isArray(v)?v[0]+v[1]:v;
const pct=(x,n)=>(x*100/n).toFixed(1)+"%";
const fmt=x=>x.toLocaleString("en-US");
const distance=x=>x===0?"0":x<.01?x.toExponential(1):x.toFixed(3);
const start=()=>rows[el("seed").value];
const now=()=>Number(el("slider").value);
function cell(word,ok){
 return '<td class="'+(ok?"correct":"error")+'">'+word+'</td>';
}
function table(columns,body){
 return '<thead><tr>'+columns.map(h=>'<th>'+h+'</th>').join("")+'</tr></thead><tbody>'+body+'</tbody>';
}
function chart(row,step,limit){
 const metric=el("metric").value,plot=el("plot"),w=plot.clientWidth;
 const data=arms.map(arm=>row[arm].timeline[metric].slice(0,limit+1).map(sum));
 const maximum=maxes[metric]||Math.max(...data.flat(),.001);
 el("title").textContent=captions[metric];
 const width=w-70;
 const x=i=>50+i*width/limit, y=v=>155-125*v/maximum;
 let svg='<rect x="50" width="'+(x(48)-50)+'" y="30" height="125" fill="#edf2f7"/>';
 for(let f=0;f<=1;f+=.5){
  const px=y(maximum*f),value=maxes[metric]?maximum*f:distance(maximum*f);
  svg+='<path d="M50 '+px+' H'+x(limit)+'" stroke="#cfdbda"/><text x="43" y="'+(px+4)+'" text-anchor="end">'+value+'</text>';
 }
 for(const k of (limit===72?[0,24,48,72]:[0,48,120,192,240])){
  svg+='<text x="'+x(k)+'" y="177" text-anchor="middle">'+k+'</text>';
 }
 const cut=x(49);
 svg+='<path d="M'+cut+' 24 V158" stroke="#567766" stroke-dasharray="4 3"/>';
 svg+='<text x="'+cut+'" y="17" text-anchor="middle">Release</text>';
 data.forEach((series,index)=>{
  const d=series.map((v,i)=>(i?"L":"M")+x(i).toFixed(2)+" "+y(v).toFixed(2)).join("");
  const dash=["","9 4","3 3"][index];
  svg+='<path d="'+d+'" stroke="'+colors[index]+'" stroke-width="'+[4,3,2.5][index]+'" fill="none" stroke-dasharray="'+dash+'"/>';
 });
 svg+='<path d="M'+x(step)+' 25 V155" stroke="#132b37" stroke-width="1.4"/>';
 data.forEach((series,index)=>{
  svg+='<circle cx="'+x(step)+'" cy="'+y(series[step])+'" r="'+[6,4.5,3][index]+'" fill="'+colors[index]+'"/>';
 });
 plot.innerHTML=svg;
 el("metricInfo").textContent=info[metric]+" Coincident lines indicate the same score.";
}
function status(row,step){
 const body=arms.map(mode=>{
  const series=row[mode].timeline;
  return '<tr><th class="'+mode+'">'+mode+'</th><td>'+sum(series.addresses[step])+'</td><td>'+sum(series.ordered[step])+'</td><td>'+series.distinct[step]+'</td><td>'+distance(series.displacement[step])+'</td></tr>';
 }).join("");
 el("status").innerHTML=table(["Method","Tiles","Routes","Pairs","Move"],body);
 const lost=[];
 for(const mode of arms){
  const series=row[mode].timeline;
  for(const side of [0,1]){
   const n=series.addresses[step][side], m=series.ordered[step][side];
   if(n/96<.99 || m/144<.99)lost.push(mode+" on "+(side?"B":"A")+" ("+n+"/96 tiles, "+m+"/144 routes)");
  }
 }
 el("threshold").textContent=lost.length?"Below 99% at this step — "+lost.join(", ")+".":"All three methods cleared 99% on both boards at this step.";
 el("threshold").className="counters "+(lost.length?"Immediate":"Delayed");
 const onset=row.Immediate.first_loss,collapse=row.Immediate.first_collapse,later=row.Delayed.first_loss;
 const first=onset===null?"Immediate never fell below the routing threshold.":"Immediate first fell below the threshold at step "+onset+".";
 const second=collapse===null?"":" It first selected only one pair at step "+collapse+".";
 const third=later===null?" Delayed stayed above the threshold.":" Delayed first fell below the threshold at step "+later+".";
 el("meaning").textContent="Counts cover 192 tiles, 288 ordered routes and six possible pairs. A loss means less than 99% on either board for addresses or ordered routes. "+first+second+third;
 el("loss").disabled=onset===null;el("later").disabled=later===null;
}
function cues(row,step){
 const role=el("role").value==="B"?1:0;
 const scene=Number(el("scene").value)-1;
 const i=(step*24+scene)*2+role;
 const read=(mode,k)=>row[mode].addresses.charCodeAt(i*4+k);
 const route=(mode,k)=>row[mode].routes.charCodeAt(i*6+k);
 let tiles="",routes="";
 for(let k=0;k<4;k++){
  const target=row.symbols[k];
  tiles+='<tr><th><canvas width="16" height="16" aria-label="Symbol for '+corners[target]+'"></canvas></th><td>'+corners[target]+'</td>'+arms.map(mode=>cell(corners[read(mode,k)],read(mode,k)===target)).join("")+'</tr>';
 }
 el("symbols").innerHTML=table(["Tile","Goal",...arms],tiles);
 el("symbols").querySelectorAll("canvas").forEach((canvas,k)=>{
  const ctx=canvas.getContext("2d"),image=ctx.createImageData(16,16);
  const offset=((scene*2+role)*4+k)*256;
  for(let j=0;j<256;j++){
   const v=row.tiles.charCodeAt(offset+j);
   image.data.set([v,v,v,255],4*j);
  }
  ctx.putImageData(image,0,0);
 });
 for(let k=0;k<6;k++){
  routes+='<tr><th>'+labels[k*2]+'</th>'+arms.map(mode=>cell(labels[route(mode,k)],route(mode,k)===2*k)).join("")+'</tr>';
 }
 el("choices").innerHTML=table(["Asked",...arms],routes);
}
function scores(row,step){
 const key=el("split").value, last=steps.filter(s=>s<=step).at(-1);
 const content=arms.map(mode=>{
  const cells=steps.map(k=>{
   const s=row[mode].steps[k][key];
   return '<td title="'+fmt(s.right)+' / '+fmt(s.total)+'" class="'+(last===k?"focus":"")+'">'+pct(s.right,s.total)+'</td>';
  });
  return '<tr><th class="'+mode+'">'+mode+'</th>'+cells.join("")+'</tr>';
 }).join("");
 el("matrix").innerHTML=table(["Step",...steps],content);
 const current=el("matrix").querySelector("td.focus");
 const panel=el("matrix").parentNode;
 if(current)panel.scrollLeft=Math.max(0,current.getBoundingClientRect().left-panel.getBoundingClientRect().left+panel.scrollLeft-panel.clientWidth*.60);
 el("detail").textContent="At step "+last+" both requested pairs reached the upper reader on "+arms.map(mode=>{
  const s=row[mode].steps[last][key];
  return s.eligible+"/"+s.tables+" tables with "+mode;
 }).join(", ")+". Each table contains 256 answers.";
}
function draw(){
 const row=start(), limit=Number(el("range").value);
 el("slider").max=limit;
 const step=now();
 el("current").textContent="Update "+step;
 el("forward").disabled=step===limit;
 el("back").disabled=step===0;
 chart(row,step,limit);status(row,step);cues(row,step);scores(row,step);
}
function move(i){
 if(i>Number(el("range").value)){el("range").value=240;el("slider").max=240}
 el("slider").value=i;draw();
}
function reset(){
 for(const [key,value] of Object.entries({seed:11601,metric:"ordered",range:240,role:"A",scene:1,split:"withheld"}))el(key).value=value;
 move(24);
}
el("plot").addEventListener("pointerdown",event=>{
 const bounds=el("plot").getBoundingClientRect();
 const k=Math.round((event.clientX-bounds.left-50)*Number(el("range").value)/(bounds.width-70));
 move(Math.max(0,Math.min(Number(el("range").value),k)));
});
el("slider").oninput=draw;
for(const item of document.querySelectorAll("select"))item.onchange=draw;
el("reset").onclick=reset;el("back").onclick=()=>move(now()-1);el("forward").onclick=()=>move(now()+1);
el("loss").onclick=()=>move(start().Immediate.first_loss);el("later").onclick=()=>move(start().Delayed.first_loss);el("release").onclick=()=>move(49);
window.addEventListener("resize",draw);
reset();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out/"comparison.html"
    path.write_text(HTML.replace("__DATA__", export(args.out)))
    print(path)
