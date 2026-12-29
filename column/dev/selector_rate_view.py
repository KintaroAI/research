"""C118. A local comparison of the two selector rates on each C117 case."""
import argparse
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import greyscale, pack
from check_cue_endpoints import DESTINATION, ROUTES
from check_release_selector import ORIGINS, STEPS
from release_selector_view import HTML as PREVIOUS

CSS = PREVIOUS.split("<style>")[1].split("</style>")[0]


def export(out):
    data = json.loads((out/"summary.json").read_text())["results"]
    audit = json.loads((out/"run_verified.json").read_text())
    count = 0
    for seed, key in ORIGINS.items():
        row = data[str(seed)]
        folder = out/str(seed)
        row["symbols"] = DESTINATION[key-200]
        rows = []
        for side in "AB":
            with np.load(folder/f"held_{side}.npz") as source:
                rows.append(source["tiles"])
        row["tiles"] = greyscale(np.stack(rows, 1))
        for rate in ("Standard", "Small"):
            timeline = row[rate]["timeline"]
            with np.load(folder/rate/"Delayed_routes.npz") as saved:
                for name in ("addresses", "routes"):
                    row[rate][name] = pack(saved[name], "uint8")
                    count += saved[name].size
                np.testing.assert_array_equal(timeline["margin"], saved["margin"])
                np.testing.assert_array_equal(timeline["addresses"],
                                              (saved["addresses"] == row["symbols"]).sum((1, 3)))
                np.testing.assert_array_equal(timeline["ordered"],
                                              (saved["routes"] == np.arange(0, 12, 2)).sum((1, 3)))
    if count != audit["addresses"]+audit["routes"]:
        raise ValueError("incomplete routing history")
    return json.dumps(dict(rows=data, steps=STEPS, pairs=ROUTES), separators=(",", ":"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C118 · How far can a fitted selector move?</title>
<style>
__CSS__
.Standard{color:var(--rust)}.Small{color:var(--green)}
aside{border-top:1px solid var(--line);margin-top:10px;padding-top:9px}
#spot{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0 0}
#spot canvas{width:44px;height:44px}
#status th,#status td{padding:9px 3px}
#lost,#safe{margin-top:7px}
#replayNow{font-weight:650}
#window{max-width:100%}
.paired{display:grid;grid-template-columns:1fr 1fr}
.paired article+article{border-left:1px solid var(--line)}
.summary{margin-top:6px}
.rateTable th,.rateTable td{padding:6px;font-size:14px}
.rateTable tr.active{background:#e0f0eb}
.rateTable button{min-height:28px;padding:2px 7px}
#matrix th{font-variant-numeric:tabular-nums}
@media(max-width:980px){.paired{display:block}.paired article+article{border:0;border-top:1px solid var(--line)}}
@media(max-width:610px){
 .rateTable th,.rateTable td,#status th,#status td{font-size:12px;padding:6px 3px}
 .rateTable button{font-size:12px}
}
</style></head>
<body><main>
<header>
<small>Column lab · C118 &nbsp; / &nbsp; 48 frozen steps, two learning rates</small>
<h1>How far can a fitted selector move?</h1>
<p>A visual selector already knows which corners the symbols name. After 48 updates to the new reader, let the selector learn too. Replay the same steps at the original rate and one tenth of it.</p>
</header>
<div class="controls">
<label>Start <select id="seed"><option>11601</option><option>11602</option><option>11701</option><option>11702</option></select></label>
<label>Measure <select id="metric"><option value="margin">Smallest address margin</option><option value="addresses">Single symbol errors</option><option value="ordered">Ordered route errors</option><option value="displacement">Selector movement</option></select></label>
<label>Show <select id="window"><option value="near">Release · 48–80</option><option value="full">Full run · 0–240</option></select></label>
<button id="reset">Reset</button></div>
<div class="surface chart">
<article>
<div class="inline"><h2 id="title">Address margin</h2><div class="legend"><b class="Standard">0.005</b><b class="Small">0.0005</b></div></div>
<svg id="plot" role="img" aria-label="Selector measurements by training update"></svg>
<input type="range" id="slider" min="48" max="80" value="55" aria-label="Training update">
<div class="inline"><span class="now" id="current"></span><div class="inline">
<button id="back" aria-label="Previous update">−</button><button id="forward" aria-label="Next update">+</button>
<button id="first">First loss at 0.005</button><button id="bottom">Lowest margin</button>
</div></div>
<p class="explain" id="caption"></p>
</article>
<article><h2>At this update</h2>
<table class="status" id="status"></table>
<div id="threshold" class="explain"></div>
<aside>
<small>One symbol, two decisions</small>
<div id="spot"><canvas width="16" height="16" aria-label="Held symbol"></canvas><strong id="wanted"></strong><span id="observed"></span></div>
<p id="location" class="explain"></p>
</aside></article>
</div>
<section>
<div class="inline"><h2>Continuity after release</h2><p class="muted">Select any start to see the first failure at 0.005.</p></div>
<div class="surface paired align">
<article><small>Rate 0.005 · Standard</small><div class="scroller"><table id="Standard" class="rateTable"></table></div></article>
<article><small>Rate 0.0005 · Small</small><div class="scroller"><table id="Small" class="rateTable"></table></div></article>
</div>
<p class="explain">A lost step means fewer than 99% correct single addresses or ordered requests on either board. Gaps are the lowest signed address margins across all 192 updates after release. Movement is the final Euclidean distance from the starting selector weights.</p>
</section>
<section>
<div class="inline"><h2>Answer accuracy</h2><label>Requests <select id="split"><option>withheld</option><option>practiced</option></select></label></div>
<div class="surface align"><article><div class="scroller"><table class="matrix" id="matrix"></table></div>
<p class="explain" id="detail"></p>
<p class="explain">The upper reader compares two signed messages. The table scores the complete task at nine checkpoints. The highlighted column follows the latest one at or before the selected step. Address errors can come and go between checkpoints.</p>
</article></div>
</section>
<p class="explain align">The upper learning rate stays at 0.005. Both schedules use the same previously examined starts, the same images and a fixed mapping. These runs cannot show whether the selector can learn changed symbol meanings.</p>
</main><script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {rows,steps,pairs}=JSON.parse(el("data").textContent);
const modes=["Standard","Small"],rates=["0.005","0.0005"],colors=["#b03c23","#086b58"];
const corners=["NW","NE","SW","SE"];
const scale={
 margin:"The intended corner score minus the highest other score, minimized over all symbol tiles. A negative gap means at least one symbol chose a wrong corner.",
 addresses:"Single-tile errors over 192 pictured symbols per step. Each pictured symbol must choose its intended corner.",
 ordered:"Ordered errors over 288 requests per step. Both symbols must reach their intended corners in order.",
 displacement:"Euclidean distance from the fitted weights. Both optimizers can move the selector starting at step 49."
};
for(const row of Object.values(rows)){
 row.tiles=atob(row.tiles);
 for(const mode of modes)for(const key of ["addresses","routes"])row[mode][key]=atob(row[mode][key]);
}
const sum=x=>x[0]+x[1],selected=()=>rows[el("seed").value],step=()=>Number(el("slider").value);
const showGap=x=>Math.abs(x)<.01&&x!==0?x.toExponential(1):x.toFixed(2);
const interval=()=>el("window").value==="near"?[48,80]:[0,240];
const table=(header,body)=>'<thead><tr>'+header.map(x=>'<th>'+x+'</th>').join("")+'</tr></thead><tbody>'+body+'</tbody>';
function graph(row,index,lo,hi){
 const metric=el("metric").value,plot=el("plot");
 const numbers=modes.map(mode=>row[mode].timeline[metric].slice(lo,hi+1).map(v=>{
  if(metric==="ordered")return 288-sum(v);
  if(metric==="addresses")return 192-sum(v);
  return v;
 }));
 const w=plot.clientWidth, max=Math.max(.001,...numbers.flat()), min=Math.min(0,...numbers.flat());
 const x=i=>52+(w-72)*(i-lo)/(hi-lo), y=z=>154-127*(z-min)/(max-min);
 const ticks=lo===48?[48,56,64,72,80]:[0,48,120,192,240];
 let svg=min<0?'<rect x="52" y="'+y(0)+'" width="'+(w-72)+'" height="'+(154-y(0))+'" fill="#f9e9de"/>':"";
 for(const tick of ticks)svg+='<text x="'+x(tick)+'" y="177" text-anchor="middle">'+tick+'</text>';
 const axis=new Set([min,max,0]);
 if(min===0&&max>2)axis.add(Math.floor(max/2));
 for(const value of axis){
  const label=Number.isInteger(value)?value:showGap(value);
  svg+='<path d="M52 '+y(value)+' H'+(w-20)+'" stroke="'+(value===0?"#637a83":"#ced9db")+'"/>';
  svg+='<text x="45" text-anchor="end" y="'+(y(value)+4)+'">'+label+'</text>';
 }
 svg+='<path d="M'+x(49)+' 22 V155" stroke="#516675" stroke-dasharray="3 3"/><text x="'+x(49)+'" y="17" text-anchor="middle">Release</text>';
 numbers.forEach((arr,i)=>{
  const path=arr.map((v,k)=>(k?"L":"M")+x(k+lo).toFixed(2)+" "+y(v).toFixed(2)).join("");
  svg+='<path d="'+path+'" fill="none" stroke="'+colors[i]+'" stroke-width="2.7" stroke-dasharray="'+(i?"":"8 3")+'"/>';
 });
 svg+='<path d="M'+x(index)+' 22 V155" stroke="#152c38"/>';
 numbers.forEach((arr,i)=>{svg+='<circle cx="'+x(index)+'" cy="'+y(arr[index-lo])+'" r="'+(5-i)+'" fill="'+colors[i]+'"/>';});
 plot.innerHTML=svg;
 el("title").textContent=el("metric").selectedOptions[0].textContent;
 el("caption").textContent=scale[metric];
}
function current(row,index){
 let errors=[];
 const body=modes.map((mode,k)=>{
  const data=row[mode].timeline,a=data.addresses[index],r=data.ordered[index];
  for(let i=0;i<2;i++)if(a[i]/96<.99||r[i]/144<.99)errors.push(rates[k]+" on "+(i?"B":"A"));
  return '<tr><th class="'+mode+'">'+rates[k]+'</th><td>'+sum(a)+'/192</td><td>'+sum(r)+'/288</td><td>'+showGap(data.margin[index])+'</td><td>'+data.displacement[index].toFixed(3)+'</td></tr>';
 }).join("");
 el("status").innerHTML=table(["Rate","Tiles","Routes","Gap","Move"],body);
 el("threshold").textContent=errors.length?"Below the 99% threshold at "+errors.join(", ")+".":"Both rates keep the 99% threshold on both boards here.";
 el("threshold").className=errors.length?"explain Standard":"explain Small";
 const offset=index*192;
 const found=[...Array(192).keys()].find(k=>modes.some(mode=>row[mode].addresses.charCodeAt(offset+k)!==row.symbols[k%4]));
 const k=found??0;
 el("wanted").textContent="Goal "+corners[row.symbols[k%4]];
 el("observed").innerHTML=modes.map((mode,i)=>'<b class="'+mode+'">'+rates[i]+' → '+corners[row[mode].addresses.charCodeAt(offset+k)]+'</b>').join(" &nbsp; ");
 el("location").textContent=(found===undefined?"All single symbols correct. Example":"First mistaken tile")+" from board "+(Math.floor(k/4)%2?"B":"A")+", scene "+(1+Math.floor(k/8))+".";
 const canvas=el("spot").querySelector("canvas"),ctx=canvas.getContext("2d"),im=ctx.createImageData(16,16);
 for(let i=0;i<256;i++){
  const v=row.tiles.charCodeAt(k*256+i);
  im.data.set([v,v,v,255],i*4);
 }
 ctx.putImageData(im,0,0);
}
function overview(){
 for(const mode of modes){
  const body=Object.entries(rows).map(([seed,record])=>{
   const stat=record[mode];
   return '<tr class="'+(seed===el("seed").value?"active":"")+'"><th><button data-id="'+seed+'">'+seed+'</button></th><td>'+stat.lost_after_release+'</td><td>'+showGap(Math.min(...stat.timeline.margin.slice(49)))+'</td><td>'+stat.displacement.toFixed(3)+'</td><td>'+stat.pre_errors.toLocaleString("en-US")+'</td></tr>';
  }).join("");
  el(mode).innerHTML=table(["Start","Lost steps","Gap","Move","Fit errors"],body);
 }
}
function outcomes(row,i){
 const column=steps.filter(v=>v<=i).at(-1),split=el("split").value;
 const body=modes.map((mode,k)=>'<tr><th class="'+mode+'">'+rates[k]+'</th>'+steps.map(t=>{
  const score=row[mode].steps[t][split];
  return '<td title="'+score.right+' of '+score.total+'" class="'+(column===t?"focus":"")+'">'+(score.right/score.total*100).toFixed(1)+'%</td>';
 }).join("")+'</tr>').join("");
 el("matrix").innerHTML=table(["Step",...steps],body);
 const panel=el("matrix").parentNode, current=el("matrix").querySelector("td.focus");
 panel.scrollLeft=Math.max(0,current.getBoundingClientRect().left-panel.getBoundingClientRect().left+panel.scrollLeft-panel.clientWidth*.60);
 el("detail").textContent="Both requested pairs reached the upper reader at step "+column+" on "+modes.map((mode,k)=>{
  const point=row[mode].steps[column][split];
  return point.eligible+" of "+point.tables+" tables at "+rates[k];
 }).join(" and ")+".";
}
function draw(){
 const row=selected(),[lo,hi]=interval();
 el("slider").min=lo;el("slider").max=hi;
 const i=step();
 el("current").textContent="Update "+i;
 el("forward").disabled=i===hi;el("back").disabled=i===lo;
 graph(row,i,lo,hi);current(row,i);overview();outcomes(row,i);
}
function move(i){
 const [lo,hi]=interval();
 if(i<lo||i>hi)el("window").value="full";
 const [first,last]=interval();el("slider").min=first;el("slider").max=last;
 el("slider").value=i;draw();
}
function first(){move(selected().Standard.first_loss)}
function reset(){
 el("metric").value="margin";el("window").value="near";el("split").value="withheld";el("seed").value=11601;
 first();
}
el("plot").onpointerdown=e=>{
 const box=el("plot").getBoundingClientRect(),[lo,hi]=interval();
 move(Math.min(hi,Math.max(lo,lo+Math.round((hi-lo)*(e.clientX-box.left-52)/(box.width-72)))));
};
document.querySelectorAll("select").forEach(item=>item.onchange=draw);
el("seed").onchange=first;
el("reset").onclick=reset;el("first").onclick=first;
el("bottom").onclick=()=>{
 const gaps=selected().Standard.timeline.margin;
 move(gaps.indexOf(Math.min(...gaps)));
};
el("slider").oninput=draw;el("back").onclick=()=>move(step()-1);el("forward").onclick=()=>move(step()+1);
document.addEventListener("click",e=>{
 if(!e.target.dataset.id)return;
 el("seed").value=e.target.dataset.id;first();
});
window.addEventListener("resize",draw);
reset();
</script></body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page = args.out/"comparison.html"
    page.write_text(HTML.replace("__CSS__", CSS).replace("__DATA__", export(args.out)))
    print(page)
