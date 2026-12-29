"""C119. Replay address acquisition, retention and elimination of alternative keys."""
import argparse
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import greyscale, pack
from check_cue_endpoints import DESTINATION, ROUTES
from check_selector_swap import ARMS, ORIGINS, STEPS, exchange
from release_selector_view import HTML as BASE

CSS = BASE.split("<style>")[1].split("</style>")[0]


def export(out):
    data = json.loads((out/"summary.json").read_text())["results"]
    audit = json.loads((out/"run_verified.json").read_text())
    total = 0
    for seed, key in ORIGINS.items():
        dest = out/str(seed)
        row = data[str(seed)]
        row["old"] = DESTINATION[key-200]
        row["new"] = [exchange[x] for x in row["old"]]
        rows = []
        for side in "AB":
            with np.load(dest/f"held_{side}.npz") as source:
                rows.append(source["tiles"])
        row["tiles"] = greyscale(np.stack(rows, 1))
        with np.load(dest/"Rekey_diagnostic.npz") as votes:
            row["maps"] = votes["candidates"].tolist()
            counts = votes["errors"].cumsum(axis=0)
            row["costs"] = np.vstack([np.zeros((1, 24), dtype=int), counts]).tolist()
            row["questions"] = votes["before"][:24, 1:3].tolist()
            row["selected"] = votes["choice"][:25].tolist()
        for mode in (*ARMS, "Rekey"):
            with np.load(dest/f"{mode}_routes.npz") as saved:
                for field in ("addresses", "routes"):
                    total += saved[field].size
                    row[mode][field] = pack(saved[field], "uint8")
                hit = saved["addresses"][..., np.argsort(row["new"])] == np.arange(4)
                np.testing.assert_array_equal(hit.sum(1), row[mode]["symbols"])
                ordered = saved["routes"] == np.arange(0, 12, 2)
                np.testing.assert_array_equal(ordered.sum(1), row[mode]["ordered"])
    if total != audit["addresses"]+audit["routes"]:
        raise ValueError("incomplete visual history")
    return json.dumps(dict(rows=data, steps=STEPS, pairs=ROUTES, arms=[*ARMS, "Rekey"]), separators=(",", ":"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C119 · Two symbols trade places</title>
<style>
__CSS__
.paired{display:grid;grid-template-columns:1fr 1fr}
.paired article+article{border-left:1px solid var(--line)}
#tiles th,#tiles td{padding:5px}
#tiles canvas{width:42px;height:42px}
#tiles .past{color:var(--soft)}
#tiles .changed{color:var(--rust);font-weight:700}
.trace{width:100%;height:178px}
#preview{margin-top:10px}
#preview article{padding:11px 17px}
#timelineRow{padding:6px 18px 16px;border-top:1px solid var(--line)}
#clock{font-weight:720}
#alternatives{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;margin-top:9px}
#alternatives div{padding:6px 4px;text-align:center;border:1px solid var(--line);border-radius:5px;color:var(--soft);font-size:13px}
#alternatives .possible{color:var(--green);background:#ddf2e8;border-color:#9aceb4;font-weight:700}
#alternatives .chosen{outline:2px solid var(--green);outline-offset:-2px}
#alternatives span{display:block;font-size:12px}
#vote{width:100%;margin:12px 0}
#keyDetail{margin:5px 0}
#headline{font:normal 32px/1.15 Georgia,serif;letter-spacing:-.02em;margin:7px 0;color:var(--green)}
#score article{padding:14px 17px}
#score .scroller{margin-bottom:7px}
#summary .active{background:#e0efe8}
#summary button{min-height:28px;padding:2px 6px;font-size:14px}
#summary{margin:8px 0}
.yes{color:var(--green);font-weight:670}
.no{color:var(--rust);font-weight:670}
@media(max-width:1020px){
 .paired{display:block}
 .paired article+article{border:0;border-top:1px solid var(--line)}
}
@media(max-width:660px){
 #tiles th,#tiles td{padding:5px 4px}
 #alternatives{grid-template-columns:repeat(3,1fr)}
 .trace{height:150px}
 #preview article,#score article{padding:11px}
 #timelineRow{padding:6px 11px 12px}
 #summary td,#summary th{font-size:12px;padding:7px 3px}
 #summary button{font-size:12px}
}
@media(max-width:360px){
 #alternatives{grid-template-columns:repeat(2,1fr)}
}
</style></head>
<body><main>
<header>
<small>Column lab · C119 &nbsp; / &nbsp; a change of visual meaning</small>
<h1>Two symbols trade places</h1>
<p>The symbols for the top corners switch meanings on both boards. Can a selector learn the new addresses without forgetting the bottom pair? Each question gives feedback only on the final comparison between the boards.</p>
</header>
<div class="controls">
<label>Start <select id="seed"><option>11601</option><option>11602</option><option>11701</option><option>11702</option></select></label>
<label>Method <select id="arm"></select></label>
<label>Show <select id="range"><option value="480">All 480 updates</option><option value="192">First 192</option><option value="24">First 24</option></select></label>
<label>Board <select id="role"><option>A</option><option>B</option></select></label>
<label>Scene <select id="scene"></select></label>
<button id="reset">Reset</button>
</div>
<div class="surface paired">
<article><h2>Which corner did the symbol reach?</h2>
<div class="scroller"><table id="tiles"></table></div>
<p class="explain" id="method"></p>
</article>
<article><h2>Two separate tests</h2>
<div class="scroller"><table id="summary"></table></div>
<div class="inline"><label>Budget <select id="budget"><option>192</option><option>480</option></select></label></div>
<p class="explain">Acquisition requires passing the full task and keeping changed addresses and ordered choices at or above 99% for the last 24 steps. A bottom loss counts a state with any wrong bottom address or bottom request. Protection requires zero such states from the switch through the budget.</p>
</article>
</div>
<div class="surface" id="preview">
<div class="paired">
<article><h2>Changed addresses</h2>
<svg class="trace" id="changed" role="img" aria-label="Changed corner hits over practice"></svg>
<p class="explain" id="changedInfo"></p></article>
<article><h2>Untouched addresses</h2>
<svg class="trace" id="untouched" role="img" aria-label="Untouched corner hits over practice"></svg>
<p class="explain" id="untouchedInfo"></p></article>
</div>
<div id="timelineRow">
<input type="range" min="0" max="480" value="192" id="slider" aria-label="Post-change update">
<div class="inline"><span id="clock"></span>
<div class="inline"><button id="back" aria-label="Previous">−</button><button id="forward" aria-label="Next">+</button><button id="initial">Switch</button><button id="one">First update</button><button id="late">Late test</button></div></div>
<p class="explain" id="current"></p>
</div></div>
<section><div class="inline"><h2>How much does final feedback tell us?</h2><label>Questions observed <output id="voteN"></output></label></div>
<div class="surface paired align"><article>
<small>Rekey · all 24 permutations</small>
<div id="headline"></div>
<input id="vote" type="range" min="0" max="24" value="1" aria-label="First-round questions observed">
<p id="keyDetail"></p>
<p class="explain">Every question uses all 256 assignments of the eight markers. Rekey tries each permutation on the frozen reader. It keeps the old key until only one has zero errors, then uses that key for future questions.</p>
<p class="explain">Each practice question compares two pairs of markers that share one corner across the boards. With a reliable reader, the complete table of answers reveals which markers mattered. The shared symbol identifies that corner. The other two symbols in the question and the unused one follow by elimination.</p>
</article><article>
<p class="explain">Each candidate lists where the old NW, NE, SW and SE symbols now lead. Green indicates zero errors. The outline marks the selected key.</p>
<div id="alternatives"></div>
</article></div></section>
<section>
<div class="inline"><h2>Complete answer accuracy</h2>
<label>Requests <select id="split"><option>withheld</option><option>practiced</option></select></label></div>
<div class="surface" id="score"><article>
<div class="scroller"><table id="matrix" class="matrix"></table></div>
<p class="explain" id="detail"></p>
<p class="explain">Only nine checkpoints include full upper answers. The highlight uses the latest one at or before the slider. A top request with the order reversed can still give the correct comparison.</p>
</article></div></section>
<p class="explain align">The same four previously studied starts share two trained visual systems. This test covers one known change point and a single permutation of symbol meanings.</p>
</main><script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {rows,steps,pairs,arms}=JSON.parse(el("data").textContent);
const corners=["NW","NE","SW","SE"];
const labels=pairs.map(pair=>pair.map(k=>corners[k]).join("→"));
const methods={
 Frozen:"The selector stays fixed. The upper reader keeps learning from the two signed messages.",
 Standard:"The fitted selector and the upper reader both learn at 0.005.",
 Small:"The fitted selector learns at 0.0005, one tenth of the upper reader’s rate.",
 Restart:"The selector returns to its original untrained weights at the switch. It learns at 0.005 alongside the trained upper reader.",
 Rekey:"Both learned readers stay fixed. Test every permutation of the four selector outputs using complete answer tables."
};
const options=list=>list.map(x=>'<option>'+x+'</option>').join("");
el("arm").innerHTML=options(arms);el("scene").innerHTML=options(Array.from({length:24},(_,k)=>k+1));
for(const row of Object.values(rows)){
 row.tiles=atob(row.tiles);
 for(const arm of arms)for(const k of ["routes","addresses"])row[arm][k]=atob(row[arm][k]);
}
const current=()=>rows[el("seed").value],now=()=>Number(el("slider").value),selected=()=>current()[el("arm").value];
const table=(header,body)=>'<thead><tr>'+header.map(x=>'<th>'+x+'</th>').join("")+'</tr></thead><tbody>'+body+'</tbody>';
const total=arr=>arr.flat().reduce((a,b)=>a+b,0);
const yn=x=>'<td class="'+(x?"yes":"no")+'">'+(x?"Yes":"No")+'</td>';
function symbols(row,arm,i){
 const role=el("role").value==="A"?0:1,z=(Number(el("scene").value)-1)*2+role;
 const order=Array.from({length:4},(_,k)=>row.old.indexOf(k));
 const body=order.map(k=>{
  const predicted=arm.addresses.charCodeAt((i*48+z)*4+k);
  return '<tr><th><canvas width="16" height="16" aria-label="Original '+corners[row.old[k]]+' symbol"></canvas></th>'+
   '<td class="past">'+corners[row.old[k]]+'</td><td class="'+(row.old[k]===row.new[k]?"":"changed")+'">'+corners[row.new[k]]+'</td>'+
   '<td class="'+(predicted===row.new[k]?"correct":"error")+'">'+corners[predicted]+'</td></tr>';
 }).join("");
 el("tiles").innerHTML=table(["Tile","Old","New","Selected"],body);
 el("tiles").querySelectorAll("canvas").forEach((canvas,k)=>{
  const ctx=canvas.getContext("2d"),im=ctx.createImageData(16,16);
  const start=(z*4+order[k])*256;
  for(let j=0;j<256;j++){const v=row.tiles.charCodeAt(start+j);im.data.set([v,v,v,255],4*j)}
  ctx.putImageData(im,0,0);
 });
 el("method").textContent=methods[el("arm").value];
}
function summary(row){
 const budget=el("budget").value;
 const body=arms.map(k=>{
  const s=row[k][budget];
  return '<tr class="'+(el("arm").value===k?"active":"")+'"><th><button data-method="'+k+'">'+k+'</button></th>'+
   yn(s.acquired)+yn(s.protected)+'<td>'+s.affected_states+'</td></tr>';
 }).join("");
 el("summary").innerHTML=table(["Method","Acquired","Protected","Bottom losses"],body);
}
function graph(id,arm,step,limit,part){
 const svg=el(id),w=svg.clientWidth,h=svg.clientHeight,series=arm.symbols.slice(0,limit+1).map(a=>total(a.map(b=>b.slice(part,part+2))));
 const x=i=>38+i*(w-57)/limit,y=v=>h-25-v*(h-45)/96;
 const color=part?"#395e92":"#086b58";
 let content="";
 for(const tick of [0,48,96])content+='<path d="M38 '+y(tick)+' H'+(w-19)+'" stroke="#cad9d5"/><text x="30" y="'+(y(tick)+4)+'" text-anchor="end">'+tick+'</text>';
 for(const tick of [0,limit/4,limit/2,limit*3/4,limit])content+='<text x="'+x(tick)+'" y="'+(h-5)+'" text-anchor="middle">'+tick+'</text>';
 const path=series.map((v,k)=>(k?"L":"M")+x(k).toFixed(2)+" "+y(v).toFixed(2)).join("");
 content+='<path d="'+path+'" fill="none" stroke="'+color+'" stroke-width="2.4"/>';
 content+='<path d="M'+x(step)+' 12 V'+(h-25)+'" stroke="#102d37"/><circle cx="'+x(step)+'" cy="'+y(series[step])+'" r="4.5" fill="'+color+'"/>';
 svg.innerHTML=content;
 el(id+"Info").textContent=series[step]+"/96 correct at step "+step+". Worst in this window "+Math.min(...series)+"/96.";
}
function vote(){
 const row=current(), count=Number(el("vote").value), scores=row.costs[count], chosen=row.selected[count];
 const number=scores.filter(v=>v===0).length;
 el("voteN").textContent=count;
 el("headline").textContent=number+(number===1?" key fits":" keys fit")+" the feedback";
 const question=count?row.questions[count-1]:null;
 const stem=count?"Question "+count+" asked A for "+labels[question[0]*2]+" and B for "+labels[question[1]*2]+".":"No answers seen yet.";
 el("keyDetail").textContent=stem+" The selected key is "+row.maps[chosen].map(k=>corners[k]).join(", ")+".";
 el("alternatives").innerHTML=row.maps.map((dest,i)=>{
  const cls=(scores[i]?"":"possible")+(i===chosen?" chosen":"");
  return '<div class="'+cls+'">'+dest.map(k=>corners[k]).join(" ")+'<span>'+scores[i].toLocaleString("en-US")+' errors</span></div>';
 }).join("");
}
function accuracy(row,index){
 const currentStep=steps.filter(s=>s<=index).at(-1), split=el("split").value;
 const cell=(name,k)=>{
  const s=row[name].steps[k][split];
  return '<td class="'+(currentStep===k?"focus":"")+'" title="'+s.right+' / '+s.total+'">'+(s.right*100/s.total).toFixed(1)+'%</td>';
 };
 const narrow=window.innerWidth<=600;
 const columns=narrow?arms:steps, lines=narrow?steps:arms;
 const body=lines.map(r=>'<tr><th>'+r+'</th>'+columns.map(c=>narrow?cell(c,r):cell(r,c)).join("")+'</tr>').join("");
 el("matrix").innerHTML=table(["Step",...columns],body);
 const panel=el("matrix").parentNode,target=el("matrix").querySelector("td.focus");
 panel.scrollLeft=Math.max(0,target.getBoundingClientRect().left-panel.getBoundingClientRect().left+panel.scrollLeft-panel.clientWidth*.6);
 const focus=selected().steps[currentStep][split];
 el("detail").textContent=el("arm").value+" at step "+currentStep+" read both intended pairs on "+focus.eligible+" of "+focus.tables+" tables. "+
  (focus.eligible?"It answered "+focus.eligible_right.toLocaleString("en-US")+" of "+(focus.eligible*256).toLocaleString("en-US")+" eligible cases correctly.":"No table had both operands.");
}
function draw(){
 const row=current(),arm=selected(),limit=Number(el("range").value);
 el("slider").max=limit;
 const step=now();
 el("clock").textContent=el("arm").value+" · update "+step;
 el("back").disabled=step===0;el("forward").disabled=step===limit;
 graph("changed",arm,step,limit,0);graph("untouched",arm,step,limit,2);
 symbols(row,arm,step);summary(row);vote();accuracy(row,step);
 const top=arm.unordered[step][0][0]+arm.unordered[step][1][0]-arm.ordered[step][0][0]-arm.ordered[step][1][0];
 el("current").textContent=total(arm.ordered[step])+"/288 ordered choices correct. "+top+" top requests read in reverse order. "+(288-total(arm.unordered[step]))+" requests missed a required marker.";
}
function move(i){
 if(i>Number(el("range").value)){el("range").value=480;el("slider").max=480}
 el("slider").value=i;draw();
}
function reset(){
 for(const [key,value] of Object.entries({seed:11601,arm:"Small",range:480,scene:1,role:"A",budget:192,vote:1,split:"withheld"}))el(key).value=value;
 move(192);
}
el("slider").oninput=draw;el("vote").oninput=vote;
el("initial").onclick=()=>move(0);el("one").onclick=()=>move(1);
el("late").onclick=()=>{el("budget").value=480;move(480)};
el("reset").onclick=reset;el("back").onclick=()=>move(now()-1);el("forward").onclick=()=>move(now()+1);
document.querySelectorAll("select").forEach(entry=>entry.onchange=draw);
el("budget").onchange=()=>move(Number(el("budget").value));
document.addEventListener("click",event=>{
 if(event.target.dataset.method){el("arm").value=event.target.dataset.method;draw()}
});
document.querySelectorAll(".trace").forEach(svg=>svg.onpointerdown=event=>{
 const box=svg.getBoundingClientRect(),limit=Number(el("range").value);
 move(Math.max(0,Math.min(limit,Math.round((event.clientX-box.left-38)*limit/(box.width-57)))));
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
