"""C120. A stand-alone viewer of the actual single-answer histories and possible maps."""
import argparse
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import pack, greyscale
from release_selector_view import HTML as BASE


CSS = BASE.split("<style>")[1].split("</style>")[0]


def export(out):
    result = json.loads((out/"summary.json").read_text())
    record = json.loads((out/"run_verified.json").read_text())
    traces = {}
    total = 0
    for seed in sorted({r["seed"] for r in result["rows"]}):
        folder = out/str(seed)
        subset = [r for r in result["rows"] if r["seed"] == seed]
        with np.load(folder/"visual.npz") as v, np.load(folder/"history.npz") as h:
            candidates = v["candidates"]
            np.testing.assert_array_equal(np.take_along_axis(
                np.broadcast_to(candidates, (len(subset), 192, 24)), h["active"][:, :-1, None], -1
            )[:, :, 0], h["prediction"])
            total += h["prediction"].size
            traces[seed] = dict(
                frames=greyscale(v["frames"]), tiles=greyscale(v["tiles"]),
                desired=v["desired"].tolist(), guesses=candidates.tolist(),
                labels=pack(h["labels"], "uint8"), active=pack(h["active"], "uint8"),
                live=pack(np.packbits(h["live"], axis=-1, bitorder="little"), "uint8"),
                summaries=[{key: row[key] for key in
                            ("identified", "detected", "false_changes", "untouched_states", "first48", "moved")}
                           for row in subset])
    if total != record["forecasts"]:
        raise RuntimeError("missing replay decisions")
    return json.dumps(dict(data=traces, keys=result["maps"], onsets=result["onsets"], names=result["arms"]),
                      separators=(",", ":"))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C120 · What can one answer reveal?</title>
<style>
__CSS__
.hero{display:flex;flex-wrap:wrap;gap:9px;margin:0 0 12px}
.hero button{font-size:14px}
.sides{display:grid;grid-template-columns:1fr 1fr}
.sides>article+article{border-left:1px solid var(--line)}
#stage{margin:8px 0 12px}
#stage>article{padding:12px 16px}
#stage .board{border-radius:8px;display:flex;align-items:center;gap:18px;margin-top:9px}
#stage canvas{width:134px;height:134px;border-radius:4px;display:block}
#stage .glyphs{display:flex;align-items:center;gap:6px;margin-bottom:7px}
#stage .glyphs canvas{width:42px;height:42px}
#stage h2{font-size:18px}
#stage p{font-size:14px}
#stage b{color:var(--ink)}
#stage b.incorrect{color:var(--rust)}
#stage b.good{color:var(--green)}
#diagnostic{padding:11px 16px;background:#edf5f1;border-radius:8px}
#diagnostic .big{font-size:19px;line-height:1.35;margin-bottom:4px}
#diagnostic .bad{color:var(--rust)}
#diagnostic .good{color:var(--green)}
#event{font-size:20px;font-weight:700}
#clock{padding:12px 16px}
#clock button{font-size:14px}
#clock .buttons{gap:6px}
#rail{height:126px;width:100%}
#time{width:100%;margin:6px 0 11px}
#eval{margin:8px 0 4px}
#reveal{width:18px;height:18px}
#table button{min-height:24px;padding:3px 5px;font-size:13px}
#table td,#table th{font-size:13px}
#table .chosen{background:#e4f0e9}
#cards{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}
.key{padding:9px 5px;border-radius:6px;text-align:center;font-size:14px;border:1px solid var(--line)}
.key span{display:block;font-size:13px}
.key.live{background:#ddf2e8;color:#075b50;border-color:#94c7b3}
.key.excluded{background:#fce9dd;color:#993820;border-color:#e9c3b1}
.key.out{color:var(--soft);background:#f3f4f4}
.key.active{outline:2px solid var(--ink);outline-offset:-2px}
#brief{font-size:14px}
#state{font-weight:660;color:var(--green)}
#keys h2{margin-bottom:6px}
#keys{margin-top:12px}
#cards{margin:12px 0 6px}
#end{margin-top:15px}
#clock svg text{font-size:12px}
@media(max-width:1020px){
 .sides{display:block}
 .sides>article+article{border:0;border-top:1px solid var(--line)}
 #stage .board{gap:10px}
 #stage canvas{width:108px;height:108px}
 #stage{display:grid}
 #cards{grid-template-columns:repeat(4,1fr)}
 #table td,#table th{font-size:15px}
}
@media(max-width:740px){
 #stage{display:block}
 #stage .board{gap:17px}
 #stage canvas{width:124px;height:124px}
 #cards{grid-template-columns:repeat(3,1fr)}
 #table td,#table th{font-size:12px;padding:5px 2px}
}
@media(max-width:490px){
 #stage canvas{width:94px;height:94px}
 #stage .glyphs canvas{width:29px;height:29px}
 #stage .board{gap:10px}
 #stage>article,#clock{padding:10px}
 #stage p{font-size:13px}
 #cards{grid-template-columns:repeat(2,1fr)}
 #table td,#table th{font-size:11px;padding:5px 2px}
 #table button{font-size:11px;padding:2px}
 .hero{gap:5px}
 .hero button,#clock button{font-size:13px;padding:4px 6px}
}
</style></head>
<body><main>
<header><small>Column lab · C120 &nbsp; / &nbsp; online visual selection</small>
<h1>What can one answer reveal?</h1>
<p>Two boards use the same four pictured symbols. Their meanings can change without warning. After each prediction, the selector gets a single answer. Watch which assignments still fit the evidence.</p>
</header>
<div class="controls">
<label>Start <select id="seed"></select></label>
<label>New destinations <select id="map"></select></label>
<label>Switch <select id="onset"></select></label>
<label>Method <select id="method"></select></label>
</div>
<div class="hero"><button id="late">Slowest identification</button><button id="damage">Early guess disrupts a symbol</button>
<button id="mistake">A missed consensus</button><button id="same">No change</button><button id="reset">Reset</button></div>
<div class="surface"><div id="clock">
<div class="inline"><span id="event"></span><label><input type="checkbox" id="reveal" checked> Reveal this answer</label></div>
<div class="inline" id="eval"><p id="brief"></p><p id="state"></p></div>
<svg id="rail" role="img" aria-label="Which maps and predictions were correct through the history"></svg>
<input type="range" min="1" max="192" value="1" id="time" aria-label="Observation">
<div class="inline buttons"><div class="inline"><button id="back" aria-label="Previous observation">−</button><button id="next" aria-label="Next observation">+</button></div>
<div class="inline"><button id="switch">Switch</button><button id="trigger">First contradiction</button><button id="lock">Unique map</button><button id="endStep">End</button></div></div>
<p class="explain">Dark green means the active map was correct before feedback. Pale green marks a correct answer with the wrong map. Rust marks a wrong answer. The dashed line shows the actual intervention for the viewer. Click a row to inspect a prediction.</p>
</div></div>
<div class="surface sides" id="stage"></div>
<div id="diagnostic"></div>
<section class="surface sides">
<article><h2>What each method did</h2>
<div class="scroller"><table id="table"></table></div>
<p class="explain">The first three methods test all 24 assignments. The table gives labels to a unique map, wrong answers in the first 48 trials after the switch, mistaken map changes and states with any lost unchanged symbol. A dash indicates no relevant cases.</p>
</article>
<article><h2 id="policy"></h2><p id="about"></p>
<p class="explain">On each board the two symbols request a pair of markers. The answer is A only or B only when just that board has different markers. Otherwise the answer is Equal. The learner sees no address labels or separate comparison results.</p></article>
</section>
<section class="surface" id="keys"><article>
<div class="inline"><h2>Possible destinations</h2><strong id="count"></strong></div>
<p class="explain">Read the four destinations in the order of the old symbols NW, NE, SW and SE. Each line below them is the forecast for this question. The outline marks the map used for the prediction. Green maps survive, rust maps are eliminated by this answer and grey maps were already ruled out.</p>
<div id="cards"></div><p class="explain" id="agency"></p></article></section>
<p id="end" class="explain">This replay uses four fixed streams and a single shared permutation. Different switch settings reuse every input pixel. The network weights stay frozen throughout. Only Timed gets the actual switch time.</p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id);
const {data,keys,onsets,names}=JSON.parse(el("data").textContent);
const corner=["NW","NE","SW","SE"],answers=["B only","Equal","A only"];
const summarize=k=>keys[k].map(d=>corner[d]).join(" ");
const changed=k=>keys[k].reduce((a,v,i)=>a+Number(i!==v),0);
const methods={
 Wait:"Keep the old assignment until an answer contradicts it. From that answer on, rule out every inconsistent map. Install the new map only when it is the sole survivor.",
 Timed:"Begin ruling out maps at the announced switch, even if the previous map still fits. Install only the unique survivor. Identity remains possible, including on no-change histories.",
 Eager:"After a contradiction, immediately try a survivor that preserves as many old meanings as possible. Keep that guess until it fails. Ties use a fixed order.",
 Fixed:"Keep the original meanings throughout. This baseline ignores feedback. Its row shows how often a change matters to the final answer."
};
for(const row of Object.values(data))for(const name of ["frames","tiles","labels","active","live"])row[name]=atob(row[name]);
function options(id,values){el(id).innerHTML=values.map(([i,s])=>'<option value="'+i+'">'+s+'</option>').join("")}
options("seed",Object.keys(data).map(x=>[x,x]));
options("onset",onsets.map((x,k)=>[k,x]));
options("method",names.map((x,k)=>[k,x]));
options("map",keys.map((_,k)=>[k,k?summarize(k)+" · "+changed(k)+" moved":"Unchanged"]).sort(([i],[j])=>changed(i)-changed(j)));
const val=id=>Number(el(id).value);
function story(seed=val("seed"),key=val("map"),date=val("onset"),arm=val("method")){
 const row=data[seed],scenario=key*3+date,index=scenario*4+arm,start=onsets[date]-1;
 const target=i=>i>=start?key:0;
 const active=(i,a=arm)=>row.active.charCodeAt((4*scenario+a)*193+i);
 const answer=i=>row.labels.charCodeAt(scenario*192+i);
 const alive=(i,k)=>Boolean(row.live.charCodeAt((index*193+i)*3+(k>>3)) & (1<<(k&7)));
 return {row,seed,key,date,arm,start,index,scenario,active,target,answer,alive,stats:row.summaries[index]};
}
const supported=(s,i)=>keys.map((_,j)=>j).filter(k=>s.alive(i,k));
function renderTimeline(s,i){
 const svg=el("rail"),w=svg.clientWidth,l=65,d=(w-l-9)/192,x=h=>l+d*h;
 let shape="";
 for(let a=0;a<4;a++){
  const y=6+a*25;
  shape+='<text x="0" y="'+(y+13)+'">'+names[a]+'</text>';
  for(let h=0;h<192;h++){
    const inUse=s.active(h,a),ok=s.row.guesses[h][inUse]===s.answer(h);
    const color=!el("reveal").checked&&h>=i?"#e0e6e4":!ok?"#b03c23":inUse===s.target(h)?"#086b58":"#9cc8ae";
    shape+='<rect x="'+x(h)+'" y="'+y+'" width="'+(d+.15)+'" height="18" fill="'+color+'"/>';
  }
 }
 if(s.key)shape+='<path d="M'+x(s.start)+' 0 V104" stroke="#161d44" stroke-width="2" stroke-dasharray="3 3"/>';
 shape+='<rect x="'+x(i)+'" y="'+(6+25*s.arm)+'" width="'+Math.max(2,d)+'" height="18" stroke="#ffcb70" stroke-width="3" fill="none"/>';
 shape+='<path d="M'+x(i+.5)+' 0 V104" stroke="#102d37" stroke-width="1.5"/>';
 for(const tick of [1,48,96,144,192])shape+='<text x="'+x(tick-.5)+'" y="119" text-anchor="'+(tick===192?"end":"middle")+'">'+tick+'</text>';
 svg.innerHTML=shape;
}
function image(canvas,packed,offset){
 const w=canvas.width,ctx=canvas.getContext("2d"),im=ctx.createImageData(w,w);
 for(let i=0;i<w*w;i++){
  const v=packed.charCodeAt(offset*w*w+i);
  im.data.set([v,v,v,255],4*i);
 }
 ctx.putImageData(im,0,0);
}
function boards(s,i){
 const active=s.active(i),target=s.target(i);
 const pair=(old,map)=>old.map(k=>corner[keys[map][k]]).join(" → ");
 el("stage").innerHTML=["A","B"].map((label,b)=>{
  const old=s.row.desired[i][b],right=pair(old,active)===pair(old,target);
  return '<article><h2>Board '+label+'</h2><div class="board"><canvas width="40" height="40" aria-label="Marker board '+label+'"></canvas><div>'+
    '<div class="glyphs"><canvas width="16" height="16" aria-label="First symbol"></canvas><canvas width="16" height="16" aria-label="Second symbol"></canvas></div>'+
    '<p>Old &nbsp; '+pair(old,0)+'</p><p>Needed &nbsp; <b>'+pair(old,target)+'</b></p><p>Read &nbsp; <b class="'+(right?"good":"incorrect")+'">'+pair(old,active)+'</b></p></div></div></article>';
 }).join("");
 el("stage").querySelectorAll("article").forEach((a,b)=>{
  const nodes=a.querySelectorAll("canvas");
  image(nodes[0],s.row.frames,2*i+b);
  for(let p=0;p<2;p++)image(nodes[p+1],s.row.tiles,4*i+2*b+p);
 });
}
function explain(s,i,show){
 const active=s.active(i),chosen=s.row.guesses[i][active],label=s.answer(i);
 const possible=supported(s,i),options=new Set(possible.map(k=>s.row.guesses[i][k]));
 const after=s.active(i+1),actual=s.target(i);
 let why="This prediction is recorded before feedback.";
 if(show){
  if(s.arm===3)why="The fixed reader always uses the original map.";
  else if(s.stats.detected && s.start+s.stats.detected-1===i)why="The old map fails for the first time. The earlier answers were all consistent with an unchanged world.";
  else if(chosen!==label && options.size===1)why="Every surviving key predicted the same correct answer. Keeping the old map cost an avoidable mistake.";
  else if(chosen!==label && !options.has(chosen))why="The survivors disagreed, but none predicted the emitted answer.";
  else if(chosen!==label)why="At least one plausible map predicted this wrong answer. The earlier evidence still left several answers possible.";
  else if(active!==actual)why="The answer was correct even though some symbol meanings were wrong.";
  else why="This map and its answer were correct.";
  if(after!==active)why+=" The new selection applies from the next observation.";
 }
 const forecast='<b>'+answers[chosen]+'</b>';
 const response=show?' &nbsp; Feedback <b class="'+(chosen===label?'good':'bad')+'">'+answers[label]+'</b>':'';
 el("diagnostic").innerHTML='<div class="big">Predicted '+forecast+response+'</div><p>'+why+'</p>';
}
function score(s){
 el("table").innerHTML='<thead><tr><th>Method</th><th>Unique</th><th>Errors</th><th>Bad keys</th><th>Losses</th></tr></thead><tbody>'+names.map((name,a)=>{
  const r=s.row.summaries[4*s.scenario+a];
  const lock=s.key&&r.identified?r.identified:"–";
  return '<tr class="'+(a===s.arm?"chosen":"")+'"><th><button data-arm="'+a+'">'+name+'</button></th><td>'+lock+'</td><td>'+r.first48.errors+'</td><td>'+r.false_changes+'</td><td>'+(r.moved===4?"–":r.untouched_states)+'</td></tr>';
 }).join("")+'</tbody>';
 el("policy").textContent=names[s.arm];
 el("about").textContent=methods[names[s.arm]];
}
function candidates(s,i,show){
 const first=supported(s,i), last=supported(s,i+Number(show));
 el("count").textContent=s.arm===3?"No elimination":first.length+" before"+(show?" · "+last.length+" after":"");
 el("cards").innerHTML=keys.map((_,k)=>{
  const tone=s.arm===3?"out":last.includes(k)?"live":first.includes(k)?"excluded":"out";
  return '<div data-key="'+k+'" class="key '+tone+(s.active(i)===k?" active":"")+'">'+summarize(k)+'<span>'+answers[s.row.guesses[i][k]]+'</span></div>';
 }).join("");
 const next=show?" Next map "+summarize(s.active(i+1))+".":"";
 el("agency").textContent="Current map "+summarize(s.active(i))+"."+next+" The viewer shows needed addresses and the true switch for inspection. The hidden selector gets only the final answer after predicting.";
}
function draw(){
 const s=story(),i=val("time")-1,show=el("reveal").checked;
 el("event").textContent=names[s.arm]+" · observation "+(i+1)+" of 192";
 el("brief").textContent=!s.key?"No change in this history.":(i<s.start?"Before the change.":"Question "+(i-s.start+1)+" since the change.");
 el("state").textContent="True destinations now · "+summarize(s.target(i));
 el("trigger").disabled=!s.stats.detected;el("lock").disabled=!s.stats.identified||!s.key;
 el("back").disabled=i===0;el("next").disabled=i===191;
 el("switch").textContent=s.key?"Switch":"Nominal reset";
 renderTimeline(s,i);boards(s,i);explain(s,i,show);score(s);candidates(s,i,show);
}
function setStep(i){el("time").value=Math.min(192,Math.max(1,i+1));draw()}
function select(s,i){
 for(const [id,x] of Object.entries({seed:s.seed,map:s.key,onset:s.date,method:s.arm}))el(id).value=x;
 el("reveal").checked=true;
 setStep(i);
}
function reset(){const s=story(11601,6,0,0);select(s,s.start+s.stats.detected-1)}
function example(kind){
 let found=null;
 for(const seed of Object.keys(data))for(let key=1;key<24;key++)for(let date=0;date<3;date++){
  const s=story(seed,key,date,kind==="damage"?2:0),r=s.stats;
  if(kind==="late"){
   if(!found||r.identified>found.stats.identified)found=s;
   continue;
  }
  for(let i=s.start;i<s.start+r.identified;i++){
   const y=s.answer(i),pick=s.active(i);
   if(kind==="damage"&&keys[s.key].some((v,k)=>v===k&&keys[pick][k]!==k)){select(s,i);return}
   if(kind==="mistake"&&s.row.guesses[i][pick]!==y&&supported(s,i).every(k=>s.row.guesses[i][k]===y)){select(s,i);return}
  }
 }
 if(found)select(found,found.start+found.stats.identified-1);
}
el("reset").onclick=reset;
el("same").onclick=()=>{el("map").value=0;draw()};
for(const id of ["late","damage","mistake"])el(id).onclick=()=>example(id);
for(const id of ["seed","map","method","reveal"])el(id).onchange=draw;
el("onset").onchange=()=>setStep(story().start);
el("back").onclick=()=>setStep(val("time")-2);
el("next").onclick=()=>setStep(val("time"));
el("trigger").onclick=()=>{const s=story();setStep(s.start+s.stats.detected-1)};
el("lock").onclick=()=>{const s=story();setStep(s.start+s.stats.identified-1)};
el("switch").onclick=()=>setStep(story().start);
el("endStep").onclick=()=>setStep(191);
el("time").oninput=draw;
el("table").onclick=e=>{if(e.target.dataset.arm!==undefined){el("method").value=e.target.dataset.arm;draw()}};
el("rail").onpointerdown=e=>{
 const box=el("rail").getBoundingClientRect();
 el("method").value=Math.max(0,Math.min(3,Math.floor((e.clientY-box.top-3)/25)));
 setStep(Math.floor(192*(e.clientX-box.left-65)/(box.width-74)));
};
window.addEventListener("resize",draw);reset();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page = args.out/"comparison.html"
    page.write_text(PAGE.replace("__CSS__", CSS).replace("__DATA__", export(args.out)))
    print(page)
