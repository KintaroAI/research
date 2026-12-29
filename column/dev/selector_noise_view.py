"""C121. Replay the two boards, shared feedback corruption and three decisions offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import greyscale, pack
from selector_online_view import CSS


def export(out):
    result = json.loads((out/"summary.json").read_text())
    audit = json.loads((out/"run_verified.json").read_text())
    traces = {}
    total = 0
    if result["arms"] != ["Wait", "Retry", "Soft"]:
        raise ValueError("unrecognized policies")
    order = [(j, k, d) for j in range(-1, 4) for k in range(24)
             for d in (result["onsets"] if k else [0])]
    for seed in sorted({r["seed"] for r in result["rows"]}):
        folder = out/str(seed)
        data = {}
        streams = {}
        labels = np.load(folder/"feedback.npy")
        with np.load(folder/"visual.npz") as v:
            forecasts = v["candidates"]
            data.update(frames=greyscale(v["frames"]), tiles=greyscale(v["tiles"]),
                        desired=v["desired"].tolist(), guesses=forecasts.tolist(), labels=pack(labels, "uint8"))
        for a in result["arms"]:
            subset = [r for r in result["rows"] if r["seed"] == seed and r["arm"] == a]
            if [(r["draw"], r["key"], r["onset"]) for r in subset] != order:
                raise ValueError("history order changed")
            with np.load(folder/(a+".npz")) as bank:
                active, prob, prediction = bank["active"], bank["evidence"], bank["prediction"]
                np.testing.assert_array_equal(forecasts[np.arange(192), active[:, :-1]], prediction)
                np.testing.assert_array_equal((prediction != labels[:, 0]).sum(1), [r["total_errors"] for r in subset])
                total += prediction.size
                row = dict(active=pack(active, "uint8"),
                           summaries=[{k: r[k] for k in ("installed", "errors48", "total_errors",
                                                       "untouched_states", "first_empty", "empties")} for r in subset])
                if a == "Soft":
                    # Round to basis points only for display. The full precision choices are in active.
                    key = np.asarray([r["key"] for r in subset])
                    target = prob[np.arange(len(order)), :, key]
                    curves = np.stack([prob[:, :, 0], target, prob.max(-1)], -1)
                    row.update(mass=pack(np.rint(10000*curves), "<u2"), best=pack(prob.argmax(-1), "uint8"))
                else:
                    row.update(remaining=pack(prob.sum(-1), "uint8"), reset=pack(bank["empty"], "uint8"))
                streams[a] = row
        traces[seed] = dict(data, streams=streams)
    if total != audit["forecasts"]:
        raise ValueError("incomplete forecasts")
    return json.dumps(dict(data=traces, keys=result["maps"], onsets=result["onsets"], names=result["arms"]),
                      separators=(",", ":"))


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C121 · When the feedback is wrong</title>
<style>
__CSS__
#examples,.tools{display:flex;flex-wrap:wrap;gap:7px;font-size:14px}
#examples{margin-bottom:13px}
#examples button{background:#f9f9f5}
#examples button:first-child{background:var(--ink);color:white}
#rail{height:183px}
#time{width:100%;margin:7px 0}
#event{font-size:18px;font-weight:680}
#label{font-size:17px}
#label b{color:var(--green)}
#label b.bad{color:var(--rust)}
#timebox{padding:12px 16px}
#timebox .inline{margin-bottom:5px}
#status{background:#e1ede8;padding:12px 16px;border-radius:10px;margin:10px 0}
#status.bad{background:#fbe6d8}
#status b{font-weight:670}
#status p{font-size:14px}
.boards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.board{display:flex;align-items:center;gap:14px}
.board canvas{width:134px;height:134px;border-radius:4px}
.glyphs{display:flex;align-items:center;gap:6px;margin:5px 0}
.glyphs canvas{width:36px;height:36px}
.board p{font-size:14px}
#score,#read{margin-top:10px}
#score{display:grid;grid-template-columns:1fr 1fr}
#score article+article{border-left:1px solid var(--line)}
table{margin-top:8px}
tr.focus{background:#e1ede8}
td.good{color:var(--green);font-weight:680}
td.bad{color:var(--rust);font-weight:680}
.keyline{font-weight:680}
#rail text{font-size:12px}
#read{color:var(--soft);font-size:14px}
#details{margin-top:7px}
#details p{font-size:15px;margin:6px 0}
#details span{font-weight:660;color:var(--ink)}
@media(max-width:1080px){
 #score{display:block}
 #score article+article{border-left:0;border-top:1px solid var(--line)}
 .board canvas{width:116px;height:116px}
 .glyphs canvas{width:35px;height:35px}
}
@media(max-width:760px){
 .boards{grid-template-columns:1fr}
 .board canvas{width:124px;height:124px}
 .glyphs canvas{width:35px;height:35px}
}
@media(max-width:530px){
 #timebox{padding:10px}
 .board{gap:10px}
 .board canvas{width:94px;height:94px}
 .glyphs canvas{width:30px;height:30px}
 .board p{font-size:13px}
 #label{font-size:15px}
 #examples,.tools{font-size:13px;gap:5px}
 #examples button,.tools button{padding:4px 7px}
 #score td,#score th{font-size:clamp(10px,2.8vw,13px);padding:6px 2px}
 #score h2{font-size:18px}
 #score .wide{display:none}
}
@media(max-width:365px){
 .board canvas{width:82px;height:82px}
 .glyphs canvas{width:28px;height:28px}
 .board p{font-size:12px}
 #score td,#score th{font-size:10px}
}
</style></head>
<body><main>
<header><small>Column lab · C121 &nbsp; / &nbsp; noisy feedback</small>
<h1>When the feedback is wrong</h1>
<p>The same two boards can have different answers if the pictured symbols change meaning. Three selectors try to detect a hidden change. Each predicts first and then receives a single answer that may be wrong.</p>
</header>
<div class="controls">
<label>Start <select id="seed"></select></label><label>New destinations <select id="map"></select></label>
<label>Switch <select id="onset"></select></label><label>Feedback <select id="noise"></select></label>
</div>
<div id="examples"><button id="wrong">Soft picks a wrong map</button><button id="slow">Slowest recovery</button>
<button id="same">A false alarm</button><button id="clean">Same images, clean labels</button></div>
<div class="surface"><article id="timebox">
<div class="inline"><div id="event"></div><div id="label"></div></div>
<svg id="rail" role="img" aria-label="Forecasts, corrupted feedback and posterior probability across the stream"></svg>
<input id="time" type="range" min="1" max="192" value="1" aria-label="Question number">
<div class="inline"><div class="tools"><button id="back" aria-label="Previous question">−</button><button id="next" aria-label="Next question">+</button>
<button id="switch">Switch</button><button id="end">End</button></div>
<div class="tools"><button id="corrupt">Next wrong label</button><button id="empty">Wait runs out</button><button id="settle">Soft settles</button></div></div>
<p class="explain">Dark green marks a correct map at prediction time. Pale green marks the right answer with the wrong map. Rust marks a wrong answer. Dots show corrupted labels. The dashed line marks the hidden switch. The lines below show Soft’s probability after each answer for the <b style="color:#395e92">original</b> and <b style="color:#08705a" id="new">new</b> maps. Click the chart to move.</p>
</article></div>
<div id="status"></div>
<div class="boards" id="boards"></div>
<section class="surface" id="score">
<article><h2>Before and after this answer</h2>
<table id="now"></table>
<p class="explain">Read destinations in the order of the original symbols NW, NE, SW and SE. The new choice takes effect on the next question. Only the evaluator knows the true answer, the hidden switch and which labels were corrupted.</p></article>
<article><h2>Across this history</h2>
<table id="history"></table>
<p class="explain">Stable counts labels from the switch through lasting recovery. Errors count all wrong predictions. Losses count states after the switch with any unaffected symbol misread, including the initial state at the boundary. Empty counts times no map fit the accumulated answers. Dashes mean the measure does not apply.</p></article>
</section>
<section class="surface"><article>
<h2>Evidence after this answer</h2><div id="details"></div>
<p class="explain">Wait rules out inconsistent maps from the first contradiction and freezes if all 24 fail. Retry reopens the possibilities on the latest answer. Soft assumes a 1 in 192 chance of a single switch at each step while the original map holds, and a 5% chance of a wrong answer even in the clean control. It installs a map only at 99% or higher. Displayed probabilities are rounded.</p>
</article></section>
<p id="read">Each pair of symbols requests two corners. The reader checks whether their striped markers differ. The answer is A only or B only when just that board has a difference. Otherwise it is Equal. All visual and comparison weights stay fixed. The same four image streams are reused across changes and noise draws.</p>
</main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const el=id=>document.getElementById(id),val=id=>Number(el(id).value);
const {data,keys,onsets,names}=JSON.parse(el("data").textContent);
const corner=["NW","NE","SW","SE"],answers=["B only","Equal","A only"];
const mapText=k=>keys[k].map(id=>corner[id]).join(" ");
const changed=k=>keys[k].filter((id,i)=>i!==id).length;
for(const row of Object.values(data)){
 for(const key of ["frames","tiles","labels"])row[key]=atob(row[key]);
 for(const stream of Object.values(row.streams)){
  for(const key of Object.keys(stream))if(key!=="summaries")stream[key]=atob(stream[key]);
 }
}
function options(id,items){el(id).innerHTML=items.map(([i,s])=>'<option value="'+i+'">'+s+'</option>').join("")}
options("seed",Object.keys(data).map(x=>[x,x]));
options("map",keys.map((_,k)=>[k,k?mapText(k)+" · "+changed(k)+" moved":"Unchanged"]).sort(([i],[j])=>changed(i)-changed(j)));
options("onset",onsets.map((s,i)=>[i,s]));
options("noise",[[-1,"Clean"],...[0,1,2,3].map(i=>[i,"5% · draw "+(i+1)])]);
function story(seed=val("seed"),key=val("map"),date=val("onset"),noise=val("noise")){
 const row=data[seed],index=70*(noise+1)+(key?1+(key-1)*3+date:0),start=key?onsets[date]-1:0;
 const streams=row.streams,slot=i=>193*index+i;
 const target=i=>i<start?0:key;
 const active=(a,i)=>streams[a].active.charCodeAt(slot(i));
 const guess=(a,i)=>row.guesses[i][active(a,i)];
 const answer=(i,heard=0)=>row.labels.charCodeAt(384*index+192*heard+i);
 const bad=i=>answer(i)!==answer(i,1);
 const best=i=>streams.Soft.best.charCodeAt(slot(i));
 const mass=(i,k)=>{
  const offset=2*(3*slot(i)+k),str=streams.Soft.mass;
  return (str.charCodeAt(offset)+256*str.charCodeAt(offset+1))/10000;
 };
 const left=(a,i)=>streams[a].remaining.charCodeAt(slot(i));
 const reset=(a,i)=>streams[a].reset.charCodeAt(192*index+i);
 const stats=a=>streams[a].summaries[index];
 return {seed,key,date,noise,row,index,start,target,active,guess,answer,bad,best,mass,left,reset,stats};
}
function photo(node,source,index){
 const w=node.width,ctx=node.getContext("2d"),image=ctx.createImageData(w,w);
 for(let q=0;q<w*w;q++){
  const c=source.charCodeAt(index*w*w+q);
  image.data.set([c,c,c,255],4*q);
 }
 ctx.putImageData(image,0,0);
}
function boards(s,i){
 el("boards").innerHTML=["A","B"].map((b,n)=>{
  const request=k=>s.row.desired[i][n].map(c=>corner[keys[k][c]]).join(" → ");
  return '<article class="surface board"><canvas width="40" height="40" aria-label="Marker board '+b+'"></canvas><div><strong>Board '+b+'</strong>'+
   '<div class="glyphs"><canvas width="16" height="16" aria-label="First symbol"></canvas><canvas width="16" height="16" aria-label="Second symbol"></canvas></div>'+
   '<p>Original &nbsp; '+request(0)+'</p><p>Needed &nbsp; <b>'+request(s.target(i))+'</b></p><p>Soft read &nbsp; '+request(s.active("Soft",i))+'</p></div></article>';
 }).join("");
 el("boards").querySelectorAll("article").forEach((article,role)=>{
  const nodes=article.querySelectorAll("canvas");
  photo(nodes[0],s.row.frames,2*i+role);
  for(let n=0;n<2;n++)photo(nodes[n+1],s.row.tiles,4*i+2*role+n);
 });
}
function timeline(s,i){
 const svg=el("rail"),w=svg.clientWidth,l=54,d=(w-l-8)/192,x=j=>l+d*j;
 let parts="";
 for(const [j,name] of names.entries()){
  const y=5+j*21;
  parts+='<text x="0" y="'+(y+12)+'">'+name+'</text>';
  for(let h=0;h<192;h++){
   const color=s.guess(name,h)!==s.answer(h)?"#b03c23":s.active(name,h)===s.target(h)?"#086b58":"#add3bc";
   parts+='<rect x="'+x(h)+'" y="'+y+'" width="'+(d+.15)+'" height="16" fill="'+color+'"/>';
  }
 }
 parts+='<text x="0" y="81">Noise</text><text x="0" y="102">100%</text><text x="0" y="158">0%</text>';
 for(let h=0;h<192;h++)if(s.bad(h))parts+='<circle cx="'+x(h+.5)+'" cy="77" r="3" fill="#b03c23"/>';
 parts+='<path d="M'+l+' 97H'+x(192)+' M'+l+' 154H'+x(192)+'" stroke="#d0dcda"/>';
 for(let c=0;c<=(s.key?1:0);c++){
  let points="";
  for(let h=0;h<192;h++)points+=x(h+.5)+","+(154-57*s.mass(h+1,c))+" ";
  parts+='<polyline points="'+points+'" fill="none" stroke="'+(c?"#08705a":"#395e92")+'" stroke-width="2"/>';
 }
 if(s.key)parts+='<path d="M'+x(s.start)+' 2V158" stroke="#122c3a" stroke-width="1.5" stroke-dasharray="4 3"/>';
 parts+='<path d="M'+x(i+.5)+' 2V158" stroke="#122c3a" stroke-width="2"/>';
 for(const tick of [1,48,96,144,192])parts+='<text x="'+x(tick-.5)+'" y="176" text-anchor="'+(tick===192?"end":"middle")+'">'+tick+'</text>';
 svg.innerHTML=parts;
}
const pct=p=>(p*100).toFixed(2)+"%";
function scores(s,i){
 const after=i+1;
 const table=(labels,rows)=>'<thead><tr>'+labels.map(x=>'<th>'+x+'</th>').join("")+'</tr></thead><tbody>'+rows.join("")+'</tbody>';
 el("now").innerHTML=table(["Method","Map used","Predict","Map next"],names.map(a=>{
  const chosen=s.guess(a,i),current=s.active(a,i),next=s.active(a,after);
  return '<tr><th>'+a+'</th><td>'+mapText(current)+'</td><td class="'+(chosen===s.answer(i)?"good":"bad")+'">'+answers[chosen]+'</td><td>'+mapText(next)+'</td></tr>';
 }));
 el("history").innerHTML=table(["Method","Stable","Errors","Losses","Empty"],names.map(a=>{
  const r=s.stats(a),settle=!s.key?"–":r.installed===null?"Never":r.installed;
  return '<tr><th>'+a+'</th><td>'+settle+'</td><td>'+r.total_errors+'</td><td>'+(changed(s.key)===4?"–":r.untouched_states)+'</td><td>'+(a==="Soft"?"–":r.empties)+'</td></tr>';
 }));
 let details="";
 for(const a of ["Wait","Retry"]){
  const note=s.reset(a,i)?(a==="Wait"?" · froze on last choice":" · reopened possibilities"):!s.left(a,i)?" · already frozen":"";
  details+='<p><span>'+a+'</span> &nbsp; '+s.left(a,i)+' → '+s.left(a,after)+' possible maps'+note+'.</p>';
 }
 details+='<p><span>Soft</span> &nbsp; Original '+pct(s.mass(after,0))+(s.key?' &nbsp; · &nbsp; New '+pct(s.mass(after,1)):'')+
   ' &nbsp; · &nbsp; Most likely <span>'+mapText(s.best(after))+'</span> at '+pct(s.mass(after,2))+'.</p>';
 el("details").innerHTML=details;
}
function focus(s,i){
 const active=s.active("Soft",i),after=s.active("Soft",i+1),mismatch=after!==s.target(i);
 const outcome=active===after?"keeps":"installs";
 let note="The choice applies to the next prediction.";
 if(s.bad(i))note="The label is wrong. The selector sees only the reported answer.";
 if(active!==after&&mismatch)note="Soft crossed its threshold for a wrong map. Step forward to see when it recovers.";
 if(active!==after&&!mismatch)note="Soft selected all four addresses correctly. The new choice applies to the next prediction.";
 if(active===after&&s.best(i+1)!==after)note+=" No other map reached the threshold.";
 el("status").className=mismatch?"bad":"";
 el("status").innerHTML='<b>Soft '+outcome+' '+mapText(after)+'</b> &nbsp; · &nbsp; True now '+mapText(s.target(i))+'<p>'+note+'</p>';
}
function draw(){
 const s=story(),i=val("time")-1;
 el("event").textContent="Question "+(i+1)+(s.key?(i<s.start?" · before switch":" · "+(i+1-s.start)+" since switch"):" · no change");
 el("label").innerHTML='Answer <b>'+answers[s.answer(i)]+'</b> &nbsp; Reported <b class="'+(s.bad(i)?"bad":"")+'">'+answers[s.answer(i,1)]+'</b>';
 el("onset").disabled=el("switch").disabled=!s.key;
 el("empty").disabled=!s.stats("Wait").first_empty;
 el("settle").disabled=!s.key||s.stats("Soft").installed===null;
 el("corrupt").disabled=el("clean").disabled=s.noise<0;
 el("back").disabled=i===0;el("next").disabled=i===191;
 el("new").textContent=s.key?"new":"new (absent)";
 timeline(s,i);focus(s,i);boards(s,i);scores(s,i);
}
function step(i){el("time").value=Math.min(192,Math.max(1,i+1));draw()}
function select(s,i){
 for(const [id,value] of Object.entries({seed:s.seed,map:s.key,onset:s.date,noise:s.noise}))el(id).value=value;
 step(i);
}
function mistake(){select(story(11702,1,2,1),127)}
el("wrong").onclick=mistake;
el("slow").onclick=()=>select(story(11601,16,2,3),141);
el("same").onclick=()=>{
 const s=story(11601,0,0,0);
 select(s,Array.from({length:192},(_,i)=>i).find(i=>s.active("Wait",i+1)!==0));
};
el("clean").onclick=()=>{el("noise").value=-1;draw()};
el("switch").onclick=()=>step(story().start);
el("end").onclick=()=>step(191);
el("back").onclick=()=>step(val("time")-2);
el("next").onclick=()=>step(val("time"));
el("corrupt").onclick=()=>{
 const s=story();
 for(let j=0;j<192;j++){const i=(val("time")+j)%192;if(s.bad(i)){step(i);break}}
};
el("empty").onclick=()=>step(story().stats("Wait").first_empty-1);
el("settle").onclick=()=>{const s=story();step(s.start+s.stats("Soft").installed-1)};
el("rail").onpointerdown=e=>{
 const box=el("rail").getBoundingClientRect();
 step(Math.floor(192*(e.clientX-box.left-54)/(box.width-62)));
};
for(const id of ["seed","map","noise"])el(id).onchange=draw;
el("onset").onchange=()=>step(story().start);
el("time").oninput=draw;
window.addEventListener("resize",draw);mistake();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page = args.out/"comparison.html"
    page.write_text(PAGE.replace("__CSS__", CSS).replace("__DATA__", export(args.out)))
    print(page)
