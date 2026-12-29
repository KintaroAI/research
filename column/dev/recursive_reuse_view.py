"""C116. Export all held boards, selected routes, upper weights and archived answers."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from all_endpoints_view import greyscale
from check_recursive_reuse import ARMS, PAIRS, SEEDS, STEPS, load, q


def compact(answers):
    """Five ternary answers per byte. Check every code in both directions."""
    y = answers.flatten().astype(int)
    powers = 3**np.arange(5)
    codes = np.pad(y, (0, (-len(y))%5)).reshape(-1, 5) @ powers
    decoded = ((codes[:, None]//powers) % 3).ravel()[:len(y)]
    np.testing.assert_array_equal(y, decoded)
    return b64encode(codes.astype(np.uint8).tobytes()).decode("ascii")


def export(out, base):
    summary = json.loads((out/"summary.json").read_text())
    verified = json.loads((out/"run_verified.json").read_text())
    command = json.loads((out/"run.json").read_text())["command"]
    if base is None:
        base = Path(command[command.index("--base")+1])
    spec = json.loads((Path(__file__).parent.parent/"tasks/00107-recursive-reuse.json").read_text())
    data = {}
    count = 0
    for seed in SEEDS:
        boards = []
        for side in "AB":
            saved = load(out/str(seed)/f"held_{side}.npz")
            boards.append(dict(bg=greyscale(saved["bg"]), offsets=saved["positions"].tolist(),
                               tiles=greyscale(saved["tiles"])))
        row = dict(boards=boards, symbols=np.argsort(q.DESTINATION[seed-200]).tolist())
        for kind in q.ARM:
            folder = out/str(seed)/kind
            values = load(folder/"held_bank.npz")["values"]
            planes = []
            for side in "AB":
                raw = load(out/str(seed)/f"held_{side}.npz")
                plane, logits = q.backbone(argparse.Namespace(base=base), spec, seed-200, kind,
                                           raw["images"].reshape(-1, 40, 40))
                np.testing.assert_allclose(values[:, len(planes)], np.tanh(logits/8), atol=1e-11, rtol=1e-11)
                planes.append(plane)
            plane = np.stack(planes, 1)
            models = dict(values=values.tolist(), plane=plane.round(6).tolist(),
                          low=plane.min((0, 1, 2, 3)).tolist(), high=plane.max((0, 1, 2, 3)).tolist())
            for arm in ARMS:
                steps = {}
                record = summary["results"][f"{seed}_{kind}"]["arms"][arm]
                history = load(folder/f"{arm}_history.npz")
                for step in STEPS:
                    saved = load(folder/f"{arm}_{step}.npz")
                    upper = {k[6:]: v[step].tolist() for k, v in history.items() if k.startswith("upper.")}
                    steps[step] = dict(routes=saved["routes"].tolist(), upper=upper,
                                       answers=compact(saved["answers"]), swapped=compact(saved["swapped"]),
                                       metrics=record["steps"][str(step)])
                    count += saved["answers"].size
                models[arm] = steps
            row[kind] = models
        data[seed] = row
    if not count == verified["held_answers"] == verified["swapped_answers"]:
        raise ValueError("incomplete replay")
    return json.dumps(dict(dataset=data, pairs=PAIRS, arms=ARMS, steps=STEPS), separators=(",", ":"))


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C116 · Which board differs?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142e3b;--muted:#496170;--line:#cedada;--paper:#f6f4ef;--jade:#056954;--tint:#dff0e8;--red:#9d3426;--amber:#ffb638}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1280px;padding:24px clamp(12px,3vw,38px) 42px;margin:auto}
header{border-top:3px solid var(--ink);padding:14px 0 16px}
h1,h2,p{margin:0}
h1{font:normal clamp(34px,4.3vw,58px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:6px 0}
header p{font-size:17px;max-width:85ch;color:var(--muted)}
h2{font-size:21px;letter-spacing:-.025em}
small{font-size:12px;color:var(--jade);text-transform:uppercase;letter-spacing:.1em;font-weight:740}
button,select,input{cursor:pointer;font:inherit;color:inherit;accent-color:var(--jade)}
button,select{padding:5px 9px;background:#fff;border:1px solid var(--line);border-radius:6px;min-height:36px}
button:hover,select:hover{border-color:var(--jade)}
:focus-visible{outline:3px solid #ca8518;outline-offset:2px}
.controls,label,.line,.tagline{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.controls{gap:9px 16px;border-top:1px solid var(--line);padding:14px 0;font-size:15px}
.controls>button{margin-left:auto}
.grid{display:grid;grid-template-columns:1fr 1fr .96fr;background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden}
article{padding:17px 18px;min-width:0}
article+article{border-left:1px solid var(--line)}
article:last-child{background:#fafcfb}
.tagline{justify-content:space-between;margin-bottom:10px}
.tagline span{color:var(--muted);font-size:14px}
.visual{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:10px}
figure{margin:0;min-width:0}
figcaption,.hint,.aside{font-size:14px;color:var(--muted)}
figcaption{margin-bottom:5px}
.board,.plane{display:grid;position:relative;aspect-ratio:1;grid-template-columns:repeat(2,1fr);width:100%}
.board canvas{position:absolute;width:100%;height:100%}
canvas{image-rendering:pixelated}
.board button{background:transparent;position:relative;border:0;border-radius:0;min-height:0;padding:0}
.board button:hover{background:#ffc15033}
.board button.used{box-shadow:inset 0 0 0 2px var(--amber)}
.board button span{position:absolute;top:3px;left:3px;background:#132b38df;color:white;font-size:11px;padding:1px 4px;border-radius:2px}
.board button[data-bit="2"] span,.board button[data-bit="3"] span{top:auto;bottom:3px}
.board button[data-bit="1"] span,.board button[data-bit="3"] span{left:auto;right:3px}
.plane{grid-template-columns:repeat(4,1fr);gap:2px}
.plane div{display:flex;align-items:center;justify-content:center;font-size:12px;min-width:0}
.cues{margin:12px 0 8px;gap:4px}
.cues canvas{height:36px;width:36px}
.cues strong{margin-right:auto}
.choices{display:grid;grid-template-columns:repeat(2,1fr);gap:5px}
.choices button{display:flex;align-items:center;justify-content:space-between;gap:5px;padding:6px 9px;font-size:14px}
button[aria-pressed=true]{background:var(--jade);color:#fff;border-color:var(--jade)}
.output{padding:10px 0 0;margin-top:12px;border-top:1px solid var(--line);font-size:16px;font-weight:650}
.good{color:var(--jade)}.wrong{color:var(--red)}
.answer{font:normal 34px/1.16 Georgia,serif;letter-spacing:-.03em;margin:5px 0}
#outcome{margin-bottom:13px}
#switch{font-size:15px;padding:9px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
#tokens{font-size:15px;margin:10px 0}
.bars,.attend{display:grid;gap:6px 10px;align-items:center;margin:8px 0 12px;font-size:14px}
.bars{grid-template-columns:48px 1fr 55px}
.attend{grid-template-columns:60px 1fr 1fr}
.bars b{text-align:right}
.strip,.share{display:block;background:#dbe6e5;height:12px;border-radius:3px;overflow:hidden}
.strip i,.share i{display:block;background:var(--jade);height:100%}
.share{position:relative;background:#d39832;height:23px}
.share i{background:#216786}
.share span{position:absolute;inset:0;text-align:center;line-height:23px;color:white;text-shadow:0 1px 3px #000;font-weight:600}
.legend{margin-top:10px}
.results{display:grid;grid-template-columns:1.5fr 1fr;gap:22px;margin-top:15px}
table{border-collapse:collapse;width:100%;font-size:15px}
td,th{padding:6px;text-align:right;border-bottom:1px solid var(--line)}
tr>th:first-child{text-align:left}
.active{background:var(--tint)}
tr.active .marked{background:var(--jade);color:#fff}
.results h2{margin-bottom:6px}
.results p{font-size:15px;margin:4px 0;color:var(--muted)}
@media(max-width:1060px){
 .grid{grid-template-columns:1fr 1fr}
 article:last-child{grid-column:1/-1;display:grid;grid-template-columns:1fr 1fr;gap:20px;border:0;border-top:1px solid var(--line)}
 .results{grid-template-columns:1fr}
}
@media(max-width:690px){
 .grid,.results,article:last-child{display:block}
 article+article{border:0;border-top:1px solid var(--line)}
 article{padding:14px}
 .visual{gap:9px}
 .results section{margin:15px 0}
 .choices button{font-size:13px;padding:5px}
 .controls>button{margin-left:0}
 table{font-size:clamp(11px,2.8vw,14px)}
 td,th{padding:5px 2px}
 .plane div{font-size:10px}
}
</style></head>
<body><main>
<header><small>Column lab · C116 &nbsp; / &nbsp; verified held scenes</small>
<h1>Which board differs?</h1>
<p>Ask each board to compare two striped markers. A third reader sees only the two signed answers and their board roles. Can it tell which comparison found a difference?</p></header>
<div class="controls">
<label>Start <select id="seed"><option>11601</option><option>11602</option></select></label>
<label>Sender <select id="kind"><option>Contrast</option><option>Linear</option></select></label>
<label>Routing <select id="arm"></select></label>
<label>Updates <select id="step"></select></label>
<label>Scene <select id="scene"></select></label>
<label>Channel <select id="channel"><option>1</option><option>2</option><option>3</option></select></label>
<button id="reset">Reset</button>
</div>
<div class="grid">
<article id="A"></article><article id="B"></article>
<article id="top">
<section><div class="tagline"><h2>Upper reader</h2><span id="split"></span></div>
<small>Predicted class</small><div id="answer" class="answer"></div>
<div id="outcome"></div>
<label id="switch"><input type="checkbox" id="swap"> Exchange the two messages</label>
<p id="tokens"></p>
</section>
<section><small>Class probabilities</small>
<div class="bars" id="bars"></div>
<small>Attention to the first input</small>
<div class="attend" id="attend"></div>
<p class="hint">Blue shows the share assigned to the first input. Gold shows the second. Each layer has two attention heads.</p>
</section></article></div>
<p class="hint legend">Choose a pair or flip a marker on the image. Green marks the request. Gold outlines show which corners the router read. Plane colors run from blue (low) to green (high), scaled per channel across all held boards.</p>
<div class="results">
<section><h2>Withheld pairings</h2><table id="table"></table><p id="counts"></p></section>
<section><h2>What changed?</h2><p id="why"></p>
<p>Practice combined different request families. Horizontal with horizontal, vertical with vertical and diagonal with diagonal were withheld. All scenes here use new marker and cue placements.</p></section>
</div>
</main>
<script id="data" type="application/json">__RECORDS__</script>
<script>
"use strict";
const {dataset,pairs,arms,steps}=JSON.parse(document.getElementById("data").textContent);
const el=id=>document.getElementById(id);
const corners=["NW","NE","SW","SE"], names=["B only","Equal","A only"];
const desc={
 Reuse:"The two lower readers and their cue selector stay frozen. Only the new upper reader learns.",
 Shuffle:"A fixed redirection sends A to the opposite pair of corners. The upper reader trains on this broken connection.",
 Relearn:"The selector starts from its original untrained weights. It learns jointly with the upper reader from final labels.",
 Continue:"The selector starts from its fitted weights and continues learning with the upper reader."
};
const signed=x=>(x<0?"−":"+")+Math.abs(x).toFixed(2);
const options=list=>list.map(x=>'<option>'+x+'</option>').join("");
const percent=x=>(100*x).toFixed(1)+"%";
const ternary=(data,index)=>Math.floor(data.charCodeAt(Math.floor(index/5))/3**(index%5))%3;
const label=ids=>ids.map(k=>corners[k]).join("–");
const roles=["A","B"];
let bits=[1,0], request=[4,5];
el("arm").innerHTML=options(arms);
el("step").innerHTML=options(steps);
el("scene").innerHTML=options(Array.from({length:24},(_,i)=>i+1));
for(const row of Object.values(dataset)){
 for(const board of row.boards){
  board.bg=atob(board.bg);
  board.tiles=atob(board.tiles);
 }
}
function softmax(xs){
 const exp=xs.map(x=>Math.exp(x-Math.max(...xs))),z=exp.reduce((a,b)=>a+b);
 return exp.map(x=>x/z);
}
function upper(w,a,b){
 const dot=(x,y)=>x.reduce((v,xi,k)=>v+xi*y[k],0);
 const affine=(x,prefix)=>w[prefix+".weight"].map((r,k)=>dot(r,x)+w[prefix+".bias"][k]);
 const sum=(x,y)=>x.map((n,i)=>n+y[i]);
 const u=[a,-1,1],v=[b,1,1];
 let state=w.start, att=[];
 for(let k=0;k<2;k++){
  const scope="blocks."+k+".", query=affine(state,scope+"q");
  let joined=[],shares=[];
  for(let head=0;head<2;head++){
   const q=query.slice(3*head,3*head+3), [pa,pb]=softmax([dot(q,u),dot(q,v)]);
   shares.push(pa);
   joined.push(...u.map((x,i)=>x*pa+v[i]*pb));
  }
  att.push(shares);
  state=sum(state,affine(joined,scope+"mix"));
  state=sum(state,affine(affine(state,scope+"ff.0").map(x=>Math.max(0,x)),scope+"ff.2"));
 }
 const logits=affine(state,"out");
 return {prob:softmax(logits),att,winner:logits.indexOf(Math.max(...logits))};
}
function paint(canvas,gray){
 const ctx=canvas.getContext("2d"),img=ctx.createImageData(canvas.width,canvas.height);
 for(let i=0;i<gray.length;i++)img.data.set([gray[i],gray[i],gray[i],255],4*i);
 ctx.putImageData(img,0,0);
}
function stripePixels(data,offset,n){
 return Uint8Array.from({length:n},(_,i)=>data.charCodeAt(i+offset));
}
function makeBoard(index){
 const role=roles[index];
 el(role).innerHTML='<div class="tagline"><h2>Board '+role+'</h2><span class="expected"></span></div>'+
 '<div class="visual"><figure><figcaption>40 × 40 pixels</figcaption><div class="board"><canvas width="40" height="40"></canvas>'+
 corners.map((name,k)=>'<button data-bit="'+k+'" aria-label="Flip '+role+' '+name+'"><span></span></button>').join("")+
 '</div></figure><figure><figcaption>4 × 4 plane</figcaption><div class="plane"></div></figure></div>'+
 '<div class="line cues"><strong></strong><canvas width="16" height="16"></canvas><canvas width="16" height="16"></canvas></div>'+
 '<div class="choices">'+pairs.map((pair,k)=>'<button data-request="'+k+'">'+label(pair)+'<b></b></button>').join("")+
 '</div><div class="output"></div>';
 el(role).addEventListener("click",e=>{
  const button=e.target.closest("button");
  if(!button)return;
  if(button.dataset.bit!==undefined)bits[index]^=1<<Number(button.dataset.bit);
  if(button.dataset.request!==undefined)request[index]=Number(button.dataset.request);
  draw();
 });
}
function panel(n,scene,row,model,record){
 const role=roles[n],root=el(role),board=row.boards[n],current=bits[n],id=request[n];
 const path=record.routes[scene][n][id],selected=Math.floor(path/2),picked=[...pairs[selected]];
 if(path%2)picked.reverse();
 const wanted=pairs[id],bit=k=>(current>>k)&1,truth=bit(wanted[0])^bit(wanted[1]);
 root.querySelector(".expected").textContent="Target · "+(truth?"different":"same");
 const gray=stripePixels(board.bg,scene*1600,1600);
 for(let k=0;k<4;k++){
  const [y,x]=board.offsets[scene][k];
  for(let i=0;i<4;i++)for(let j=0;j<4;j++){
   gray[(8+16*Math.floor(k/2)+y+i)*40+8+16*(k%2)+x+j]=((i<2)^bit(k))?255:0;
  }
  const button=root.querySelector('[data-bit="'+k+'"]');
  button.classList.toggle("used",picked.includes(k));
  button.firstChild.textContent=corners[k]+" "+bit(k);
 }
 paint(root.querySelector(".board canvas"),gray);
 const ch=Number(el("channel").value)-1,lo=model.low[ch],hi=model.high[ch];
 root.querySelector(".plane").innerHTML=model.plane[scene][n][current].map(x=>{
  const v=x[ch],t=(v-lo)/(hi-lo);
  const color=t<.5?"#285374":"#116853";
  return '<div title="'+v+'" style="background:color-mix(in srgb,'+color+' '+Math.round(12+84*Math.abs(2*t-1))+'%, white);color:'+(Math.abs(2*t-1)>.62?"white":"#122f3c")+'">'+v.toFixed(1)+'</div>';
 }).join("");
 root.querySelector(".cues strong").textContent="Ask "+label(wanted);
 root.querySelectorAll(".cues canvas").forEach((canvas,k)=>{
  const symbol=row.symbols[wanted[k]];
  paint(canvas,stripePixels(board.tiles,(scene*4+symbol)*256,256));
 });
 const values=model.values[scene][n][current];
 root.querySelectorAll(".choices button").forEach((button,k)=>{
  button.setAttribute("aria-pressed",id===k);
  button.lastChild.textContent=signed(values[k]);
 });
 const output=root.querySelector(".output");
 output.className="output "+(selected===id?"good":"wrong");
 output.textContent="Read "+label(picked)+" · "+signed(values[selected]);
 return {truth,value:values[selected]};
}
function draw(){
 const scene=Number(el("scene").value)-1, row=dataset[el("seed").value],model=row[el("kind").value];
 const arm=el("arm").value,step=Number(el("step").value),record=model[arm][step];
 const swap=el("swap").checked;
 const [a,b]=[0,1].map(n=>panel(n,scene,row,model,record));
 const first=swap?b:a,second=swap?a:b,target=1+first.truth-second.truth;
 const {winner,prob,att}=upper(record.upper,first.value,second.value);
 const index=(((scene*16+bits[0])*16+bits[1])*6+request[0])*6+request[1];
 const key=swap?"swapped":"answers";
 if(typeof record[key]==="string")record[key]={bytes:atob(record[key])};
 const recorded=ternary(record[key].bytes,index);
 if(recorded!==winner)throw Error("Upper output disagrees with archived decision");
 el("split").textContent=Math.floor(request[0]/2)===Math.floor(request[1]/2)?"Withheld":"Practiced";
 el("answer").textContent=names[winner];
 el("answer").className="answer "+(target===winner?"good":"wrong");
 el("outcome").textContent=(target===winner?"Correct":"Error")+" · expected "+names[target];
 el("tokens").textContent="A slot "+signed(first.value)+"   /   B slot "+signed(second.value);
 el("bars").innerHTML=prob.map((p,k)=>'<span>'+names[k]+'</span><span class="strip"><i style="width:'+100*p+'%"></i></span><b>'+percent(p)+'</b>').join("");
 el("attend").innerHTML='<span></span><span>Head 1</span><span>Head 2</span>'+att.map((weights,k)=>'<span>Layer '+(k+1)+'</span>'+weights.map(w=>'<span class="share"><i style="width:'+100*w+'%"></i><span>'+percent(w)+'</span></span>').join("")).join("");
 el("table").innerHTML='<tr><th>Updates</th>'+steps.map(s=>'<th>'+s+'</th>').join("")+'</tr>'+
 arms.map(mode=>'<tr class="'+(mode===arm?"active":"")+'"><th>'+mode+'</th>'+steps.map(s=>{
  const score=model[mode][s].metrics.withheld;
  return '<td class="'+(step===s?"marked":"")+'">'+percent(score.right/score.total)+'</td>';
 }).join("")+'</tr>').join("");
 const result=record.metrics.withheld;
 el("counts").textContent=result.right.toLocaleString("en-US")+" of 73,728 answers correct. Both requested pairs reached the upper reader on "+result.eligible+" of 288 tables. Counts use the original board order.";
 el("why").textContent=desc[arm];
}
function reset(){
 for(const [k,value] of Object.entries({seed:11601,kind:"Contrast",step:240,arm:"Reuse",scene:1,channel:1}))el(k).value=value;
 bits=[1,0];request=[4,5];el("swap").checked=false;draw();
}
[0,1].forEach(makeBoard);
el("reset").onclick=reset;
document.querySelectorAll("select,input").forEach(control=>control.addEventListener("change",draw));
reset();
</script>
</body></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    path = args.out/"comparison.html"
    path.write_text(HTML.replace("__RECORDS__", export(args.out, args.base)))
    print(path)
