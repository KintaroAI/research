"""Build a local replay of every C114 checkpoint, scene and ordered request."""
import argparse
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def b64(array):
    return b64encode(array.tobytes()).decode("ascii")


def grayscale(image):
    return b64(np.rint((image+1)*127.5).astype(np.uint8))


def export(out):
    audit = json.loads((out/"run_verified.json").read_text())
    summary = json.loads((out/"summary.json").read_text())
    payload = {}
    for seed, arms in summary.items():
        with np.load(out/f"{seed}_held.npz") as src:
            symbols = [2, 0, 3, 1] if seed == "11401" else [3, 2, 0, 1]
            data = dict(symbols=symbols, fields=grayscale(src["bg"]), tiles=grayscale(src["tiles"]),
                        positions=src["positions"].tolist(), arms={})
        for arm, record in arms.items():
            key = f"{seed}_{arm}"
            if audit[key]["disagreements"]:
                raise ValueError("recheck prediction files")
            with np.load(out/f"{key}_board.npz") as src:
                oracle = src["oracle"]
                plane = src["plane"]
                state = dict(plane=b64(plane.astype("<f4")), oracle=b64(oracle.astype("<f4")),
                             low=plane.min((0, 1, 2)).tolist(),
                             high=plane.max((0, 1, 2)).tolist(), steps={})
            with np.load(out/f"{key}_pred.npz") as src:
                for step, result in record["steps"].items():
                    paths = src[f"{step}_paths"]
                    # Each path identifies a frozen C113 output. Check every sign before packing.
                    received = np.take_along_axis(oracle, paths[:, None, :], axis=2)
                    np.testing.assert_array_equal(received >= 0, src[f"{step}_logits"] >= 0)
                    scores = src[f"{step}_scores"]
                    sides = [(0,1), (1,0), (2,3), (3,2), (0,2), (2,0), (1,3), (3,1)]
                    restricted = np.stack([scores[:, :8, 0, a] + scores[:, :8, 1, b]
                                           for a, b in sides], -1).argmax(-1)
                    state["steps"][step] = dict(paths=b64(paths.astype(np.uint8)),
                                                 restricted=b64(restricted.astype(np.uint8)),
                                                 scores=b64(src[f"{step}_scores"].astype("<f4")),
                                                 result=result)
            data["arms"][arm] = state
        payload[seed] = data
    return json.dumps(payload, separators=(",", ":"))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C114 · Reading a visual request</title>
<style>
*{box-sizing:border-box}
:root{--ink:#142936;--quiet:#435f6c;--bg:#f4f2ec;--green:#08695d;--line:#c7d3d6;--red:#a83121}
body{margin:0;background:var(--bg);font:16px/1.45 system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:1250px;margin:auto;padding:26px clamp(12px,3.5vw,44px) 55px}
header{border-top:3px solid var(--ink);padding:17px 0}
h1,h2,p{margin:0}h1{font:normal clamp(32px,4.7vw,60px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:8px 0}
h2{font-size:20px;letter-spacing:-.02em}
small,.overline{font-size:12px;text-transform:uppercase;letter-spacing:.13em;color:var(--green);font-weight:750}
p{max-width:80ch;color:var(--quiet)}header p{font-size:17px}
button,select,input{font:inherit;color:inherit;cursor:pointer;accent-color:var(--green)}
button,select{background:white;border:1px solid var(--line);padding:6px 11px;min-height:36px;border-radius:7px}
button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #e19518}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}
.controls,.inline,label{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.controls{gap:12px 19px;padding:13px 0 17px;border-top:1px solid var(--line);font-size:15px}
.cols{display:grid;grid-template-columns:1.05fr 1fr 1fr;background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden}
article{padding:19px;min-width:0}article+article{border-left:1px solid var(--line)}
article p,.hint{font-size:14px;line-height:1.5;margin:6px 0 10px}
article .intro{min-height:44px}
.square{margin:9px auto;display:block;max-width:280px;width:100%;aspect-ratio:1}
canvas{image-rendering:pixelated}#board{cursor:crosshair}
#plane{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;padding:2px}
#plane span{display:flex;align-items:center;justify-content:center;font:clamp(12px,1.15vw,15px) ui-monospace,monospace;border-radius:5px}
#plane .first{outline:3px solid #0d2638;outline-offset:0}
#plane .second{outline:3px dashed #0d2638;outline-offset:0}
.mini{display:flex;gap:10px;align-items:center;justify-content:center;margin:10px 0}
.mini canvas{width:82px;height:82px}.mini b{font-weight:650;text-align:center}
#request{width:100%}.mid{justify-content:center;margin:13px 0}
#bits button{padding:5px;font-size:14px;min-width:19%}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
td,th{padding:9px 5px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;color:var(--quiet);font-size:13px}td:first-child,th:first-child{text-align:left}
#addr td,#addr th{font-size:13px;padding:7px 2px}
#addr td.won{font-weight:750;color:var(--green);background:#d9efec}
#exchange{width:18px;height:18px}.swap{margin-top:12px;color:var(--green);font-weight:650}
#result{border-top:2px solid var(--ink);padding:10px 0;font-size:19px;font-weight:700}
.yes{color:var(--green)}.no{color:var(--red)}.selected{background:#d9efec}
.foot{display:grid;grid-template-columns:1.25fr 1fr;gap:30px;margin-top:23px}
.overflow{overflow:auto}details{margin-top:12px}summary{font-weight:600;cursor:pointer}
details p{font-size:14px;margin-top:10px}
@media(max-width:1010px){.cols{grid-template-columns:1fr 1fr}article:last-child{grid-column:1/-1;border-left:0;border-top:1px solid var(--line)}.foot{grid-template-columns:1fr;gap:15px}}
@media(max-width:635px){.cols,.foot{display:block}article+article{border-top:1px solid var(--line);border-left:0}article{padding:13px}.foot>div{margin-bottom:18px}article .intro{min-height:auto}.controls{gap:9px}td,th{font-size:12px;padding:7px 3px}}
</style></head>
<body><main>
<header><div class="overline">C114 &nbsp; / &nbsp; Visual routing &nbsp; · &nbsp; Held replay</div>
<h1>Which two markers did you mean?</h1>
<p>Two pictured symbols name a pair of markers. One start learned every address. The other looked perfect while only sides were allowed. Let it choose a diagonal and watch what goes wrong.</p>
</header>
<div class="controls">
<label>Start <select id="seed"><option>11402</option><option>11401</option></select></label>
<label>Sender <select id="arm"><option>Contrast</option><option>Linear</option></select></label>
<label>Update <select id="step"><option>0</option><option>16</option><option>64</option><option>256</option><option selected>512</option></select></label>
<div class="inline"><button id="prev" aria-label="Previous scene">←</button><label>Scene <select id="scene"></select></label><button id="next" aria-label="Next scene">→</button></div>
<button id="reset">Show the failure</button>
</div>
<section class="cols">
<article><small>01 &nbsp; Request</small><h2>Read the two cues</h2>
<p class="intro">Change the request while keeping the board fixed. Each symbol names a corner.</p>
<select id="request" aria-label="Requested ordered pair"></select>
<div class="mini"><canvas id="first" width="16" height="16" aria-label="First received symbol"></canvas>
<b>and</b><canvas id="second" width="16" height="16" aria-label="Second received symbol"></canvas></div>
<p id="mapping"></p>
<table id="addr"><thead><tr><th>Score</th><th>NW</th><th>NE</th><th>SW</th><th>SE</th></tr></thead><tbody id="numbers"></tbody></table>
<p>The cell scores four addresses per tile. Choose the allowed pair with the largest sum. Shading shows the selected addresses.</p>
<label class="swap"><input type="checkbox" id="exchange"> Exchange requests</label>
<p>Give the reader the other pair of the same kind. Keep the original target.</p>
</article>
<article><small>02 &nbsp; Image</small><h2>Compare the stripes</h2>
<p class="intro">Click a marker to flip its stripes. The white boxes show the requested pair.</p>
<canvas id="board" class="square" width="400" height="400" aria-label="Four striped markers and their requested pair"></canvas>
<div class="inline mid" id="bits"></div>
<p>0 means white on top. 1 means black on top. The answer is “different” when exactly one requested marker is 1.</p>
</article>
<article><small>03 &nbsp; Plane</small><h2 id="reading">Selected messages</h2>
<p class="intro">Solid and dashed boxes mark the two groups read. Each group has four patch messages.</p>
<div class="square" id="plane"></div>
<div class="inline mid"><label>Channel <select id="channel"><option>1</option><option>2</option><option>3</option></select></label>
<label><input id="mask" type="checkbox"> Allow sides only</label></div>
<div id="result" aria-live="polite"></div><p id="details"></p>
</article></section>
<div class="foot">
<div><h2>With all pairs available</h2>
<div class="overflow"><table><thead><tr><th>Update</th><th>Addresses</th><th>Sides</th><th>Diagonals</th><th>Whole</th></tr></thead>
<tbody id="scores"></tbody></table></div>
<p class="hint">Addresses count 480 cue tiles. Side and diagonal accuracy cover 15,360 and 7,680 answers. Whole requires all 12 answers on each of 1,920 images. The table stays on the registered test as you change the example.</p></div>
<div><h2>How a shortcut survived</h2>
<p class="hint">During practice only four sides could win. The second start learned to rely on that restriction. On new placements, restoring the restriction recovered every side answer. Allowing all pairs dropped side accuracy to 75%. On diagonal requests that start always read NW and SE, even if the cues asked for the other diagonal.</p>
<details><summary>How the replay works</summary>
<p>Every example uses archived held images, scores and frozen reader predictions. The two symbol tiles, their order and the grouping of four messages per corner were supplied. The cue cell learned only from comparison feedback. A different symbol key, set of weights and image stream were used on each start.</p>
<p>The left column shows unnormalized scores. Blue is the smallest held activation and orange the largest in the chosen channel. The exchange control retains the board. “Allow sides only” is a diagnostic replay using the score restriction from practice. It is disabled for diagonal requests.</p>
</details></div></div>
</main><script>
const db=__DATA__,el=id=>document.getElementById(id);
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),floats=s=>new Float32Array(bytes(s).buffer);
const pairs=[[0,1],[1,0],[2,3],[3,2],[0,2],[2,0],[1,3],[3,1],[0,3],[3,0],[2,1],[1,2]];
const corners=['NW','NE','SW','SE'],names=['Top','Bottom','Left','Right','Diagonal','Diagonal'];
const pairLabel=i=>pairs[i].map(k=>corners[k]).join(' → ');
const percent=(n,d)=>(100*n/d).toFixed(n===d?0:1)+'%';
for(const data of Object.values(db)){
 data.fields=bytes(data.fields);data.tiles=bytes(data.tiles);
 for(const arm of Object.values(data.arms)){
  arm.plane=floats(arm.plane);arm.oracle=floats(arm.oracle);
  for(const record of Object.values(arm.steps)){
   record.paths=bytes(record.paths);record.scores=floats(record.scores);record.restricted=bytes(record.restricted);
  }
 }
}
let code=2;
const bit=k=>(code>>k)&1;
for(let k=0;k<120;k++)el('scene').add(new Option(k+1,k));
for(let k=0;k<12;k++)el('request').add(new Option(names[k>>1]+' · '+pairLabel(k),k));
for(let k=0;k<4;k++){
 const b=document.createElement('button');b.onclick=()=>{code^=1<<k;draw()};
 b.setAttribute('aria-label','Flip '+corners[k]);el('bits').append(b);
}
for(let k=0;k<16;k++)el('plane').append(document.createElement('span'));
function grayscale(ctx,values,offset,n,scale){
 for(let i=0;i<n*n;i++){
  const v=values[offset+i];ctx.fillStyle='rgb('+v+','+v+','+v+')';
  ctx.fillRect(i%n*scale,Math.floor(i/n)*scale,scale,scale);
 }
}
function draw(){
 const seed=el('seed').value,arm=el('arm').value,step=el('step').value,scene=+el('scene').value;
 const data=db[seed],model=data.arms[arm],record=model.steps[step];
 const request=+el('request').value,shown=el('exchange').checked?request^2:request;
 el('mask').disabled=request>=8;
 if(request>=8)el('mask').checked=false;
 const chosen=el('mask').checked?record.restricted[scene*8+shown]:record.paths[scene*12+shown];
 const current=scene*16+code,chan=+el('channel').value-1;
 let rows='';
 for(let p=0;p<2;p++){
  const sym=data.symbols[pairs[shown][p]],ctx=el(p?'second':'first').getContext('2d');
  grayscale(ctx,data.tiles,(scene*4+sym)*256,16,1);
  rows+='<tr><td>'+(p?'2nd':'1st')+'</td>';
  for(let k=0;k<4;k++){
   const score=record.scores[((scene*12+shown)*2+p)*4+k];
   rows+='<td class="'+(pairs[chosen][p]===k?'won':'')+'">'+score.toFixed(1)+'</td>';
  }
  rows+='</tr>';
 }
 el('numbers').innerHTML=rows;
 el('mapping').textContent='These symbols mean '+pairLabel(shown)+'.';
 const board=el('board').getContext('2d');grayscale(board,data.fields,scene*1600,40,10);
 for(let k=0;k<4;k++){
  const [dy,dx]=data.positions[scene][k],x=10*(8+16*(k%2)+dx),y=10*(8+16*(k>>1)+dy);
  for(let h=0;h<2;h++){
   board.fillStyle=(bit(k)^h)?'#000':'#fff';board.fillRect(x,y+20*h,40,20);
  }
  if(pairs[request].includes(k)){
   board.lineWidth=3;board.strokeStyle='#fff';board.strokeRect(x-9,y-9,58,58);
  }
  board.fillStyle='rgba(0,0,0,.54)';board.fillRect(k%2?334:10,k<2?10:355,56,34);
  board.fillStyle='#fff';board.font='bold 20px system-ui';board.fillText(corners[k],k%2?344:20,k<2?35:380);
  const btn=el('bits').children[k];btn.textContent=corners[k]+' '+bit(k);
  btn.setAttribute('aria-pressed',Boolean(bit(k)));
 }
 el('reading').textContent='Read '+pairLabel(chosen);
 for(let k=0;k<16;k++){
  const b=el('plane').children[k],v=model.plane[(current*16+k)*3+chan];
  const q=2*(k>>3)+((k%4)>>1);
  b.className=q===pairs[chosen][0]?'first':q===pairs[chosen][1]?'second':'';
  const s=(v-model.low[chan])/(model.high[chan]-model.low[chan])*2-1,t=Math.abs(s);
  const rgb=(s<0?[26,91,127]:[185,72,23]).map((v,i)=>Math.round(t*v+(1-t)*[239,243,241][i]));
  b.style.background='rgb('+rgb.join(',')+')';b.style.color=t>.61?'white':'#10202d';b.textContent=v.toFixed(2);
 }
 const target=bit(pairs[request][0])^bit(pairs[request][1]);
 const guess=Number(model.oracle[current*12+chosen]>=0),correct=guess===target;
 el('result').className=correct?'yes':'no';
 el('result').textContent=(correct?'Correct':'Error')+' · guessed '+(guess?'different':'same');
 el('details').textContent='Requested '+pairLabel(request)+' has '+(target?'different':'matching')+' stripes. '+
 (chosen===request?'Both addresses match.':(chosen>>1)===(request>>1)?'The order is reversed.':'The reader chose another pair.');
 let table='';
 for(const [index,value] of Object.entries(model.steps)){
  const r=value.result;
  table+='<tr class="'+(index===step?'selected':'')+'"><td>'+index+'</td><td>'+r.addresses+
    '</td><td>'+percent(r.sides.correct,15360)+'</td><td>'+percent(r.diagonals.correct,7680)+
    '</td><td>'+percent(r.whole,1920)+'</td></tr>';
 }
 el('scores').innerHTML=table;
}
el('board').onclick=e=>{
 const box=e.currentTarget.getBoundingClientRect();
 code^=1<<(Number(e.clientX>box.x+box.width/2)+2*Number(e.clientY>box.y+box.height/2));draw();
};
for(const id of ['arm','seed','scene','request','exchange','mask','channel','step'])el(id).onchange=draw;
for(const [id,delta] of [['prev',-1],['next',1]])el(id).onclick=()=>{
 el('scene').value=(+el('scene').value+120+delta)%120;draw();
};
el('reset').onclick=()=>{
 code=2;el('scene').value=0;el('step').value=512;el('seed').value=11402;el('arm').value='Contrast';
 el('request').value=0;el('mask').checked=false;el('exchange').checked=false;el('channel').value=1;draw();
};
draw();
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    dest = out/"comparison.html"
    dest.write_text(HTML.replace("__DATA__", export(out)))
    print(dest, dest.stat().st_size, "bytes")
