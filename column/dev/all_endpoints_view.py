"""C115. Offline comparison of two candidate lists with identical human requests."""
from argparse import ArgumentParser
from base64 import b64encode
import json
from pathlib import Path

import numpy as np

from check_cue_endpoints import ROUTES, SWAP


def pack(array, dtype="<f4"):
    return b64encode(array.astype(dtype).tobytes()).decode("ascii")


def greyscale(frames):
    return pack(np.rint((frames+1)*127.5), "uint8")


def replay(folder, key, summary, oracle):
    with np.load(folder/f"{key}_pred.npz") as archive:
        state = {}
        for step, report in summary["steps"].items():
            paths = archive[step+"_paths"]
            scores = archive[step+"_scores"]
            # Collapse six repetitions of each cue to one set of four scores per scene.
            raw = scores[:, :4, 0, :]
            np.testing.assert_array_equal(raw[:, np.asarray(ROUTES)], scores)
            route_scores = np.stack([scores[:, :, 0, a]+scores[:, :, 1, b] for a, b in ROUTES], -1)
            np.testing.assert_array_equal(route_scores.argmax(-1), paths)
            restricted = route_scores[:, :8, :8].argmax(-1)
            predicted = np.take_along_axis(oracle, paths[:, None, :]//2, axis=2)
            np.testing.assert_array_equal(predicted >= 0, archive[step+"_logits"] >= 0)
            np.testing.assert_array_equal(predicted[:, :, SWAP] >= 0, archive[step+"_damaged"] >= 0)
            state[step] = dict(raw=pack(raw), paths=pack(paths, "uint8"), restricted=pack(restricted, "uint8"),
                               metrics={k: v for k, v in report.items() if k != "groups"})
        return state


def export(out):
    report = json.loads((out/"summary.json").read_text())
    verified = json.loads((out/"run_verified.json").read_text())
    data = {}
    for split in ("fresh", "original"):
        sub = Path("fresh") if split == "fresh" else Path()
        split_data = {}
        for seed, keymap in (("11401", [2, 0, 3, 1]), ("11402", [3, 2, 0, 1])):
            with np.load(out/"Mask"/sub/f"{seed}_held.npz") as scenes:
                record = dict(keymap=keymap, positions=scenes["positions"].tolist(),
                              pixels=greyscale(scenes["bg"]), cues=greyscale(scenes["tiles"]), arms={})
            for arm in ("Contrast", "Linear"):
                key = seed+"_"+arm
                with np.load(out/"Mask"/sub/f"{key}_board.npz") as archive:
                    oracle = archive["oracle"][:, :, ::2]
                    plane = archive["plane"]
                    state = dict(oracle=pack(oracle), plane=pack(plane), low=plane.min((0, 1, 2)).tolist(),
                                 high=plane.max((0, 1, 2)).tolist())
                for mode in ("Mask", "All"):
                    if len(verified[key][split]["checks"][mode]) != 5:
                        raise ValueError("missing archived decisions")
                    state[mode] = replay(out/mode/sub, key, report[split][mode][seed][arm], oracle)
                record["arms"][arm] = state
            split_data[seed] = record
        data[split] = split_data
    return json.dumps(data, separators=(",", ":"))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>C115 · Which routes can compete?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172d3a;--quiet:#46606a;--bg:#f4f2ec;--green:#076555;--line:#ccd7d8;--red:#a3311e}
body{margin:0;background:var(--bg);font:16px/1.45 system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:1310px;margin:auto;padding:26px clamp(12px,3vw,40px) 50px}
header{border-top:3px solid var(--ink);padding:17px 0}
h1,h2,p{margin:0}h1{font:normal clamp(30px,4.4vw,58px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:8px 0}
h2{font-size:21px;letter-spacing:-.03em}
small{font-size:12px;text-transform:uppercase;letter-spacing:.12em;color:var(--green);font-weight:750}
p{max-width:84ch;color:var(--quiet)}header p{font-size:17px}
button,select,input{font:inherit;color:inherit;cursor:pointer;accent-color:var(--green)}
button,select{background:white;border:1px solid var(--line);padding:6px 10px;min-height:36px;border-radius:7px}
button:hover,select:hover{border-color:var(--green)}:focus-visible{outline:3px solid #d38c19}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green)}
.controls,.inline,label{display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.controls{gap:11px 17px;padding:13px 0 17px;border-top:1px solid var(--line);font-size:15px}
.cols{display:grid;grid-template-columns:.82fr 1fr 1fr;background:white;border:1px solid var(--line);border-radius:12px;overflow:hidden}
article{padding:18px;min-width:0}article+article{border-left:1px solid var(--line)}
article p,.hint{font-size:14px;line-height:1.5;margin:6px 0 10px}
article .intro{min-height:42px}
canvas{image-rendering:pixelated}#board{cursor:crosshair;width:100%;max-width:235px;display:block;margin:10px auto}
#request{width:100%;margin:8px 0 0}.inline{justify-content:center}
#bits button{padding:4px 5px;font-size:14px;min-width:18%}
.tiles{display:grid;grid-template-columns:58px 58px 1fr;align-items:center;gap:9px;margin:10px auto}
.tiles canvas{width:58px;height:58px}.tiles b{font-size:14px}
.choice{font-size:14px;display:flex;justify-content:center;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.choice input{width:16px;height:16px}
.plane{display:grid;grid-template-columns:repeat(4,1fr);gap:5px;padding:3px;max-width:233px;aspect-ratio:1;margin:13px auto}
.plane span{display:flex;align-items:center;justify-content:center;font:12px ui-monospace,monospace;border-radius:5px}
.plane .first{outline:3px solid #122431}
.plane .second{outline:3px dashed #122431}
.address{font-size:18px;display:flex;justify-content:space-between;gap:6px;flex-wrap:wrap;margin-top:6px;align-items:center}
.answer{font-weight:750}.yes{color:var(--green)}.no{color:var(--red)}
.ranking{display:grid;gap:4px}
.route{display:grid;grid-template-columns:74px 1fr 65px;align-items:center;font-size:13px}
.route b{height:12px;background:var(--line);border-radius:2px}
.route em{font:13px ui-monospace,monospace;text-align:right}
.winner{color:var(--green);font-weight:700}.winner b{background:var(--green)}
.muted{opacity:.48}.legend{display:flex;justify-content:space-between;border-top:1px solid var(--line);padding-top:8px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
td,th{padding:9px 5px;border-bottom:1px solid var(--line);white-space:nowrap}
th{font-weight:600;color:var(--quiet);font-size:13px}td:first-child,th:first-child{text-align:left}
.selected{background:#d8ede8}
.foot{display:grid;grid-template-columns:1.3fr 1fr;gap:32px;margin-top:22px}
.overflow{overflow:auto}details{margin-top:12px}summary{font-weight:600;cursor:pointer}
details p{font-size:14px;margin-top:9px}
@media(max-width:1100px){.cols{grid-template-columns:1fr 1fr}.cols article:first-child{grid-column:1/-1;border-bottom:1px solid var(--line);display:grid;grid-template-columns:1fr 1fr;gap:18px;align-items:center}.cols article:nth-child(2){border-left:0}.foot{grid-template-columns:1fr;gap:15px}.cols article:first-child #board{max-width:190px}}
@media(max-width:690px){.cols,.cols article:first-child,.foot{display:block}article+article{border-left:0;border-top:1px solid var(--line)}article{padding:14px}.foot>div{margin-bottom:18px}article .intro{min-height:auto}.controls{gap:9px}td,th{font-size:12px;padding:7px 3px}.tiles{max-width:320px}}
</style></head>
<body><main>
<header><small>C115 &nbsp; / &nbsp; Visual routing &nbsp; · &nbsp; Matched replay</small>
<h1>Which routes can compete?</h1>
<p>Both readers practiced on the same side questions. Only one could choose diagonal pairs during practice. Give them a request and compare the addresses they select.</p></header>
<div class="controls">
<label>Scenes <select id="split"><option value="fresh">Fresh</option><option value="original">C114</option></select></label>
<label>Start <select id="seed"><option>11402</option><option>11401</option></select></label>
<label>Sender <select id="arm"><option>Contrast</option><option>Linear</option></select></label>
<label>Update <select id="step"><option>0</option><option>16</option><option>64</option><option>256</option><option selected>512</option></select></label>
<div class="inline"><button id="prev" aria-label="Previous scene">←</button><label>Scene <select id="scene"></select></label>
<button id="next" aria-label="Next scene">→</button></div>
<button id="reset">First example</button>
</div>
<section class="cols">
<article><div><small>One shared input</small><h2>Board and cues</h2>
<select id="request" aria-label="Requested ordered pair"></select>
<div class="tiles"><canvas id="cue0" width="16" height="16"></canvas><canvas id="cue1" width="16" height="16"></canvas><b id="meaning"></b></div>
<p>The cues name two corners. The white boxes show the requested markers. The target is “different” when their top stripes disagree.</p>
<div class="inline"><label><input id="swap" type="checkbox"> Exchange cue tiles for another pair</label></div>
</div><div><canvas width="400" height="400" id="board" aria-label="Marker board"></canvas>
<div id="bits" class="inline"></div><p id="truth"></p></div>
</article>
<article id="Mask"></article><article id="All"></article>
</section>
<div class="choice" style="margin-top:14px"><label>Plane channel <select id="channel"><option>1</option><option>2</option><option>3</option></select></label>
<label><input id="limit" type="checkbox"> Limit both to sides at test</label></div>
<p class="hint" style="max-width:none;text-align:center">Solid and dashed outlines show each reader’s selected groups. Each group contains four messages from the frozen visual plane.</p>
<div class="foot">
<div><h2>Accuracy with all routes open</h2>
<div class="overflow"><table><thead><tr><th>Update</th><th>Mask sides</th><th>All sides</th><th>Mask diagonals</th><th>All diagonals</th></tr></thead><tbody id="history"></tbody></table></div>
<p class="hint">Each update has 15,360 side answers and 7,680 diagonal answers. The table uses the original cues and all six possible pairs regardless of the switches above.</p></div>
<div><h2>Did the right cue matter?</h2><div id="audit"></div>
<details><summary>How to read the replay</summary>
<p>Each model learns a score for each possible corner from each tile. Add the two scores for each ordered pair and read the winning pair. The bars show the better order of each pair. A value of zero is the best available score. Longer bars mean a closer competitor.</p>
<p>All values come from saved checkpoints. Limiting the choices is a diagnostic on side questions only. Swapping replaces the cues with those for the complementary pair while preserving the original target. The blue and orange ends of each plane scale are the smallest and largest held values for that channel.</p>
<p>All four corners, grouping into patches, the two-tile input, the set of candidate routes and a trained comparison cell are given. No diagonal request was practiced. All could evaluate the frozen reader on diagonal pairs during training.</p>
</details></div>
</div></main><script>
const db=__DATA__,el=id=>document.getElementById(id),modes=['Mask','All'];
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)),floats=s=>new Float32Array(bytes(s).buffer);
const pairs=[[0,1],[1,0],[2,3],[3,2],[0,2],[2,0],[1,3],[3,1],[0,3],[3,0],[2,1],[1,2]];
const corners=['NW','NE','SW','SE'],names=['Top','Bottom','Left','Right','Diagonal','Diagonal'];
const pairLabel=i=>pairs[i].map(k=>corners[k]).join(' → ');
const pct=(n,d)=>(100*n/d).toFixed(n===d?0:1)+'%';
for(const set of Object.values(db))for(const data of Object.values(set)){
 data.pixels=bytes(data.pixels);data.cues=bytes(data.cues);
 for(const arm of Object.values(data.arms)){
  arm.plane=floats(arm.plane);arm.oracle=floats(arm.oracle);
  for(const mode of modes)for(const record of Object.values(arm[mode])){
   record.paths=bytes(record.paths);record.raw=floats(record.raw);record.restricted=bytes(record.restricted);
  }
 }
}
let code=2;
const bit=k=>(code>>k)&1;
for(let i=0;i<120;i++)el('scene').add(new Option(i+1,i));
for(let k=0;k<12;k++)el('request').add(new Option(names[k>>1]+' · '+pairLabel(k),k));
for(let k=0;k<4;k++){
 const b=document.createElement('button');b.onclick=()=>{code^=1<<k;draw()};
 b.setAttribute('aria-label','Flip '+corners[k]);el('bits').append(b);
}
function renderPixels(ctx,array,offset,n,scale){
 for(let i=0;i<n*n;i++){
  const v=array[offset+i];ctx.fillStyle='rgb('+v+','+v+','+v+')';
  ctx.fillRect(i%n*scale,Math.floor(i/n)*scale,scale,scale);
 }
}
function renderBoard(data,scene,request,shown){
 const ctx=el('board').getContext('2d');renderPixels(ctx,data.pixels,scene*1600,40,10);
 for(let k=0;k<4;k++){
  const [dy,dx]=data.positions[scene][k],x=10*(8+16*(k%2)+dx),y=10*(8+16*(k>>1)+dy);
  for(let h=0;h<2;h++){
   ctx.fillStyle=(bit(k)^h)?'#000':'#fff';ctx.fillRect(x,y+h*20,40,20);
  }
  if(pairs[request].includes(k)){ctx.lineWidth=4;ctx.strokeStyle='#fff';ctx.strokeRect(x-10,y-10,60,60)}
  ctx.fillStyle='rgba(0,0,0,.58)';ctx.fillRect(k%2?334:10,k<2?10:355,56,34);
  ctx.fillStyle='#fff';ctx.font='bold 20px system-ui';ctx.fillText(corners[k],k%2?344:20,k<2?35:380);
  const btn=el('bits').children[k];btn.textContent=corners[k]+' '+bit(k);
  btn.setAttribute('aria-pressed',Boolean(bit(k)));
 }
 for(let i=0;i<2;i++){
  const symbol=data.keymap[pairs[shown][i]];
  renderPixels(el('cue'+i).getContext('2d'),data.cues,(scene*4+symbol)*256,16,1);
 }
 el('meaning').textContent=pairLabel(shown);
}
function renderReader(model,mode,step,scene,shown,target){
 const record=model[mode][step],limited=el('limit').checked;
 const id=limited?record.restricted[scene*8+shown]:record.paths[scene*12+shown];
 const current=scene*16+code,chan=+el('channel').value-1;
 const guess=Number(model.oracle[current*6+(id>>1)]>=0),ok=guess===target;
 const allowed=mode==='Mask'?'4 sides':'4 sides + 2 diagonals';
 const intro=mode==='Mask'?'Only the four sides competed during training.':'All six pairs competed, still using only side answers.';
 let html='<small>'+mode+' &nbsp; / &nbsp; '+allowed+'</small><h2>Read '+pairLabel(id)+'</h2><p class="intro">'+intro+'</p><div class="plane">';
 for(let k=0;k<16;k++){
  const value=model.plane[(current*16+k)*3+chan];
  const q=2*(k>>3)+((k%4)>>1),kind=q===pairs[id][0]?'first':q===pairs[id][1]?'second':'';
  const s=(value-model.low[chan])/(model.high[chan]-model.low[chan])*2-1,t=Math.abs(s);
  const rgb=(s<0?[26,91,127]:[185,72,23]).map((v,i)=>Math.round(t*v+(1-t)*[239,243,241][i]));
  html+='<span class="'+kind+'" style="background:rgb('+rgb.join(',')+');color:'+(t>.61?'white':'#10202d')+'">'+value.toFixed(2)+'</span>';
 }
 html+='</div><div class="address"><b class="answer '+(ok?'yes':'no')+'">'+(ok?'Correct':'Error')+' · '+(guess?'different':'same')+'</b></div>';
 html+='<p class="legend"><b>Best order per pair</b><span>Score gap</span></p><div class="ranking">';
 const score=pairs.map(([a,b])=>Math.fround(record.raw[scene*16+4*pairs[shown][0]+a]+record.raw[scene*16+4*pairs[shown][1]+b]));
 let rows=[];
 for(let j=0;j<12;j+=2){
  const k=score[j]>=score[j+1]?j:j+1;
  rows.push({k,gap:score[id]-score[k],visible:!limited||j<8});
 }
 rows.sort((a,b)=>Number(b.visible)-Number(a.visible)||a.gap-b.gap);
 for(const row of rows){
  const {k,gap,visible}=row;
  const style=!visible?'muted':k===id?'winner':'';
  const length=visible?Math.max(1,100/(1+gap)):0;
  let value=k===id?'Best':gap===0?'Tie':gap<.005?gap.toPrecision(2):gap.toFixed(2);
  html+='<div class="route '+style+'"><span>'+pairLabel(k)+'</span><b style="width:'+length+'%"></b><em>'+(visible?value:'Off')+'</em></div>';
 }
 el(mode).innerHTML=html+'</div>';
}
function draw(){
 const step=el('step').value,scene=+el('scene').value;
 const data=db[el('split').value][el('seed').value],model=data.arms[el('arm').value];
 const request=+el('request').value,shown=el('swap').checked?request^2:request;
 el('limit').disabled=request>=8;if(request>=8)el('limit').checked=false;
 renderBoard(data,scene,request,shown);
 const goal=bit(pairs[request][0])^bit(pairs[request][1]);
 el('truth').textContent='Target for '+pairLabel(request)+' is '+(goal?'different':'same')+'. Click a corner to flip its marker.';
 for(const mode of modes)renderReader(model,mode,step,scene,shown,goal);
 let table='';
 for(const k of Object.keys(model.All)){
  table+='<tr class="'+(step===k?'selected':'')+'"><td>'+k+'</td>';
  for(const name of ['sides','diagonals'])for(const mode of modes){
   const r=model[mode][k].metrics[name];table+='<td>'+pct(r.correct,r.total)+'</td>';
  }
  table+='</tr>';
 }
 el('history').innerHTML=table;
 let text='';
 for(const mode of modes){
  const m=model[mode][step].metrics,r=m.diagonals;
  text+='<p class="hint"><b>'+mode+'</b> recovered '+m.addresses+' of 480 individual addresses. On diagonal requests it changed '+r.changes.toLocaleString('en-US')+
    ' of 3,840 answers that should flip. It retained '+r.unchanged.toLocaleString('en-US')+' of 3,840 that should stay the same.</p>';
 }
 el('audit').innerHTML=text;
}
el('board').onclick=e=>{
 const box=e.currentTarget.getBoundingClientRect();
 code^=1<<(Number(e.clientX>box.x+box.width/2)+2*Number(e.clientY>box.y+box.height/2));draw();
};
for(const id of ['arm','seed','scene','request','swap','limit','channel','step','split'])el(id).onchange=draw;
for(const [id,delta] of [['prev',-1],['next',1]])el(id).onclick=()=>{
 el('scene').value=(+el('scene').value+120+delta)%120;draw();
};
el('reset').onclick=()=>{
 code=2;el('scene').value=0;el('step').value=512;el('seed').value=11402;el('arm').value='Contrast';
 el('request').value=0;el('limit').checked=false;el('swap').checked=false;el('channel').value=1;el('split').value='fresh';draw();
};
draw();
</script></body></html>"""


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    dest = out/"comparison.html"
    dest.write_text(HTML.replace("__DATA__", export(out)))
    print(dest, dest.stat().st_size, "bytes")
