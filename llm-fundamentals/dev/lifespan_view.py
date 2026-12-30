"""Optional offline F442 view. Only display statistics that passed the CPU recount."""
import json
from pathlib import Path
import sys

from audit257 import digest, load

PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F442 · Reading the same messages over time</title>
<style>
:root{--ink:#182e34;--soft:#556a71;--rule:#cfdad8;--green:#035e4b;--red:#9e3e14}
*{box-sizing:border-box}
body{margin:auto;max-width:1220px;padding:30px 24px 48px;background:#f4f6f3;color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 10px}h1{font:600 clamp(28px,4vw,40px)/1.15 Georgia,serif;letter-spacing:-.02em}
h2{font-size:22px;margin-top:22px}.label{color:var(--green);font-weight:700;font-size:13px;letter-spacing:.09em}
p{max-width:84ch;color:var(--soft)}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:8px 16px;margin:15px 0}
.controls label{font-weight:650;display:flex;align-items:center;cursor:pointer;gap:7px}
input{margin:0;cursor:pointer;width:17px;height:17px}select{font:inherit;padding:6px 11px;border:1px solid var(--rule);border-radius:5px;color:var(--ink);background:#fff}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
article,.table{border:1px solid var(--rule);background:white;border-radius:8px}
article{padding:12px 16px 6px}article header{display:flex;justify-content:space-between;align-items:baseline}
small,footer{font-size:13px;color:var(--soft)}footer{margin:12px 0}
svg{width:100%;display:block;font:12px system-ui,sans-serif;color:var(--soft)}
svg text{fill:currentColor}.table{overflow:auto}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
td,th{padding:11px 12px;border-bottom:1px solid #e3e9e8}
th{font-size:13px;color:var(--soft);font-weight:600}tr:last-child td{border-bottom:none}
td:first-child,th:first-child{text-align:left;font-weight:650}td:last-child,th:last-child{border-left:1px solid var(--rule)}
.bad{color:var(--red);background:#fff1e9}.below{color:var(--red);font-weight:bold}.na{color:#869591}
@media(max-width:960px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:600px){.grid{grid-template-columns:minmax(0,1fr)}body{padding:20px 12px}}
</style>
<header>
<p class="label">F442 &nbsp; / &nbsp; TINYSTORIES &nbsp; / &nbsp; 2,048 MESSAGES</p>
<h1>Can a changing reader still read its past?</h1>
<p>Each chart follows one set of saved messages as the reader learns. Only exact matches on all 64 subwords count. G2 is the shared starting reader. G3, G4 and G5 add 6,000 updates each.</p>
</header>
<div id="paths" class="controls" aria-label="Visible practice paths"></div>
<div id="charts" class="grid"></div>
<footer>The dashed line marks the 85% floor. Markers at the same reading date are offset for legibility. Hover over a point to read its count. G0 to G2 used identical messages across paths. Later messages were written separately on each path using the same text.</footer>
<section>
<h2>Inspect one reading date</h2>
<div class="controls">
<label>Reader <select id="when"><option value="5">G5</option><option value="4">G4</option><option value="3">G3</option></select></label>
<label>Saved messages <select id="which"><option value="rate">Exact matches (%)</option><option value="exact">Exact matches</option><option value="lost">Lost since reference</option><option value="repaired">Repaired since reference</option></select></label>
</div>
<div class="table"><table id="detail"></table></div>
<footer>G0 through G2 use the starting reader as reference. Later dates use their own first read. A dash means unavailable. A highlighted rate is below its floor. Order means entire four-piece sequences correct out of 8,192, shown as percentages. Storage covers distinct saved practice trees for the selected stage.</footer>
</section>
<p>First uses the original writer. Latest uses the previous one. Bookends splits practice between those two. Rotate uses two at a time and cycles through all earlier writers. All paths practice on current text.</p>
<p id="summary"></p>
<script>
const report=__VERIFIED__, colors={First:"#1b6398", Latest:"#ba4e1b", Bookends:"#09735d", Rotate:"#7346a1"};
const get=id=>document.getElementById(id), entries=Object.entries(colors);
const name=(arm,stage)=>arm+"G"+stage;
function stats(arm,stage){
  if(stage===2) return report.start;
  return report.stages[name(arm,stage)]?.metrics;
}
get("paths").innerHTML=entries.map(([arm,color])=>
  '<label style="color:'+color+'"><input type="checkbox" checked id="'+arm+'" style="accent-color:'+color+'">'+arm+'</label>').join("");
get("summary").textContent="Durability across stages · "+entries.map(([arm])=>arm+" "+report.paths[arm].status).join(" · ");
const rates=Object.values(report.stages).map(d=>d.minimum/20.48);
const bottom=Math.max(0,Math.min(75,5*Math.floor(Math.min(...rates)/5)-5));
function plot(j){
  const x=i=>52+84*(i-2), y=v=>17+124*(100-v)/(100-bottom);
  const written="G"+j;
  let svg="";
  for(let tick=100;tick>=bottom;tick-=bottom>=70?5:10){
    svg+='<text x="36" y="'+(y(tick)+4)+'" text-anchor="end">'+tick+'%</text><path d="M45 '+y(tick)+'h272" stroke="#e2e9e8"/>';
  }
  svg+='<path d="M45 '+y(85)+'h272" stroke="#a48763" stroke-dasharray="4 4"/>';
  for(let i=2;i<=5;i++){
    svg+='<text x="'+x(i)+'" y="161" text-anchor="middle">G'+i+'</text>';
  }
  entries.forEach(([arm,color],series)=>{
    if(!get(arm).checked) return;
    let line="", points="";
    for(let i=Math.max(2,j);i<=5;i++){
      const value=stats(arm,i)?.[written]?.exact;
      if(value===undefined) continue;
      const rate=value/20.48;
      const plotX=x(i)+(i===2?0:(series-1.5)*10);
      line+=plotX+","+y(rate)+" ";
      const title=arm+" · Reader G"+i+" · "+value+" / 2048 ("+rate.toFixed(2)+"%)";
      points+='<circle cx="'+plotX+'" cy="'+y(rate)+'" r="4.8" stroke="white" stroke-width="1.4" fill="'+color+'"><title>'+title+'</title></circle>';
    }
    svg+='<polyline points="'+line+'" stroke="'+color+'" stroke-width="2.6" fill="none"/>'+points;
  });
  const description=["Original","First continuation","Shared start","New by path","New by path","New by path"][j];
  return '<article><header><b>Written at '+written+'</b><small>'+description+'</small></header><svg viewBox="0 0 336 172" aria-label="Whole passage accuracy from '+written+'">'+svg+'</svg></article>';
}
function draw(){get("charts").innerHTML=Array.from({length:6},(_,j)=>plot(j)).join("");}
function table(){
  const stage=Number(get("when").value), mode=get("which").value;
  let body='<thead><tr><th>Practice</th><th>G0</th><th>G1</th><th>G2</th><th>G3</th><th>G4</th><th>G5</th><th>16-ID order</th><th>32-ID order</th><th>Tree storage</th></tr></thead><tbody>';
  const blank='<td class="na">—</td>';
  entries.forEach(([arm,color],series)=>{
    const key=name(arm,stage), data=stats(arm,stage);
    body+='<tr><td style="color:'+color+'">'+arm+'</td>';
    for(let j=0;j<=5;j++){
      const cell=data?.["G"+j];
      if(!cell || (mode!=="rate" && cell[mode]===undefined)){body+=blank; continue;}
      const val=mode==="rate"?(cell.exact/20.48).toFixed(2):cell[mode];
      body+='<td class="'+(mode==="rate" && val<85?"bad":"")+'">'+val+'</td>';
    }
    for(const kind of ["Short","Long"]){
      if(!data){body+=blank;continue;}
      const pct=data[kind].exact/81.92;
      body+='<td class="'+(pct<(kind==="Short"?45:40)?"bad":"")+'">'+pct.toFixed(2)+'%</td>';
    }
    const storage=report.training[key]?.storage;
    body+=(!storage?blank:'<td>'+(storage.disk/1048576).toFixed(1)+' MiB</td>')+'</tr>';
  });
  get("detail").innerHTML=body+"</tbody>";
}
get("paths").onchange=draw;
get("when").onchange=table;
get("which").onchange=table;
draw();table();
</script>
</html>'''


def render(result):
    payload = {k: result[k] for k in ('stages', 'start', 'paths')}
    payload['training'] = {k: dict(storage=v['storage']) for k, v in result['training'].items()}
    raw = json.dumps(payload, allow_nan=False).replace('<', r'\u003c')
    return PAGE.replace('__VERIFIED__', raw)


def main(out):
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    (out/'retention.html').write_text(render(r), encoding='utf-8')


if __name__ == '__main__':
    assert __debug__
    main(Path(sys.argv[1]))
