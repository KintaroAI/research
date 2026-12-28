"""Offline comparison of rules applied to identical resident slots in C62."""
import json


def page(data):
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C62 · Voting age</title>
<style>
*{box-sizing:border-box}body{max-width:980px;margin:4vh auto;padding:0 13px;
font:16px/1.5 system-ui;font-variant-numeric:tabular-nums;color:#173448;background:#f2f5f6}
header{font-size:13px;color:#116963;font-weight:720;letter-spacing:.1em}
h1{font:600 clamp(29px,5vw,46px)/1.13 Georgia;letter-spacing:-.035em;margin:.3em 0}
h2{font-size:19px;margin:0 0 7px}p{max-width:83ch;margin:8px 0}
article{padding:18px;background:white;border:1px solid #d4dee1;border-radius:14px;margin:14px 0}
article p,.muted{font-size:14px;color:#445e66}
label{display:inline-flex;gap:8px;align-items:center;margin-right:12px;font-weight:650}
select,input,button{font:inherit;color:inherit;cursor:pointer}
select,button{background:white;border:1px solid #9fb9b4;padding:6px 8px;border-radius:7px;margin:4px 0}
select:hover,button:hover{background:#eaf6f1}button:disabled{opacity:.5;cursor:default}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
th,td{padding:6px 3px;border-bottom:1px solid #d9e1e5}th:first-child{text-align:left}
thead th{color:#486866;font-weight:550}.on{background:#e3f3f0}
.legend,.seek{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;font-size:14px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.both{background:#214e60}.gain{background:#1b9e77}.loss{background:#db623a}.miss{background:#d9e3e8}
.row{display:grid;grid-template-columns:2.6em minmax(0,1fr);align-items:center;margin:10px 0}
.strip{display:grid;grid-template-columns:repeat(80,minmax(0,1fr));gap:1px}
.strip button{border:none;min-width:0;padding:0;height:24px;border-radius:2px;margin:0}
.strip button.selected,.strip button:hover{outline:2px solid #101a24;outline-offset:0;z-index:1}
input{flex:1;min-width:100px;accent-color:#19756d}.seek b{min-width:5.6em}
.grid{display:grid;gap:18px;grid-template-columns:1fr 1fr}
@media(max-width:820px){.grid{display:block}.grid h2{margin-top:15px}}
@media(max-width:530px){body{padding:0 9px}article{padding:12px 9px}
table,.legend{font-size:12px}td,th{padding:5px 1px}label,button{font-size:14px}
.row{grid-template-columns:1.3em minmax(0,1fr)}.seek{gap:4px}}
</style>
<header>LEARNING CELLS &nbsp; / &nbsp; C62</header>
<h1>Is a new winner ready to answer?</h1>
<p>Ordinary lets every resident compete. Mature waits for 64 observations, falling back
to Ordinary if none qualify. Mask averages every random subset with the same number of
eligible candidates. All three use identical learned slots.</p>
<label>Seed <select id="seed"></select></label>
<label>Bank <select id="arm"></select></label>
<span id="source" class="muted"></span>
<article><h2>Transfer over 80 checkpoints</h2>
<p>Each of 320 votes supplies 384 transfer answers. Raw counts correct buttons.
Credit requires the exact spelling too. Aligned counts votes with the right length and effect.</p>
<div id="totals"></div>
<p id="impact"></p></article>
<article><h2>What changes when younger slots sit out?</h2>
<p>Each mark covers one cue at one checkpoint. Color compares exact spelling.
Choose a cue and trial to inspect the alternatives.</p>
<div class="legend"><span><i class="both"></i>Both right</span>
<span><i class="gain"></i>Mature only</span><span><i class="loss"></i>Ordinary only</span>
<span><i class="miss"></i>Neither</span></div>
<div id="lines"></div>
<div class="seek"><label>Cue <select id="cue"></select></label>
<button id="prev" aria-label="Earlier">−16</button><input id="trial" aria-label="Trial" type="range"
min="16" max="1280" step="16" value="640"><button id="next" aria-label="Later">+16</button><b id="at"></b></div>
<div class="grid" aria-live="polite"><div>
<h2 id="heading"></h2><div id="vote"></div><p id="pool"></p>
</div><div><h2>First exact win by trial</h2><div id="first"></div>
<p>A dash means the target spelling never won. Gains and losses count checkpoints where
only Mature or only Ordinary chose that spelling.</p></div></div>
</article>
<article><h2>Four checkpoint tests</h2>
<p>Credited answers out of 1,536 across all cues. Select a test to inspect the vote.</p>
<div id="cuts"></div></article>
<script>
const data=DATA, el=id=>document.getElementById(id), names=['Ordinary','Mature','Mask'];
for(const d of data)el('seed').add(new Option(d.seed,d.seed));
for(const n of Object.keys(data[0].arms))el('arm').add(new Option(n,n));
for(const n of Object.keys(data[0].cues))el('cue').add(new Option(n,n));
el('arm').value='Early';
const fmt=x=>Number.isInteger(x)?String(x):x.toFixed(2);
function table(id,cols,rows){
 el(id).innerHTML='<table><thead><tr>'+cols.map(x=>'<th scope="col">'+x+'</th>').join('')+
 '</tr></thead><tbody>'+rows.map(([on,head,...cells])=>'<tr class="'+(on?'on':'')+'"><th scope="row">'+head+
 '</th>'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function flag(r,target){
 return r.Ordinary===target?(r.Mature===target?'both':'loss'):(r.Mature===target?'gain':'miss');
}
function draw(){
 const d=data[+el('seed').value], a=el('arm').value, b=d.arms[a], c=el('cue').value;
 const cues=Object.entries(d.cues), trial=+el('trial').value, index=trial/16-1;
 el('source').textContent=d.seed<4?'C60 replay':'New exploration draws';
 table('totals',['Rule','Exact','Aligned','Raw','Credit'],names.map(n=>{
 const r=b.scores[n];return [n==='Mature',n,...[r.exact,r.aligned,r.transfer,r.credit].map(fmt)]}));
 el('impact').textContent='Mature gained '+b.gains+' votes and lost '+b.losses+
 ', including '+b.delayed+' before its first win for the cue. It fell back '+b.fallback+' times.';
 el('lines').innerHTML=cues.map(([k,r])=>'<div class="row"><b>'+k+'</b><div class="strip">'+
 r.arms[a].history.map((v,i)=>{
 const label=k+' at '+(i+1)*16+' · '+v.Ordinary+' / '+v.Mature;
 return '<button class="'+flag(v,r.target)+(i===index?' selected':'')+
 '" title="'+label+'" aria-label="'+label+'" data-cue="'+k+'" data-step="'+(i+1)*16+'"></button>';
 }).join('')+'</div></div>').join('');
 el('at').textContent='Trial '+trial;el('prev').disabled=trial===16;el('next').disabled=trial===1280;
 const q=d.cues[c], v=q.arms[a].history[index];
 el('heading').textContent='Cue '+c+' · target '+q.target;
 const rows=names.slice(0,2).map(n=>{
 const s=q.scores[v[n]];return [n==='Mature',n,v[n],n==='Ordinary'?v.original_age:v.chosen_age,s.transfer,s.credit];
 });
 const avg=k=>fmt(v.Mask.reduce((sum,w)=>sum+q.scores[w][k],0)/v.Mask.length);
 rows.push([false,'Mask','—','—',avg('transfer'),avg('credit')]);
 table('vote',['Rule','Word','Age','Raw','Credit'],rows);
 el('pool').textContent=(v.eligible?v.eligible+' of '+v.slots+' eligible':'Fallback to all '+v.slots)+
 '. The matched masks selected '+v.Mask.join(', ')+'.';
 table('first',['Cue','Ordinary','Mature','Gains','Losses'],cues.map(([k,r])=>{
 const m=r.arms[a];return [k===c,k,m.first.Ordinary||'—',m.first.Mature||'—',m.gains,m.losses]}));
 table('cuts',['Trial',...names],Object.entries(b.tests).map(([t,r])=>[+t===trial,
 '<button data-t="'+t+'">'+t+'</button>',...names.map(n=>fmt(r[n].credit))]));
}
el('lines').onclick=e=>{const d=e.target.dataset;if(d.cue){el('cue').value=d.cue;el('trial').value=d.step;draw()}};
el('cuts').onclick=e=>{if(e.target.dataset.t){el('trial').value=e.target.dataset.t;draw()}};
el('prev').onclick=()=>{el('trial').stepDown();draw()};
el('next').onclick=()=>{el('trial').stepUp();draw()};
el('trial').oninput=draw;document.querySelectorAll('select').forEach(s=>s.onchange=draw);draw();
</script></html>
""".replace('DATA', json.dumps(data, separators=(',', ':')))
