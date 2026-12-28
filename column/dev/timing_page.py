"""Self-contained guide to the C59 paired comparisons."""
import json


def page(result):
    return """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C59 · Practice timing</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:3vh 14px 6vh;max-width:1020px;background:#f2f4f0;color:#173e42;
font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
header{font-size:13px;letter-spacing:.1em;font-weight:750;color:#156b65}
h1{font:600 clamp(30px,5vw,50px)/1.1 Georgia,serif;letter-spacing:-.035em;margin:.35em 0}
h2{font-size:19px;line-height:1.3;margin:0 0 8px}p{margin:.5em 0;max-width:80ch}
article{background:white;padding:18px;border-radius:14px;border:1px solid #d5dfdc;margin-top:14px}
article p{font-size:14px;color:#435658}
label{display:inline-flex;align-items:center;gap:8px;margin:5px 12px 4px 0;font-weight:600}
select{font:inherit;color:inherit;background:white;border:1px solid #9fb9b4;border-radius:7px;padding:6px}
table{width:100%;border-collapse:collapse;text-align:right;margin:9px 0;font-size:14px}
td,th{border-bottom:1px solid #e0e7e4;padding:6px 4px}
th:first-child{text-align:left}
thead th{color:#486866;font-weight:550}tbody tr.active{background:#e6f5ef}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.bar{display:flex;height:12px;border-radius:4px;overflow:hidden;margin:5px 0 8px}
.legend{display:grid;grid-template-columns:1fr 1fr;gap:5px 12px;font-size:14px}
.legend div{display:flex;align-items:center;gap:5px}
.legend b{margin-left:auto}.legend i{width:9px;height:9px;border-radius:50%;flex-shrink:0}
.both{background:#176965}.early{background:#eaa748}.random{background:#797bbd}.neither{background:#ccdadb}
@media(max-width:840px){.grid{display:block}}
@media(max-width:510px){body{padding:18px 9px}article{padding:12px 9px}
td,th{padding:5px 1px}table,.legend{font-size:12px}.legend{gap:5px 7px}label{font-size:14px;margin-right:6px}}
</style>
<header>LEARNING CELLS &nbsp; / &nbsp; C59</header>
<h1>How long does an early lead last?</h1>
<p>Periodic seeks disagreement three times, then takes a random scene. Early uses that schedule
for the first 64 steps and Late for the last 64. All other choices are random.</p>
<label>Seed <select id="seed"><option>44</option><option>45</option></select></label>
<label>Steps <select id="step"></select></label>
<label>Inspect <select id="policy"></select></label>
<main aria-live="polite">
<article>
<h2>Four policies on the same 4,096 scenes</h2>
<p>Lower Brier is better. Right counts correct pairs. Won and Missed count disagreements with
Random where just one policy was right. Lost and New compare the selected policy with itself
at the previous checkpoint.</p>
<div id="scores"></div>
<p id="cost"></p>
</article>
<div class="grid">
<article><h2>Who caught up after step 64?</h2>
<p>Start with the cases that only one of Early and Random got right at 64.
Follow each set on later tests. Continuous means its original winner got the pair right
at every scored checkpoint from 64.</p>
<div id="cases"></div></article>
<article><h2 id="pattern"></h2>
<p>Practice counts chosen labels. Bars show the fraction of correct predictions on the test set.</p>
<div id="local"></div></article>
</div>
<article><h2 id="timeline"></h2>
<p>Differences from Random. Positive pairs and negative Brier favor the selected policy.</p>
<div id="history"></div></article>
</main>
<script>
const data=DATA, el=id=>document.getElementById(id);
const seed=el('seed'), step=el('step'), policy=el('policy');
for(const k of Object.keys(data.seeds[0].runs.Random)) step.add(new Option(k,k));
for(const k of Object.keys(data.seeds[0].runs)) policy.add(new Option(k,k));
policy.value='Early';step.value='4096';
const signed=n=>(n>0?'+':'')+n;
function table(id,columns,rows){
  const head=columns.map(x=>'<th scope="col">'+x+'</th>').join('');
  const body=rows.map(([title,mark,...cells])=>'<tr class="'+(mark?'active':'')+'"><th scope="row">'+title+
    '</th>'+cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('');
  el(id).innerHTML='<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>';
}
function show(){
  const {runs,cohorts}=data.seeds[seed.selectedIndex], k=step.value, name=policy.value, m=runs[name][k];
  table('scores',['Policy','Brier','Right','Won','Missed','Lost','New'],Object.entries(runs).map(([n,v])=>{
    const r=v[k];return [n,n===name,r.brier.toFixed(5),r.correct,r.won,r.missed,r.lost,r.gained];
  }));
  el('cost').textContent=name+' made '+m.guided+' guided choices and picked a different scene from Random '+m.changed+' times.';
  let text='';
  for(const n of ['Early','Random']){
    const count=cohorts['64'][n][n.toLowerCase()], r=cohorts[k]?.[n];
    if(!r){text='<p>Choose step 64 or later to follow these cases.</p>';break}
    const outcomes={both:'Both',early:'Early only',random:'Random only',neither:'Neither'};
    let bar='',legend='';
    for(const [key,label] of Object.entries(outcomes)){
      bar+='<span class="'+key+'" style="width:'+100*r[key]/count+'%"></span>';
      legend+='<div><i class="'+key+'"></i>'+label+'<b>'+r[key]+'</b></div>';
    }
    text+='<p><strong>'+n+' alone at 64 · '+count+'</strong> &nbsp; Continuous '+r.continuous+'</p>'+
          '<div class="bar">'+bar+'</div><div class="legend">'+legend+'</div>';
  }
  el('cases').innerHTML=text;
  el('pattern').textContent=name+' by pattern';
  let rows=[];
  for(let s=0;s<2;s++)for(let c=0;c<4;c++){
    const good=m.hits[s][c], total=m.totals[s][c], percent=100*good/total;
    rows.push([['Left ','Right '][s]+c,false,m.practice[s][c],good+' / '+total,
      '<div style="background:linear-gradient(to right,#cdeae4 '+percent+'%,transparent '+percent+'%)">'+percent.toFixed(2)+'%</div>']);
  }
  table('local',['Pattern','Practice','Right','Accuracy'],rows);
  el('timeline').textContent=name+' over time';
  table('history',['Step','Guided','Changed','Δ pairs','Δ Brier'],Object.entries(runs[name]).map(([t,r])=>
    [t,t===k,r.guided,r.changed,signed(r.correct-runs.Random[t].correct),signed((r.brier-runs.Random[t].brier).toFixed(6))]));
}
seed.onchange=step.onchange=policy.onchange=show;show();
</script></html>
""".replace('DATA', json.dumps(result, separators=(',', ':')))
