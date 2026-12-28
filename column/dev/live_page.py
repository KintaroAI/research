"""Offline reader for C58 snapshots."""
import json
from copy import deepcopy


def page(data,choices):
    data=deepcopy(data)
    for row,traces in zip(data,choices,strict=True):
        for policy,run in row['runs'].items():
            for k,record in run.items():
                record['different']=sum(s['chosen']!=b['chosen'] for s,b in zip(
                    traces[policy][:int(k)],traces['Shared'][:int(k)],strict=True))
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C58 · Which scenes should count?</title>
<style>
*{box-sizing:border-box}body{max-width:1080px;margin:4vh auto;padding:0 12px;font:16px/1.5 system-ui;
color:#102e42;background:#f2f5f4;font-variant-numeric:tabular-nums}
header{font-weight:bold;font-size:13px;color:#106b60;letter-spacing:.1em}
h1{font-size:clamp(25px,4vw,42px);line-height:1.13;letter-spacing:-.04em;margin:12px 0}
h2{font-size:20px;margin:0}main{display:grid;gap:14px;grid-template-columns:1fr 1fr}
article,select{padding:14px;background:white;border-radius:12px;border:1px solid #d2dcdc}
select{font:inherit;font-weight:600;color:inherit;padding:9px;margin-bottom:15px}
table{border-collapse:collapse;width:100%;text-align:right;margin:12px 0;font-size:14px}
th,td{border-bottom:1px solid #dce5e9;padding:5px}th:first-child,td:first-child{text-align:left}
td[style]{background:linear-gradient(to right,#dcf1e9 var(--hit),transparent var(--hit))}
@media(max-width:830px){main{grid-template-columns:1fr}}
@media(max-width:425px){table{font-size:12px}td,th{padding:5px 1px}article{padding:9px}}
</style>
<header>C58 · LEARNING CELLS</header>
<h1>Better questions or better answers?</h1>
<p>Shared seeks disagreement. Corrected first adjusts each vote for how often the cell saw that label. Periodic replaces every fourth Shared choice with a random one. Random ignores disagreement.</p>
<p>Compare two readouts of each frozen model. Lower Brier is better. Right counts correct pairs out of 4,096. Lost and New compare with the preceding checkpoint. Green bars show local recognition. At zero all probabilities tie and the first class wins.</p>
<select aria-label="Seed" id="seed"><option>44</option><option>45</option></select>
<select aria-label="Steps" id="steps"></select><main aria-live="polite"></main>
<script>
const data=DATA, seed=document.querySelector('#seed'), steps=document.querySelector('#steps');
for(let k of Object.keys(data[0].runs.Random))steps.add(new Option(k+' steps',k));
steps.value='64';
function show(){
 let panels='';
 for(const [policy,history] of Object.entries(data[seed.selectedIndex].runs)){
 const r=history[steps.value];
 panels+='<article><h2>'+policy+'</h2>'+r.different+' questions differ from Shared.'+
 '<table><thead><tr><th>Readout</th><th>Brier</th><th>Right</th><th>Lost</th><th>New</th></tr></thead><tbody>';
 for(const k of ['Original','Adjusted']){
 const m=r[k];
 panels+='<tr><td>'+k+'</td><td>'+m.brier.toFixed(5)+'</td><td>'+m.correct+'</td><td>'+m.lost+'</td><td>'+m.gained+'</td></tr>';
 }
 panels+='</tbody></table><table><thead><tr><th>Pattern</th><th>Practice</th><th>Original</th><th>Adjusted</th></tr></thead><tbody>';
 for(let s=0;s<2;s++)for(let c=0;c<4;c++){
 panels+='<tr><td>'+['Left','Right'][s]+' '+c+'</td><td>'+r.Original.practice[s][c]+'</td>';
 for(let m of [r.Original,r.Adjusted]){
 const hit=m.hits[s][c],n=m.totals[s][c];
 panels+='<td style="--hit:'+100*hit/n+'%">'+hit+' / '+n+'</td>';
 }
 panels+='</tr>';
 }
 panels+='</tbody></table></article>';
 }
 document.querySelector('main').innerHTML=panels;
}
seed.onchange=steps.onchange=show;show()
</script></html>""".replace('DATA',json.dumps(data,separators=(',',':')))
