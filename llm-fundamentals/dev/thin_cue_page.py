"""Offline F150 checkpoint and per-digit comparison from audited decisions."""
import argparse
import json
from pathlib import Path

import numpy as np


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Learning one remote digit · F150</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#122e36;background:#f2f1eb;font:16px/1.5 system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:2rem 1rem 4rem}
header{border-top:4px solid #18373c;padding-top:.75rem}
small,.hint{color:#486068;font-size:.87rem}
h1,h2{font:normal clamp(2rem,5vw,3.7rem)/1.1 Georgia,serif;margin:.65rem 0}
h2{font-size:1.6rem}p{max-width:79ch;margin:.6rem 0}
section{padding:1.2rem;background:white;margin-top:1rem;border-radius:.7rem}
#status{background:#dcebe7;padding:.85rem 1rem;border-radius:.55rem;margin:1rem 0}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:.65rem 1rem;margin-top:.85rem}
label{font-weight:600;font-size:.9rem}
select,button{background:#fff;border:1px solid #899699;color:#0d3438;padding:.4rem;font:inherit;border-radius:.3rem}
button{cursor:pointer}button[aria-pressed=true],button:hover{background:#17373d;color:#fff}
table{font-size:.96rem;border-collapse:collapse;table-layout:fixed;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:center;padding:.45rem .1rem;border:2px solid #fff}
th:first-child{width:15%;text-align:left}td{background:#eef2f2}
.direct{color:#005c92}.thin{color:#954301}.blocked{background:#f4e3d8}
#checkpoints button{min-width:75%}.plot{max-width:820px;margin:auto}
#chart{display:block;width:100%;height:auto}#chart .step{cursor:pointer}
#detail{margin-bottom:0}
@media(max-width:620px){main{padding:.5rem}section{padding:.7rem}
table{font-size:.72rem}td,th{padding:.3rem 0;border-width:1px}
#checkpoints button{font-size:.73rem;padding:.35rem .1rem}p{font-size:.93rem}
#digits th:first-child{width:17%}#checkpoints th:first-child{width:16%}
#chart{width:100%}}
</style>
<main>
<header>
<small>F150 &nbsp; / &nbsp; HELD RECALL &nbsp; / &nbsp; 29 DECEMBER 2026</small>
<h1>Learning one remote digit</h1>
<p>A reader sees 2,048 bytes. Which digit occurred earlier? Every test contains one digit. Compare two practice schedules to see whether early repetitions help.</p>
</header>
<div id="status"></div>
<div class="controls">
<label>Reader <select id="arm"><option>Dense</option><option>Exact</option><option selected>Cross</option><option>Local</option></select></label>
<label>Start <select id="seed"><option>1471</option><option>1472</option><option value="1470">Pilot 1470</option></select></label>
<label>Cue block <select id="block"><option value="-1">All three</option><option value="0">1</option><option value="1">5</option><option value="2">9</option></select></label>
</div>
<section>
<h2>How long until it learns?</h2>
<p><strong class="direct">● Direct</strong> practices one copy throughout.
<strong class="thin">◆ Thin</strong> gets 128 copies for 480 updates, then 16 copies for 480. From step 961 both receive identical inputs for 1,440 updates.</p>
<div class="plot"><svg id="chart" viewBox="0 0 760 260" role="img" aria-label="Recall accuracy by update"></svg></div>
<p class="hint">The dashed mark shows the 90% floor. Passing requires meeting it at every distance. Choose an update to see which digits the reader recovers.</p>
<table id="checkpoints"></table>
<p id="detail" aria-live="polite"></p>
</section>
<section>
<h2 id="stepLabel"></h2>
<table id="digits"></table>
<p class="hint" id="denom"></p>
<p id="erased"></p>
</section>
<section>
<h2>Which comparisons qualified?</h2>
<table id="gates"></table>
<p class="hint">These are the weakest final scores across the three distances. A schedule must pass a separate Dense pilot. On each start, Dense and Exact must both qualify before testing Cross and Local. A dash indicates a stopped fit.</p>
<p>Dense reads every previous byte and mixes all channels. Exact keeps full attention with the smaller channel groups used by Cross. Cross keeps older history as four pooled ranges. Local leaves those slots empty.</p>
</section>
<p class="hint">Each distance has 64 fillers with eight alternatives sharing all other input bytes. Main starts share the same test set. The pilot gets a separate test. Models receive equal numbers of labels and input bytes but more copies of the answer during Thin practice.</p>
</main>
<script>
const d=__DATA__,el=id=>document.getElementById(id),names=['Direct','Thin']
const colors=['#005c92','#954301'],times=[0,480,960,1440,1920,2400]
const stepWidth=131, xpos=i=>64+stepWidth*i, ypos=p=>217-185*p
const pct=x=>(x*100).toFixed(1)+'%',sum=a=>a.reduce((x,y)=>x+y,0)
const styleName=i=>'<th class="'+names[i].toLowerCase()+'">'+names[i]+'</th>'
const score=(row,b)=>b<0?sum(row.map(sum))/1536:sum(row[b])/512
const minScore=row=>Math.min(...row.map(block=>sum(block)/512))
let chosen=5
function selectStep(i){chosen=i;draw()}
function gate(row){
 if(!row)return '<td>—</td>'
 const p=minScore(row.curve[5])
 return '<td class="'+(p<.9?'blocked':'')+'">'+pct(p)+'</td>'
}
function setup(){
 const v=d.verdict
 let msg=v.final_winner?v.final_winner+' led by at least ten percentage points on each start.':
    v.earlier?v.earlier+' met the sustained floor earlier on both starts.':
    'Neither schedule showed a verified advantage on both starts.'
 for(const name of names)msg+=' '+name+(v.reliable[name]===null?' failed to qualify for a full comparison.':
    v.reliable[name]?' passed with Cross on both starts.':' missed the Cross floor on at least one start.')
 el('status').textContent=msg
 el('gates').innerHTML='<tr><th>Practice</th><th>Start</th><th>Pilot</th><th>Dense</th><th>Exact</th><th>Cross</th></tr>'+
 names.map((name,i)=>['1471','1472'].map(seed=>{
  const row=d[name][seed]
  return '<tr>'+styleName(i)+'<td>'+seed+'</td>'+gate(d[name][1470].Dense)+gate(row.Dense)+gate(row.Exact)+gate(row.Cross)+'</tr>'
 }).join('')).join('')
}
function draw(){
 const seed=el('seed').value, block=+el('block').value
 for(const option of el('arm').options)option.disabled=seed==='1470' && option.value!=='Dense'
 if(seed==='1470')el('arm').value='Dense'
 const arm=el('arm').value,rows=names.map(name=>d[name][seed][arm])
 const values=rows.map(r=>r?r.curve.map(c=>score(c,block)):null)
 let svg='<rect x="'+(xpos(chosen)-21)+'" y="21" width="42" height="204" rx="6" fill="#e7eeea"/>'
 for(const p of [1,.9,.5,0]){
   const y=ypos(p)
   svg+='<line x1="53" x2="733" y1="'+y+'" y2="'+y+'" stroke="'+(p===.9?'#476769':'#d7dfdf')+'" stroke-dasharray="'+(p===.9?'6 5':'none')+'"/>'
   svg+='<text x="45" y="'+(y+5)+'" text-anchor="end" font-size="15" fill="#445e61">'+(100*p)+'%</text>'
 }
 values.forEach((row,i)=>{
   if(!row)return
   const xy=row.map((v,j)=>[xpos(j)+(i===0?-5:5),ypos(v)])
   svg+='<polyline points="'+xy.map(p=>p.join(',')).join(' ')+'" fill="none" stroke="'+colors[i]+'" stroke-width="3"/>'
   for(const [x,y] of xy)svg+=i===0?'<circle cx="'+x+'" cy="'+y+'" r="5.4" fill="'+colors[i]+'"/>':
     '<rect x="'+(x-5)+'" y="'+(y-5)+'" width="10" height="10" transform="rotate(45 '+x+' '+y+')" fill="'+colors[i]+'"/>'
 })
 for(let j=0;j<6;j++)svg+='<text x="'+xpos(j)+'" y="248" text-anchor="middle" font-size="17" fill="#445e61">'+times[j]+'</text><rect class="step" x="'+(xpos(j)-47)+'" y="15" width="94" height="235" fill="transparent" data-id="'+j+'"/>'
 el('chart').innerHTML=svg
 for(const node of el('chart').querySelectorAll('.step'))node.onclick=()=>selectStep(+node.dataset.id)
 el('checkpoints').innerHTML='<tr><th>Update</th>'+times.map((t,i)=>'<th><button aria-pressed="'+(chosen===i)+'" data-step="'+i+'">'+t+'</button></th>').join('')+'</tr>'+
  values.map((row,i)=>'<tr>'+styleName(i)+(row?row.map(p=>'<td>'+pct(p)+'</td>').join(''):'<td colspan="6">Stopped at the control</td>')+'</tr>').join('')
 for(const node of el('checkpoints').querySelectorAll('button'))node.onclick=()=>selectStep(+node.dataset.step)
 const n=block<0?1536:512
 el('detail').textContent=values.map((v,i)=>names[i]+(v?' '+Math.round(n*v[chosen])+'/'+n:' untested')).join('   ·   ')
 el('stepLabel').textContent='Answers at update '+times[chosen]
 const perDigit=n/8
 el('digits').innerHTML='<tr><th>Digit</th>'+Array.from({length:8},(_,i)=>'<th>'+i+'</th>').join('')+'</tr>'+
 rows.map((row,i)=>{
   if(!row)return '<tr>'+styleName(i)+'<td colspan="8">No fit</td></tr>'
   const c=row.curve[chosen]
   const hits=block<0?c[0].map((_,k)=>sum(c.map(g=>g[k]))):c[block]
   return '<tr>'+styleName(i)+hits.map(v=>'<td style="background:rgba(44,149,124,'+(v/perDigit*.45+.04)+')">'+v+'</td>').join('')+'</tr>'
 }).join('')
 el('denom').textContent='Correct answers out of '+perDigit+' for each digit. Darker cells have more hits.'
 el('erased').textContent=arm==='Cross'?rows.map((row,i)=>row?
   names[i]+' after erasing remote summaries at update 2,400 reached '+pct(score(row.erased,block))+'.':'').join(' '):''
}
setup()
for(const id of ['arm','block','seed'])el(id).onchange=draw
draw()
</script></html>
"""


def hits(check, audit):
    pred = np.asarray(check['predictions']).reshape(3,64,8)
    counts = (pred == np.arange(8)).sum(1)
    if counts.sum(1).tolist() != audit['blocks'] or counts.sum(0).tolist() != audit['per_digit']:
        raise ValueError('checkpoint disagrees with audit')
    return counts.tolist()


def render(folder):
    verdict = json.loads((folder/'decision.json').read_text())
    pilots = json.loads((folder/'pilot-scores.json').read_text())
    scores = json.loads((folder/'scores.json').read_text())
    data = dict(verdict=verdict)
    for name in ('Direct','Thin'):
        data[name] = {}
        for seed in ('1470','1471','1472'):
            results = data[name][seed] = {}
            audited = ({'Dense':pilots[name]} if seed=='1470'
                       else scores.get(name,{}).get(seed,{}))
            for arm, audit in audited.items():
                record = json.loads((folder/f'{name}-{seed}-{arm}'/'record.json').read_text())
                curve = [hits(check, trusted) for check,trusted in
                         zip(record['checks'],audit['curve'],strict=True)]
                if len(curve) != 6:
                    raise ValueError('incomplete curve')
                results[arm] = dict(curve=curve)
                if arm == 'Cross':
                    results[arm]['erased'] = hits(record['erased'],audit['erased'])
    page = folder/'comparison.html'
    page.write_text(PAGE.replace('__DATA__',json.dumps(data, separators=(',',':'))))
    print(page)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    render(parser.parse_args().folder)
