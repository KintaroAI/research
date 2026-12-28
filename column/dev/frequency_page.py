"""Read the exposure-correction comparisons offline."""
import json


def page(summary):
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C57 · Who gets enough practice?</title>
<style>
*{box-sizing:border-box}body{max-width:970px;margin:5vh auto;padding:0 15px;font:16px/1.55 system-ui;
font-variant-numeric:tabular-nums;color:#172e42;background:#f4f6f5}header{font-weight:bold;font-size:13px;color:#106b60;letter-spacing:.1em}
h1{font-size:clamp(24px,4vw,40px);line-height:1.15;letter-spacing:-.04em;margin:10px 0}
h2{font-size:19px}nav,article{display:flex;gap:10px;flex-wrap:wrap}
label{font-weight:600;flex:1 0 120px}select{padding:8px;width:100%;background:white;border-radius:6px;font:inherit;color:inherit}
section{border:1px solid #d8e1e1;border-radius:12px;background:#fff;padding:16px;margin:15px 0}
article>div{flex:1 0 130px}b{display:block;font-size:23px;color:#086e66}
table{border-collapse:collapse;text-align:right;width:100%}td,th{padding:9px 4px;border-bottom:1px solid #dbe3e1}
td:first-child,th:first-child{text-align:left}tbody tr:nth-child(2){background:#ecf6f2}
small{color:#465c68}details{margin-top:10px}summary{cursor:pointer;color:#105958}
@media(max-width:560px){section{padding:10px}td,th{padding:7px 1px}table{font-size:12px}article>div{flex-basis:40%}b{font-size:20px}}
</style>
<header>C57 · LEARNING CELLS</header>
<h1>Can a local vote correct for uneven practice?</h1>
<p>Use the same prototypes and the same total evidence. Within a prototype, give more weight to labels the cell has seen less often.</p>
<nav><label>Seed<select id="seed"><option>42</option><option>43</option></select></label>
<label>Practice<select id="policy"><option>Random</option><option>Shared</option><option selected>Warmup</option><option>Periodic</option></select></label>
<label>Test<select id="field"><option>Joint</option></select></label></nav>
<main aria-live="polite"><section><h2>What did the correction change?</h2><article></article>
<p><small>Compare the original predictions at steps 16 and 64. Restored counts earlier successes that were lost and then recovered. New gains kept counts successes first seen at 64 that stay correct. Damaged counts all original successes at 64 that the correction breaks.</small></p></section>
<section><h2 id="test"></h2>
<table><thead><tr><th>At 64</th><th>Right</th><th>Accuracy</th><th>Brier</th><th>Restored</th></tr></thead><tbody></tbody></table>
<p><small>Lower Brier means better probabilities. Wrong labels shows the mean score when the correction weights are reassigned to different labels. Each assignment is scored separately.</small></p>
<details><summary></summary><table><thead><tr><th>Order</th><th>Right</th><th>Accuracy</th><th>Brier</th><th>Restored</th></tr></thead><tbody></tbody></table></details></section></main>
<script>
const data=DATA, by=id=>document.getElementById(id), field=by('field');
for(const name of ['Left','Right']) for(let i=0;i<4;i++)field.add(new Option(name+' '+i));
field.value='Left 1';
function update(){
 const run=data[by('seed').selectedIndex].runs[by('policy').value], [side,i]=field.value.split(' ');
 const r=side==='Joint'?run.joint:run[side.toLowerCase()][i], a=r.Adjusted, o=r.Original;
 const other=Object.keys(r).filter(k=>k!=='Original'&&k!=='Adjusted').sort();
 let mean={};for(let k of Object.keys(a))mean[k]=other.reduce((sum,key)=>sum+r[key][k],0)/other.length;
 document.querySelector('article').innerHTML='<div><b>'+a.restored+' / '+o.lost+'</b>Restored</div><div><b>'+a.retained+' / '+o.gained+'</b>New gains kept</div><div><b>'+a.damaged+'</b>Damaged</div><div><b>'+(a.correct-o.correct)+'</b>Net correct</div>';
 by('test').textContent='Frozen test on '+o.total+' cases';
 function row(label,t,n=0){
  return '<tr><td>'+label+'</td><td>'+t.correct.toFixed(n)+'</td><td>'+(100*t.correct/t.total).toFixed(2)+'%</td><td>'+t.brier.toFixed(5)+'</td><td>'+t.restored.toFixed(n)+'</td></tr>'
 }
 const tables=document.querySelectorAll('tbody');
 tables[0].innerHTML=row('Original',o)+row('Adjusted',a)+row('Wrong labels',mean,1);
 tables[1].innerHTML=other.map(k=>row(k,r[k])).join('');
 document.querySelector('summary').textContent='Inspect all '+other.length+' wrong assignments';
}
document.querySelector('nav').onchange=update;update();
</script></html>'''.replace('DATA',json.dumps(summary,separators=(',',':')))
