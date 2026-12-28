"""Self-contained reader for the C56 archive."""
import json


def page(summary):
    return '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>C56 · What changed?</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f3;color:#132e3b;max-width:980px;margin:4vh auto;padding:0 15px;
font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}h1,h2,p{margin:10px 0}
h1{font-size:clamp(25px,4vw,43px);line-height:1.15;letter-spacing:-.04em}h2{font-size:20px}
header{color:#06766a;font-size:13px;letter-spacing:.1em;font-weight:bold}
nav,article{display:flex;flex-wrap:wrap;gap:10px}nav{margin:20px 0}
select{width:100%;background:white;padding:7px;font:inherit;border-radius:6px;border:1px solid #95b1b2;color:inherit}
label{flex:1 0 125px;font-weight:600}section{border-radius:15px;padding:1em;background:white;margin:14px 0;border:1px solid #d4dedb}
article>div{flex:1 0 160px}b{display:block;font-size:24px}small{color:#45606c}
#bar{display:flex;height:18px;overflow:hidden;border-radius:5px;background:#eee;margin:20px 0 9px}
table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:8px 3px;border-bottom:1px solid #dae3de}td:first-child,th:first-child{text-align:left}
tr:nth-child(2),tr:nth-child(3){background:#f1f7f6}
@media(max-width:595px){section{padding:10px}table{font-size:12px}td,th{padding:7px 1px}article>div{flex-basis:42%}label{flex-basis:110px}}
</style>
<header>C56 · LEARNING CELLS</header><h1>Why did a correct answer disappear?</h1>
<p>Each cell matches a pattern to a prototype, then reads the votes stored there.
Swap those two parts between steps 16 and 64 on exactly the same scenes.</p>
<nav><label>Seed<select id="seed"><option>42</option><option>43</option></select></label>
<label>Practice<select id="policy"><option>Random</option><option>Shared</option>
<option selected>Warmup</option><option>Periodic</option></select></label>
<label>Test<select id="field"><option>Joint</option></select></label></nav>
<main aria-live="polite"><section><h2 id="title"></h2>
<table><thead><tr><th>Changed</th><th>Right</th><th>Lost</th><th>Gained</th><th>Ties</th><th>Brier</th></tr></thead>
<tbody></tbody></table><p><small>Losses and gains compare with the initial prediction for each scene.
Brier scores all probabilities. Lower is better. Ties go to the earliest class.</small></p></section>
<section><h2 id="loss"></h2><div id="bar"></div><article></article><p id="same"></p></section>
<section><h2 id="gain"></h2><p id="detail"></p></section></main>
<p><small>The two middle rows combine parts that learned together at different times.
They show what changes the frozen prediction. A learner trained with one part fixed could behave differently.</small></p>
<script>
const archive=DATA, by=id=>document.getElementById(id), field=by('field');
for(let side of ['Left','Right'])for(let i=0;i<4;i++)field.add(new Option(side+' '+i));
field.value='Left 1';
function draw(){
 const run=archive[by('seed').selectedIndex].runs[by('policy').value], [side,index]=field.value.split(' ');
 const r=side==='Joint'?run.joint:run[side.toLowerCase()][index], s=r.scores, end=s['64-64'];
 by('title').textContent='Frozen predictions on '+r.total.toLocaleString('en-US')+' cases';
 document.querySelector('tbody').innerHTML=['16-16','16-64','64-16','64-64'].map((key,i)=>{
 const a=s[key], label=['Initial','Votes','Locations','Both'][i];
 return '<tr><td>'+label+'</td><td>'+a.correct+'</td><td>'+a.lost+'</td><td>'+a.gained+'</td><td>'+a.ties+'</td><td>'+a.brier.toFixed(5)+'</td></tr>';
 }).join('');
 by('loss').textContent='What broke the '+end.lost+' previously correct answers?';
 const keys=['votes','locations','either','together'], colors=['#086e66','#aa5210','#5c59a5','#4e6878'];
 by('bar').innerHTML=keys.map((key,i)=>'<span style="background:'+colors[i]+';width:'+(100*r.breakdown[key]/(end.lost||1))+'%"></span>').join('');
 document.querySelector('article').innerHTML=keys.map((key,i)=>'<div><b style="color:'+colors[i]+'">'+r.breakdown[key]+'</b>'+['Votes alone','Locations alone','Either alone','Only together'][i]+'</div>').join('');
 by('same').textContent='In '+r.same_ids+' lost cases, every cell chose the same prototype at both endpoints.';
 by('gain').textContent='What kept the '+end.gained+' newly correct answers?';
 by('detail').textContent='Changing just the votes kept '+r.retained.votes+' of these gains. Changing just locations kept '+r.retained.locations+'. These groups can overlap.';
}
document.querySelector('nav').onchange=draw;draw();
</script></html>'''.replace('DATA', json.dumps(summary, separators=(',', ':')))
