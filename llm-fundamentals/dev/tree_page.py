"""F101. Explore routing decisions and held-out scores without a server."""
import json
from pathlib import Path
import sys


def page(out):
    summary = json.loads((out / 'summary.json').read_text())
    points = {key: summary['orders'][key]['points'] for key in ('SG', 'GS')}
    for order in points.values():
        for step in ('0', '128', '512', '1024', '2048', '4096'):
            at = order[step]
            for arm in ('tree', 'twins'):
                model = at[arm]
                assert len(model['routes']) == 6
                assert all(len(row) == 4 and sum(row) == 256 for row in model['routes'])
                assert sum(model['updates']) == int(step)
    encoded = json.dumps(points, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (out / 'comparison.html').write_text(HTML.replace('@@DATA@@', encoded))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F101 · Two parents, four children</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f34;--muted:#485f62;--line:#d4dfd9;--green:#006758;--gold:#94460c;--paper:#fcfdf9}
body{margin:0;background:#f2f5ef;color:var(--ink);font:16px/1.5 system-ui,sans-serif;
font-variant-numeric:tabular-nums}
main{width:min(1120px,100%);margin:auto;padding:clamp(10px,3vw,36px)}
h1,h2{font:normal clamp(34px,5vw,54px)/1.05 Georgia,serif;margin:.25em 0;letter-spacing:-.035em}
h2{font-size:clamp(25px,3vw,32px);margin-top:.1em}p{margin:.6em 0;max-width:78ch}
header{padding:0 0 14px}.kicker,label,.section{font-size:13px;font-weight:700}
.kicker,.section{color:var(--green);letter-spacing:.08em;text-transform:uppercase}
a{color:var(--green)}small,.note{font-size:14px;color:var(--muted)}
#controls,.grid,.intro,.checks{display:grid;gap:16px;align-items:start}
#controls{grid-template-columns:1.2fr 1fr 1.3fr;color:white;background:var(--ink);
padding:18px;border-radius:12px;gap:12px}
select,button{font:inherit;border:1px solid var(--line);border-radius:6px;background:var(--paper);
padding:9px;cursor:pointer;color:var(--ink);width:100%}
select{display:block;margin-top:5px;font-size:15px;font-weight:500}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #db8031;outline-offset:2px}
#steps{display:grid;grid-template-columns:repeat(6,1fr);gap:5px;grid-column:1/-1}
#steps button{border-color:#668287;color:white;background:transparent;font-size:14px;padding:8px 1px}
#steps [aria-pressed=true]{color:var(--ink);background:#b2e8cf;font-weight:bold}
#steps button:hover{border-color:white}
.grid{grid-template-columns:1.6fr 1fr;margin-top:16px}
section{background:var(--paper);border:1px solid var(--line);padding:clamp(12px,2vw,22px);border-radius:12px;
min-width:0}section+section{margin-top:16px}.grid section{margin:0;height:100%}
.intro{grid-template-columns:1fr auto;align-items:center}#metric{font-size:25px;line-height:1.2;text-align:right}
#metric small{display:block;font-weight:400;font-size:12px}
#root{text-align:center;font-weight:700;margin-top:14px}
#nodes{display:grid;grid-template-columns:1fr 1fr;gap:clamp(6px,1.4vw,18px);text-align:center;font-size:14px}
.branch{--c:var(--green);--t:#d7eee4}.branch.g{--c:var(--gold);--t:#fae7ce}
.fork{display:block;width:100%;height:35px}
.parent{background:var(--t);color:var(--c);border-radius:8px;padding:7px 1px}
.parent b,.leaf b{display:block;font-size:16px}
.leaves{display:grid;grid-template-columns:1fr 1fr;gap:6px}
.leaf{border-radius:8px;padding:8px 1px;background:white;border:1px solid var(--line);
border-top:3px solid var(--c);font-size:13px}
.leaf strong{font-size:clamp(18px,2.3vw,25px);color:var(--c);display:block}
.leaf span{display:block;border-top:1px solid var(--line);padding:7px 0 0;margin:7px 3px 0}
.leaf small{font-size:12px;display:block}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 4px;border-bottom:1px solid var(--line);text-align:right}
th:first-child{text-align:left}
thead th{font-size:12px;color:var(--muted);vertical-align:bottom}
tr.selected{background:#e0f0e7}
td.best{font-weight:750;color:var(--green);text-decoration:underline;text-underline-offset:3px}
#scores tr:nth-child(6) th,#scores tr:nth-child(6) td{border-top:2px dashed #879b97}
#scores tr:nth-child(n+6){color:#5d5c70}
#summary,.checks{background:#e8eee8;border-radius:6px;padding:10px;font-size:14px}
.checks{grid-template-columns:1fr 1fr;padding:14px;margin-top:10px}
.checks b{display:block;margin-bottom:6px}.checks span{font-weight:650}
#matrix tbody button{background:none;text-align:left;font-size:inherit;color:var(--ink);
font-weight:650;padding:4px 0;text-decoration:underline;text-underline-offset:3px;border:0}
#matrix td,#matrix th{border:3px solid var(--paper)}
#matrix th{width:34%}#matrix th+th,#matrix td{width:16.5%;text-align:center}
#matrix td{border-radius:6px}
.scroll{overflow-x:auto}
@media(max-width:900px){.grid{grid-template-columns:1fr}.grid section{height:auto}}
@media(max-width:620px){
 #controls{grid-template-columns:1fr;padding:12px;gap:8px}
 .checks{grid-template-columns:1fr}
 table,#nodes,.leaf{font-size:13px}
 #steps button{font-size:12px}
 th,td{padding:7px 2px}
 .grid{gap:12px}
 .parent b,.leaf b{font-size:14px}
 .leaves{gap:3px}
 .intro{gap:4px}
 #metric{font-size:20px}
}
@media(max-width:400px){
 .leaf small{font-size:11px}
 .intro{grid-template-columns:1fr}
 #metric{text-align:left}
 #metric small{display:inline;margin-left:6px}
 #matrix td,#matrix th{border-width:1px}
}
</style>
<main>
<header><div class="kicker">F101 &nbsp; / &nbsp; Reusable predictors</div>
<h1>Two parents, four children</h1>
<p>Can a specialist split into two better predictors? Two frozen parents compete on the first 32
characters. The winning parent’s children compete on that same prefix. The winner predicts the next 96.</p></header>
<div id="controls">
<label>Earlier training
<select id="order"><option value="SG">Shakespeare → stories</option>
<option value="GS">Stories → Shakespeare</option></select></label>
<label>Initial children
<select id="arm"><option value="tree">Tree · slight shifts</option>
<option value="twins">Twins · exact copies</option></select></label>
<label>Test passages
<select id="test"><option value="-1">All four new conditions</option></select></label>
<div id="steps" role="group" aria-label="Completed training updates"></div>
</div>
<div class="grid">
<section>
<div class="intro"><div><div class="section" id="when"></div><h2>Where did the text go?</h2></div>
<strong id="metric" aria-live="polite"></strong></div>
<div id="root"></div>
<div id="split" aria-hidden="true"></div><div id="nodes"></div>
<p class="note">Each percentage uses all selected test passages. Thicker lines show more traffic.
Updates count wins across the entire training stream. Solo loss scores each child on every selected passage.</p>
</section>
<section>
<h2>Who predicts best?</h2>
<p class="note">Lower loss is better. Savings show how much the selected model gains over each alternative.</p>
<table aria-label="Loss in bits per character for the selected passages">
<thead><tr><th>Model</th><th>Loss</th><th>Savings</th></tr></thead><tbody id="scores"></tbody>
</table><p id="summary" aria-live="polite"></p>
<div class="note">Below the dashed line, Tree keeps its learned children. Supplied gives it the correct
source. Free lets all four compete directly. Flat also trained that way.</div>
</section></div>
<section style="margin-top:16px">
<div class="section">All six tests</div><h2>Does spelling change the winner?</h2>
<p class="note">Select a row to inspect that test in the tree above. Each row shows 256 routes.
Paired passages differ only in the exchange of <b>i</b> and <b>o</b>.
Return tests revisit the original open probes.</p>
<label>Routes in this table
<select id="wiring" style="max-width:22em">
<option value="current">Selected tree</option><option value="flat">Flat · four trained competitors</option>
<option value="free">Free · Tree with no parent gate</option>
<option value="supplied">Supplied · Tree with known source</option></select></label>
<table id="matrix" aria-label="Test routes to each child"><thead><tr>
<th>Passages</th><th>S0</th><th>S1</th><th>G0</th><th>G1</th></tr></thead><tbody id="rows"></tbody></table>
<p class="note">S marks descendants of the Shakespeare specialist, G descendants of the GPT-4 TinyStories
specialist. The numbers identify copies in each pair. They have no assigned spelling.</p>
</section>
<section>
<div class="section">All four new conditions</div><h2>Does each child earn its place?</h2>
<p>Measure the gain over a sibling only on passages won by the child. A positive gain means
its prefix win also predicted a better continuation on average.</p>
<div id="checks" class="checks"></div>
<p class="note">Shuffle gives the expected loss after random reassignment with the same route counts
within each parent. Best single uses the better child across all of that parent’s passages.
A dash means no passages were available. Flips count spelling pairs that switched children among pairs where both versions reached their source parent. All gains are in bits per character.</p>
<p class="note">The specialization test requires each child to receive at least 10% of its parent’s
updates and new routes, and to beat its sibling on its own routes. Together they must beat Shuffle
by at least 0.03. The final decision uses 4,096 updates.</p>
</section>
<section>
<div class="section" id="path"></div><h2>How did learning change loss?</h2>
<div class="scroll"><table aria-label="Scores by number of updates"><thead>
<tr><th>Updates</th><th>Tree</th><th>Twins</th><th>Flat</th><th>Pair</th><th>Frozen</th></tr>
</thead><tbody id="history"></tbody></table></div>
<p class="note">Pair keeps training the original two models. Frozen keeps both fixed. A single
initialization and two training orders share the same test passages. The four new conditions have
equal weight in the primary score. Return tests are separate.</p>
<a href="summary.json">Open the numerical results</a></section>
</main>
<script>
const data=@@DATA@@;
const el=id=>document.getElementById(id);
const tests=['Shakespeare','Shakespeare · i ↔ o','Stories','Stories · i ↔ o','Shakespeare · return','Stories · return'];
const names={tree:'Tree',twins:'Twins',flat:'Flat',pair:'Pair',frozen:'Frozen',supplied:'Supplied',free:'Free'};
const steps=['0','128','512','1024','2048','4096'];
const count=x=>x.toLocaleString('en-US');
const num=x=>x.toFixed(5);
const delta=x=>x==null?'—':(x>=0?'+':'−')+num(Math.abs(x));
const shares=x=>(100*x).toFixed(1)+'%';
const sum=a=>a.reduce((x,y)=>x+y,0);
const short=i=>['S','G'][i];
const full=i=>['Shakespeare','Stories'][i];
let step='4096';
function fork(counts,total,colors){
 return '<svg class="fork" aria-hidden="true" viewBox="0 0 200 40" preserveAspectRatio="none">'+
 counts.map((n,i)=>'<path d="M100 0 C100 22 '+(50+100*i)+' 18 '+(50+100*i)+' 40" fill="none" stroke="'+
 colors[i]+'" stroke-width="'+(n?1+9*n/total:1)+'" '+(n?'':'stroke-dasharray="3 3" opacity=".4"')+'/>').join('')+'</svg>';
}
function draw(){
 const order=el('order').value, arm=el('arm').value, test=Number(el('test').value);
 const frame=data[order][step], main=frame[arm];
 const score=m=>test<0?m.loss:m.by_class[test];
 const rows=test<0?[0,1,2,3]:[test];
 const totals=[0,1,2,3].map(j=>sum(rows.map(i=>main.routes[i][j])));
 const parents=[totals[0]+totals[1],totals[2]+totals[3]], total=sum(totals);
 const label=el('test').selectedOptions[0].text;
 for(const b of el('steps').children)b.setAttribute('aria-pressed',b.value===step);
 el('when').textContent=names[arm]+' · '+count(+step)+' updates';
 el('metric').innerHTML=num(score(main))+'<small>bits per character</small>';
 el('root').textContent=label+' · '+count(total)+' tests';
 el('split').innerHTML=fork(parents,total,['var(--green)','var(--gold)']);
 el('nodes').innerHTML=parents.map((n,i)=>{
  const ids=[2*i,2*i+1];
  return '<div class="branch '+(i?'g':'')+'"><div class="parent"><b>'+full(i)+'</b>'+
   count(n)+' · '+shares(n/total)+'</div>'+fork(ids.map(j=>totals[j]),total,['var(--c)','var(--c)'])+
   '<div class="leaves">'+ids.map(j=>{
     const solo=sum(rows.map(t=>main.single[t][j]))/rows.length;
     return '<div class="leaf"><b>'+short(i)+(j%2)+'</b><strong>'+shares(totals[j]/total)+'</strong>'+
      '<div class="traffic">'+count(totals[j])+'</div><small>routes</small><span>'+count(main.updates[j])+
      '<small>updates</small></span><span>'+solo.toFixed(3)+'<small>solo loss</small></span></div>';
   }).join('')+'</div></div>';
 }).join('');
 const best=Math.min(...Object.keys(names).slice(0,5).map(k=>score(frame[k])));
 el('scores').innerHTML=Object.entries(names).map(([k,name])=>{
  const loss=score(frame[k]);
  return '<tr class="'+(k===arm?'selected':'')+'"><th scope="row">'+name+'</th><td class="'+
   (loss===best&&k!=='free'&&k!=='supplied'?'best':'')+'">'+num(loss)+'</td><td>'+
   (k===arm?'—':delta(loss-score(main)))+'</td></tr>';
 }).join('');
 const diff=score(frame.flat)-score(main);
 el('summary').textContent=names[arm]+' '+(diff>=0?'saves ':'costs ')+num(Math.abs(diff))+
   ' bits per character '+(diff>=0?'versus':'more than')+' Flat here. The growth test requires Tree to save at least 0.03 overall in both orders.';
 const wiring=el('wiring').value, matrix=wiring==='current'?main:frame[wiring];
 el('wiring').options[0].text=names[arm]+' · selected tree';
 el('rows').innerHTML=tests.map((txt,i)=>'<tr><th scope="row"><button value="'+i+
   '" aria-pressed="'+(i===test)+'">'+txt+(i===test?' ✓':'')+'</button></th>'+
   matrix.routes[i].map((n,j)=>'<td style="background:rgba('+(j<2?'18,140,113':'226,127,33')+','+
     (.035+.34*n/256)+')">'+n+'</td>').join('')+'</tr>').join('');
 el('rows').querySelectorAll('button').forEach(b=>b.onclick=()=>{
   el('test').value=b.value;draw();el('test').focus();el('controls').scrollIntoView();
 });
 el('checks').innerHTML=main.groups.map((g,i)=>{
   const key=short(i), counts=main.updates.slice(2*i,2*i+2);
   const fraction=sum(counts)?shares(counts[0]/sum(counts)):'—';
   return '<div><b>'+full(i)+' parent · '+g.n+' routes</b>'+
    key+'0 share of updates &nbsp; '+fraction+'<br>'+
    key+'0 share of routes &nbsp; '+shares(g.share)+'<br>'+
    g.own_gain.map((x,j)=>key+j+' vs sibling &nbsp; <span>'+delta(x)+'</span><br>').join('')+
    'Children vs shuffle &nbsp; <span>'+delta(g.shuffle_gain)+'</span><br>'+
    'Children vs best single &nbsp; <span>'+delta(g.single_gain)+'</span><br>'+
    'Spelling flips &nbsp; '+main.paired[i].flipped+' / '+main.paired[i].eligible+'</div>';
 }).join('');
 el('path').textContent=order+' · '+label;
 el('history').innerHTML=steps.map(t=>'<tr class="'+(step===t?'selected':'')+'"><th scope="row">'+
   count(+t)+'</th>'+Object.keys(names).slice(0,5).map(k=>'<td>'+score(data[order][t][k]).toFixed(4)+'</td>').join('')+'</tr>').join('');
}
tests.forEach((name,i)=>el('test').add(new Option(name,i)));
for(const t of steps){
 const b=document.createElement('button');
 b.textContent=t==='0'?'Birth':count(+t);b.value=t;
 b.setAttribute('aria-label',count(+t)+' updates');b.onclick=()=>{step=t;draw()};
 el('steps').append(b);
}
document.querySelectorAll('select').forEach(s=>s.onchange=draw);
draw();
</script></html>"""


if __name__ == '__main__':
    page(Path(sys.argv[1]))
