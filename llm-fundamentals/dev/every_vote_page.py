"""F108. Show matched access and an explicitly separate hindsight comparison."""
import json
from pathlib import Path
import sys

import numpy as np

PAIRS = [('fixed', 'clock'), ('lag', 'lag_all'), ('recent', 'recent_all')]


def visits(records, schedule, every, skill):
    paid = records[schedule+'_'+skill+'_paid']
    voted = records[schedule+'_'+skill+'_vote']
    checked, full = (records[a+'_'+skill+'_loss'].mean(-1) for a in (schedule, every))
    assert (paid.sum(-1) == 8).all() and (paid | ~voted).all()
    status = paid.astype(int) + voted
    return [[[''.join(map(str, status[p, i])), round(float(checked[p, i]), 9),
              round(float(full[p, i]), 9)] for i in range(32)] for p in range(4)]


def page(root):
    report = json.loads((root/'summary.json').read_text())
    oracle = json.loads((root/'hindsight.json').read_text())
    totals, histories = report['totals'], report['cases']
    assert oracle['evaluator_only']
    traces, gaps = {}, {}
    for name, case in histories.items():
        with np.load(root/'traces'/(name+'.npz')) as z:
            traces[name] = {s: [visits(z, a, b, s) for a, b in PAIRS] for s in 'GSH'}
        gaps[name] = {s: [[case[a]['scores'][s]['gap'] for a in pair] for pair in PAIRS]
                      for s in ('G', 'S', 'H', 'online')}
    for a, b in PAIRS:
        print(a, 'Every minus checked')
        for s in ('G', 'S', 'H', 'online'):
            delta = [c[b]['scores'][s]['gap']-c[a]['scores'][s]['gap'] for c in histories.values()]
            print(f'  {s}, lower on {sum(x<0 for x in delta)}/12, mean difference {np.mean(delta):+.8f}')
    for b, a in PAIRS + [('clock', 'recent_all'), ('lag_all', 'recent_all')]:
        delta = np.array(totals[a]['passages'])-totals[b]['passages']
        print(f'Swapped G, {a} minus {b}, lower on {(delta<0).sum()}/32 passages, '
              f'mean difference {np.mean(delta):+.8f}')
    for k in ('common', 'framed', 'flexible', 'free'):
        print('Hindsight', k, 'gap', np.mean([c['gaps'][k] for c in oracle['cases'].values()]))
    data = dict(traces=traces, gaps=gaps, totals=totals, oracle=oracle)
    return TEMPLATE.replace('__DATA__', json.dumps(data, separators=(',', ':'), allow_nan=False))


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>F108 · Should every backup forecast count?</title>
<style>
*{box-sizing:border-box}
body{background:#f3f2eb;color:#18343d;font:16px/1.48 system-ui,sans-serif;margin:32px auto;
 max-width:1000px;padding:0 18px;font-variant-numeric:tabular-nums}
header,.kicker{letter-spacing:.12em;color:#12635b;font-size:13px;font-weight:700}
h1,h2{font-family:Georgia,serif;letter-spacing:-.018em;line-height:1.05;margin:.35em 0}
h1{font-size:clamp(34px,5vw,52px)}h2{font-size:29px}
p{margin:.6em 0 1em;max-width:79ch}
article{background:white;border-radius:15px;padding:clamp(14px,3vw,27px);margin:18px 0}
strong,a{color:#00635c}
table{border-collapse:collapse;width:100%;font-size:15px;text-align:right;white-space:nowrap}
th,td{padding:8px;border-bottom:1px solid #d9e0df}
th:first-child{text-align:left;padding-left:0}
.scroll{overflow-x:auto}
button,select{font:inherit;color:inherit;background:white;padding:6px 10px;border-radius:6px;
 border:1px solid #a0b0b0;cursor:pointer}
button:hover,button:focus,select:focus{outline:2px solid #b9ded7;border-color:#00635c}
.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-end;margin-bottom:20px}
label{display:inline-grid;font-size:14px;gap:4px}
select{font-size:16px}button.action{background:#00635c;color:white;font-weight:600}
#cases button{color:#00635c;border:0;padding:0;font-weight:600}
#cases .active{background:#edf7f4}.miss{color:#8f321c;background:#fdece5}
.legend{display:flex;gap:6px 18px;flex-wrap:wrap;font-size:14px;margin:15px 0}
.legend i{display:inline-block;width:16px;height:16px;margin-right:5px;vertical-align:middle;border-radius:3px}
.row{display:flex;flex-wrap:wrap;justify-content:space-between;gap:4px 10px;font-size:15px}
.track{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;margin:6px 0 14px}
.track i{border-radius:4px;height:27px}.track i:nth-child(4n+1):not(:first-child){margin-left:5px}
.s0{background:#e0e6e7}.s1{background:#e4a94c}.s2{background:#08776b}
.s3{background:#70558e}
#hindsight{background:#f5effb;border:1px solid #dccde9;color:#3d2c55}
#hindsight .kicker,#hindsight strong{color:#68468d}
small{font-size:14px}
#intro{font-size:18px}
@media(max-width:620px){
 body{padding:0 10px;font-size:15px}header{font-size:11px;letter-spacing:.06em}#intro{font-size:16px}
 .row{font-size:14px}.track{gap:2px}.track i:nth-child(4n+1):not(:first-child){margin-left:1px}
 table,tbody,thead{display:block}
 tr{display:grid;grid-template-columns:repeat(4,1fr);border-bottom:1px solid #d9e0df}
 thead th:first-child{display:none}
 th,td{font-size:clamp(12px,3.5vw,15px);padding:6px 1px;text-align:center;border:0}
 tbody th{grid-column:1/-1;padding-bottom:0}
 #summary tr{grid-template-columns:repeat(3,1fr)}
 #pairs tr{grid-template-columns:repeat(2,1fr)}
 #pairs thead tr:first-child{display:none}
 #pairs thead tr:last-child{display:none}
 #pairs td{border-bottom:1px solid #d9e0df}
 #pairs td::before{display:block;font-size:11px;content:attr(aria-label)}
}
</style></head><body>
<header>F108 &nbsp; / &nbsp; BACKUP VOTES &nbsp; / &nbsp; SEED 2701</header>
<h1>Should every backup forecast count?</h1>
<p id="intro">We tested three schedules on twelve histories. Across all 36 comparisons,
voting on every paid block helped returning stories and raised loss on the new stream.</p>
<article>
<h2>Old stories after the spelling swap</h2>
<p>The backup ran on half the characters. In the checked condition it voted only
after a win in the last two checks. In the other condition it voted on every paid
block. Periodic votes gave the lowest loss among the six sparse rules.</p>
<table id="summary"><thead><tr><th>Schedule</th><th>Checked</th><th>Every</th><th>Difference</th></tr></thead>
<tbody id="headline"></tbody></table>
<p><small>Mean bits per character on 32 returning G passages after four i/o swaps,
with four offsets per passage. Lower is better. Continuous votes cost 2.04626.
All six exceeded the allowed +0.03 gap.</small></p>
</article>
<article id="inspect">
<h2>Which votes changed?</h2>
<p>Each row shows 16 blocks of eight characters. Fixed pays on a clock. Recent can
move checks earlier after a high loss by the two active predictors. Lag uses
the same signal 128 characters late.</p>
<div class="controls">
<label>History<select id="history"></select></label>
<label>Visit<select id="visit"><option value="G">G · Stories</option><option value="S">S · Shakespeare</option><option value="H">H · New text</option></select></label>
<label>Offset<select id="phase"></select></label><label>Passage<select id="story"></select></label>
<button class="action" id="next">Next added vote</button>
</div>
<div class="legend"><span><i class="s0"></i>No call</span>
<span><i class="s2"></i>Voted in both</span><span><i class="s1"></i>Added vote</span></div>
<div id="tracks"></div>
<small>Scores give checked → every vote. Even with the same votes on a passage,
the two schedules can enter it with different probabilities.</small>
</article>
<article id="hindsight">
<div class="kicker">DIAGNOSTIC ONLY &nbsp; / &nbsp; USES FUTURE ANSWERS</div>
<h2>What could perfect timing buy?</h2>
<p id="why">On G after a swap we tried all 1,296 ways of paying for two of every
four blocks. One shared schedule lost 0.10169 more than continuous voting.
Choosing separately for each visit cut this gap to 0.02277. Both choices
use the answers, so neither is available during prediction.</p>
<div id="future"></div>
<small id="violet">Violet marks selected blocks. The first three rows keep the starting
probabilities from Recent with every vote. The final bound allows up to eight
blocks and an ideal starting expert. All four rows keep the same filter.</small>
</article>
<article>
<h2>All twelve histories</h2>
<p>Mean gaps to continuous voting, averaging offsets within each history.
Shading marks a miss. Choose a history to revisit its paid blocks.</p>
<label>Measure<select id="measure"><option value="G">G visits</option><option value="S">S visits</option>
<option value="H">H visits</option><option value="online">Stream H</option></select></label>
<div class="scroll"><table id="pairs"><thead><tr><th></th><th colspan="2">Fixed</th><th colspan="2">Lag</th><th colspan="2">Recent</th></tr>
<tr><th>History</th><th>Checked</th><th>Every</th><th>Checked</th><th>Every</th><th>Checked</th><th>Every</th></tr></thead>
<tbody id="cases"></tbody></table></div>
<p><small>SG learned Shakespeare then stories. GS reversed that order. H used
ordinary spelling, swapped i and o, or repeated z at the start. Each suffix gives
the number of G excerpts before H.</small></p>
</article>
<footer>Archived forecasts, no new training. <a href="summary.json">Causal results</a> ·
<a href="hindsight.json">Hindsight only</a></footer>
<script>
const data=__DATA__, $=id=>document.getElementById(id), names=Object.keys(data.traces);
const labels=['Fixed','Lag','Recent'], arms=[['fixed','clock'],['lag','lag_all'],['recent','recent_all']];
const gap=x=>(x>0?'+':'')+x.toFixed(5);
function fill(id,values){for(const v of values)$(id).add(new Option(v,v))}
fill('history',names); fill('phase',[0,8,16,24]); fill('story',Array.from({length:32},(_,i)=>i+1));
$('headline').innerHTML=arms.map(([a,b],i)=>{
 const x=data.totals[a].costs[3],y=data.totals[b].costs[3];
 return '<tr><th>'+labels[i]+'</th><td>'+x.toFixed(5)+'</td><td>'+y.toFixed(5)+'</td><td>'+gap(y-x)+'</td></tr>'
}).join('');
const status=['No call','Added vote','Voted in both','Hindsight'];
function line(title,code,score){
 return '<div class="row"><b>'+title+'</b><span>'+score+'</span></div><div class="track">'+[...code].map((c,i)=>{
  const detail=(i*8+1)+'–'+(i*8+8)+' · '+status[c];
  return '<i class="s'+c+'" role="img" aria-label="'+detail+'" title="'+detail+'"></i>'
 }).join('')+'</div>'
}
function grid(){
 const src=$('measure').value;
 $('cases').innerHTML=names.map(k=>{
   const flat=data.gaps[k][src].flat();
   return '<tr class="'+(k===$('history').value?'active':'')+'"><th><button>'+k+'</button></th>'+flat.map((x,i)=>
   '<td aria-label="'+labels[Math.floor(i/2)]+(i%2?' every':' checked')+'" class="'+(x>.03?'miss':'')+'">'+gap(x)+'</td>').join('')+'</tr>'
 }).join('');
 for(const b of $('cases').querySelectorAll('button'))b.onclick=()=>{
   $('history').value=b.textContent;
   if(src!=='online')$('visit').value=src;
   render();$('inspect').scrollIntoView()
 }
}
function sample(){return data.traces[$('history').value][$('visit').value]}
function render(){
 const p=$('phase').selectedIndex,s=$('story').selectedIndex;
 $('tracks').innerHTML=sample().map((d,i)=>{
  const [code,a,b]=d[p][s];
  return line(labels[i],code,a.toFixed(5)+' → '+b.toFixed(5))
 }).join('');
 const o=data.oracle.cases[$('history').value];
 $('violet').hidden=!o || $('visit').value!=='G';
 if(!$('violet').hidden){
   const mask=k=>k.toString(2).padStart(16,'0').replaceAll('1','3');
   $('future').innerHTML=line('One shared schedule',mask(data.oracle.common_mask),o.common_loss[p][s].toFixed(5))+
   line('Two in every four',mask(o.framed_mask[p][s]),o.framed_loss[p][s].toFixed(5))+
   line('Eight anywhere',mask(o.flexible_mask[p][s]),o.flexible_loss[p][s].toFixed(5))+
   line('Optimistic bound',mask(o.free_mask[s]),o.free_loss[s].toFixed(5))
 }else{
   $('future').innerHTML='<p>Only G after an i/o swap was tested here.</p><button id="jump">View a spelling return</button>';
   $('jump').onclick=()=>{$('history').value='SG-io-20';$('visit').value='G';render()};
 }
 grid()
}
$('next').onclick=()=>{
 const now=$('phase').selectedIndex*32+$('story').selectedIndex;
 for(let step=1;step<=128;step++){
   const i=(now+step)%128,p=Math.floor(i/32),s=i%32;
   if(sample().some(d=>d[p][s][0].includes('1'))){
    $('phase').selectedIndex=p;$('story').selectedIndex=s;render();return
   }
 }
}
for(const id of ['history','visit','phase','story'])$(id).onchange=render;
$('measure').onchange=grid;$('history').value='SG-io-20';$('phase').value='16';render();
</script></body></html>
"""


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    (directory/'comparison.html').write_text(page(directory))
