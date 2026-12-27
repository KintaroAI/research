"""Offline exploration of F99's audited acquisition and return measurements."""
import hashlib
import json
from pathlib import Path
import sys


PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F99 · Fixing the alphabet</title>
<style>
*{box-sizing:border-box}
body{margin:0 auto;padding:2rem clamp(.8rem,3vw,2rem);max-width:69rem;background:#faf9f5;
color:#172e37;font:16px/1.48 system-ui;font-variant-numeric:tabular-nums}
h1,h2{font-family:Georgia,serif;line-height:1.09;letter-spacing:-.025em;margin:.4em 0}
h1{font-size:clamp(2rem,5vw,3.35rem)}h2{font-size:clamp(1.4rem,3vw,1.85rem)}
small{font-weight:700;letter-spacing:.12em;color:#006b5e}
p{max-width:82ch;margin:.65rem 0}header,section{margin-bottom:1.5rem}
header div,.flex{display:flex;align-items:center;gap:1rem;flex-wrap:wrap;justify-content:space-between}
select{font:inherit;color:#15353d;font-weight:650;padding:.42rem .55rem;background:white;
border:1px solid #a4b9b6;border-radius:.3rem}
label{font-size:.92rem;color:#375662;display:inline-flex;align-items:center;gap:.65rem;flex-wrap:wrap}
section{background:white;border:1px solid #d6dfdf;border-top:3px solid #08715e;border-radius:.25rem;
padding:clamp(.65rem,2vw,1.45rem)}.scroll{overflow:auto}
table{font-size:.9rem;border-collapse:collapse;width:100%;text-align:right}
td,th{white-space:nowrap;padding:.58rem;border-bottom:1px solid #e1e8e8}
th{color:#486066;font-weight:600}
tr>*:first-child{text-align:left;position:sticky;left:0;background:white;color:#172e37}
tr.pass>*{background:#e5f4ee;color:#034b3f}
tr.pass>*:first-child{background:#e5f4ee}
summary,a{color:#016458;font-weight:650}summary{cursor:pointer;margin:.8rem 0}
.note{font-size:.89rem;color:#49636c}
#bars{display:grid;grid-template-columns:repeat(32,1fr);gap:2px;margin:1rem 0}
#bars b{height:1.35rem;background:#9cb6b2;border-radius:2px}#bars b.excess{background:#bd4822}
#bars b.gain{background:#08715e}
#bars b.chosen{outline:2px solid #1b3035;outline-offset:1px}
#slots{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:1rem;margin:.9rem 0}
#slots span{border-left:2px solid #c8dcd8;padding-left:.85rem;color:#486066;font-size:.85rem}
#slots b{font-size:1.27rem;color:#16333d;display:block}
</style></head>
<body>
<header><small>F99 · LANGUAGE · SEED 2701</small>
<div><h1>Fixing the alphabet</h1>
<label>Case<select id="case">
<option value="SG/io">SG · i ↔ o</option><option value="GS/io">GS · i ↔ o</option>
<option value="SG/rs">SG · r ↔ s</option><option value="GS/rs">GS · r ↔ s</option>
<option value="SG/H">SG · Plain</option><option value="GS/H">GS · Plain</option>
</select></label></div>
<p>Can a learner keep a spelling change and spend its remaining updates learning how the stories differ?
SG learned Shakespeare first. GS learned stories first. Both use the same 512 new excerpts.</p>
</header>
<section>
<small>DECISION AT 160</small><h2 id="lock"></h2>
<p id="reason"></p>
<div id="slots"></div>
<p class="note">Gains are decreases in held-out bits per character at 512. Lock compares with
Continuous. Lock + vectors compares with Lock. The last item uses both acquisition limits and four old probes.</p>
</section>
<section>
<div class="flex"><h2>Acquisition</h2><label>Excerpts<select id="step">
<option>16</option><option>32</option><option>64</option><option>128</option><option>144</option>
<option>160</option><option>256</option><option selected>512</option></select></label></div>
<p>Lower is better. Incoming is the assigned learner’s cumulative loss before each update.
The test uses the same learner after the indicated number of excerpts. Both must be at most 0.03 above Full at 512.</p>
<div class="scroll"><table id="scores"><thead><tr><th>Branch</th><th>Incoming</th><th>Δ vs Full</th>
<th>Held out</th><th>Δ vs Full</th><th>Routed test</th><th>Worst old Δ</th></tr></thead><tbody></tbody></table></div>
<p class="note">Green marks qualifying branches at 512. Exact supplies the answer from the start.
The old probes compare routed loss with Frozen. The selected rates use incoming losses through 128, so early
comparisons are retrospective.</p>
<details><summary>Storage, updates and four old probes at 512</summary>
<div class="scroll"><table id="cost"><thead><tr><th>Branch</th><th>Private bytes</th><th>AdamW bytes</th>
<th>Updates</th><th>Old S</th><th>Later S</th><th>Old G</th><th>Later G</th></tr></thead><tbody></tbody></table></div>
<p class="note">Private bytes count the final extra weights and indices, excluding working copies. Updates include
the second rate trial. The old columns give changes in routed bits per character.</p></details>
</section>
<section>
<div class="flex"><h2>First story back</h2><label>Highlight<select id="mode">
<option value="adapt">Lock + vectors</option><option value="lock">Lock</option>
<option value="map">Continuous</option><option value="full">Full</option>
<option value="exact">Exact</option><option value="fixed">Frozen</option></select></label></div>
<p>Each of 32 passages starts from the same end-of-training probabilities for that branch.
Orange marks more than 0.03 extra bits per character over Frozen. Dark green marks an improvement.</p>
<div id="bars"></div>
<label>Inspect passage<select id="visit"></select></label>
<div class="scroll"><table id="returns"><thead><tr><th>Branch</th><th>Initial vote</th><th>Alone</th>
<th>Routed</th><th>Δ vs Frozen</th><th>Mean Δ over 32</th><th>Above limit</th></tr></thead><tbody></tbody></table></div>
<p class="note">Vote is the new branch’s initial routing probability. These are 32 alternative 128-target returns.
The learner gets no return practice. A capacity pass leaves this access test open.</p>
</section>
<a href="summary.json">Measurements</a> · <a href="audit.json">Independent audit</a>
<script>
const data=__DATA__, el=id=>document.getElementById(id), names={fixed:'Frozen',exact:'Exact',
map:'Continuous',lock:'Lock',adapt:'Lock + vectors',full:'Full'};
const fmt=x=>x.toFixed(5), delta=x=>(x>0?'+':'')+fmt(x), sep=x=>x.toLocaleString('en-US');
const row=(mode,vals,pass=false)=>'<tr class="'+(pass?'pass':'')+'"><th>'+names[mode]+'</th>'+
  vals.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const table=(id,fn)=>el(id).tBodies[0].innerHTML=Object.keys(names).map(fn).join('');
el('visit').innerHTML=Array.from({length:32},(_,i)=>'<option>'+(i+1)+'</option>').join('');
function render(){
 const [order,key]=el('case').value.split('/'), item=data[order].conditions[key],
       {decision:d,arms:a,lock:r}=item, step=el('step').value, visit=Number(el('visit').value)-1;
 const held=k=>a[k].points['512'].probes.H.assigned, alphabet=' abcdefghijklmnopqrstuvwxyz';
 const mapping=xs=>xs.map((x,i)=>x===i?'':alphabet[i]+'→'+alphabet[x]).filter(x=>x).join(', ')||'identity';
 el('lock').textContent=r.accepted?'Locked '+mapping(r.permutation):'Declined the lock';
 el('reason').textContent='Reading the largest coefficient in each row gave '+r.readings.map(mapping).join(' · ')+
   ' at 128, 144 and 160. Its gain over Frozen was '+delta(r.gain)+' on excerpts 97–160. '+
   'Identity is declined for gains above 0.03.';
 el('slots').innerHTML=[['Gain from Lock',delta(held('map')-held('lock'))],
  ['Gain from Lock + vectors',delta(held('lock')-held('adapt'))],
  ['Smallest qualifying branch',names[d.smallest]||'Inconclusive']].map(([label,x])=>
   '<span>'+label+'<b>'+x+'</b></span>').join('');
 const full=a.full.points[step];
 table('scores',k=>{
   const p=a[k].points[step],h=p.probes.H;
   return row(k,[fmt(p.online),delta(p.online-full.online),fmt(h.assigned),
     delta(h.assigned-full.probes.H.assigned),fmt(h.routed),delta(p.worst)],
     step==='512'&&d.eligible.includes(k));
 });
 table('cost',k=>row(k,[sep(a[k].private_bytes),sep(a[k].optimizer_bytes),sep(a[k].updates),
   ...['old-S','end-S','old-G','end-G'].map(id=>delta(a[k].points['512'].old[id]))]));
 const over=(k,i)=>a[k].first_return[i]-a.fixed.first_return[i], mode=el('mode').value;
 el('bars').innerHTML=a[mode].first_return.map((_,i)=>{
   const v=over(mode,i), cls=v>.03?'excess':v<0?'gain':'';
   return '<b title="Passage '+(i+1)+' · '+delta(v)+'" class="'+cls+(i===visit?' chosen':'')+'"></b>';
 }).join('');
 table('returns',k=>row(k,[(100*a[k].return_prior[2]).toFixed(2)+'%',fmt(a[k].assigned_return[visit]),
    fmt(a[k].first_return[visit]),delta(over(k,visit)),delta(d.access[k]),d.above[k]+' / 32'],k===mode));
}
document.querySelectorAll('select').forEach(x=>x.addEventListener('change',render));
render();
</script></body></html>
"""


def render(out):
    raw = (out/'summary.json').read_bytes()
    audit = json.loads((out/'audit.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == audit['summary']
    data = json.loads(raw)['orders']
    for order, item in data.items():
        for key, case in item['conditions'].items():
            assert audit['orders'][order][key]['over_limit'] == case['decision']['above']
    (out/'comparison.html').write_text(PAGE.replace('__DATA__', json.dumps(data, separators=(',', ':'))))


if __name__ == '__main__':
    render(Path(sys.argv[1]))
