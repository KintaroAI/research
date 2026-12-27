"""Offline F105 scorecard with paired voting traces."""
import json
from pathlib import Path
import sys

import numpy as np


def page(root):
    data = json.loads((root/'summary.json').read_text())
    rows, traces = [], {}
    for key, case in sorted(data['cases'].items()):
        cells = []
        for rule in ['one', 'two']:
            r = case[rule]
            gap = max(r['gaps'].values())
            cost = r['paid_fraction']
            cells.append(f'<td class="{"miss" if gap>.03 else ""}">{gap:+.5f}</td>'
                         f'<td class="{"miss" if cost>.5 else ""}">{cost:.1%}</td>')
        rows.append(f'<tr><th>{key}</th>{"".join(cells)}</tr>')
        if case['change'] == 'io':
            with np.load(root/'traces'/(key+'.npz')) as z:
                traces[key] = {arm: dict(v=z[arm+'_G_active'].astype(int).tolist(),
                                         p=z[arm+'_G_check'].astype(int).tolist(),
                                         loss=z[arm+'_G_loss'].mean(-1).round(5).tolist())
                               for arm in ('one', 'two')}
    totals = data['totals']
    before, after = (totals[k]['interrupted'] for k in ('one','two'))
    return TEMPLATE.replace('ROWS', ''.join(rows)).replace('TRACES', json.dumps(traces)).replace(
        'COUNTS', f'{before} → {after}')


TEMPLATE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F105 · How long should a backup stay awake?</title>
<style>
body{background:#f4f2ec;color:#132d3c;margin:32px auto;max-width:900px;padding:0 15px;font:16px/1.5 system-ui}
h1{font: bold clamp(30px,5vw,48px)/1.1 Georgia;margin:.35em 0}h2{margin:1.4em 0 .4em}
section{background:white;padding:18px;border-radius:12px}small,b{color:#04675d}
select,button{border:1px solid #92a5af;border-radius:6px;background:white;font:inherit;padding:4px}
button{cursor:pointer}label{display:inline-block;margin:2px 8px 8px 0}
.track{display:grid;grid-template-columns:repeat(16,1fr);gap:3px;margin:6px 0 12px}
i{height:30px;background:#e0e6ea;border-radius:3px}.v{background:#087a70}.p{border-bottom:6px solid #e99428;box-sizing:border-box}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
td,th{padding:6px;border-bottom:1px solid #ddd}th:first-child{text-align:left}.miss{color:#8f301d;background:#ffebe3}
</style><small>F105 &nbsp; / &nbsp; BACKUP VOTING &nbsp; / &nbsp; SEED 2701</small>
<h1>How long should a backup stay awake?</h1>
<p><b>COUNTS interruptions</b> across the 499 spelling returns with a vote. Allowing one
more failed check improved prediction but used too many forecasts on unchanged and repeated text.</p>
<section><strong>Watch one old story return</strong>
<p>Each block covers eight characters. Teal means voting, gray means silent.
Orange marks a paid check. Its result can only affect later blocks.</p>
<label>History <select id="case"></select></label>
<label>Offset <select id="offset"></select></label>
<label>Story <select id="story"></select></label>
<button id="next">Next difference</button><div id="tracks"></div>
<small>Loss in bits per character over the entire 128-character visit. Lower is better.</small></section>
<h2>Where did it miss?</h2>
<p>Orange cells exceed the allowed gap of 0.03 from continuous voting or half the
backup forecasts during the new stream. The gap is the worst of the four average
loss differences. Each case averages all offsets.</p>
<div style="overflow:auto"><table><thead><tr><th>History</th><th colspan="2">Sleep after one</th>
<th colspan="2">Sleep after two</th></tr><tr><th></th><th>Gap</th><th>Cost</th><th>Gap</th><th>Cost</th>
</tr></thead><tbody>ROWS</tbody></table></div>
<p>S and G give the order of Shakespeare and story training. The new stories used
ordinary spelling, swapped i and o, or started with repeated z. The final number
counts story excerpts before the change. <a href="summary.json">All measurements</a></p>
<script>
const data=TRACES, $=k=>document.getElementById(k), cases=Object.keys(data);
const pick=Array.from(document.querySelectorAll('select'));
[cases,[0,8,16,24],Array.from({length:32},(_,i)=>i+1)].forEach((values,k)=>{
  values.forEach(v=>pick[k].add(new Option(v,v)));
  pick[k].onchange=render;
});
function render(){
 const [key,p,s]=pick.map(e=>e.selectedIndex);
 $('tracks').innerHTML=['one','two'].map(k=>{
   const a=data[cases[key]][k], check=a.p[p][s];
   return 'Sleep after '+k+' · '+a.loss[p][s].toFixed(5)+'<div class="track">'+
     a.v[p][s].map((v,i)=>'<i title="'+(i*8+1)+'–'+(i*8+8)+'" class="'+
       (v?'v':'')+(check[i]?' p':'')+'"></i>').join('')+'</div>';
 }).join('');
}
$('next').onclick=()=>{
 let [k,p,s]=pick.map(e=>e.selectedIndex);
 for(let i=0;i<512;i++){
   s=(s+1)%32;
   if(!s){p=(p+1)%4; if(!p)k=(k+1)%4;}
   const d=data[cases[k]];
   if(String(d.one.v[p][s])!==String(d.two.v[p][s])) break;
 }
 [k,p,s].forEach((v,i)=>pick[i].selectedIndex=v);
 render();
};
$('next').click();
</script></html>"""


if __name__ == '__main__':
    out = Path(sys.argv[1])
    (out/'comparison.html').write_text(page(out))
