"""F102. Compare the cost of conditional routing with measured continuation loss."""
import json
from pathlib import Path
import sys


def page(folder):
    report = json.loads((folder / 'summary.json').read_text())
    # Keep only the results needed here so the page works offline.
    data = {'selected': report['selected'], 'orders': {}}
    for key in ('SG', 'GS'):
        results = report['orders'][key]
        scores = {}
        for arm in ('cheap', 'cheap25', 'cheap50', 'full', 'full25', 'full50', 'free', 'flat', 'frozen'):
            row = results['methods'][arm]
            fields = ['loss', 'by_class', 'candidates']
            if arm.endswith(('25', '50')):
                fields.extend(['opened', 'changed', 'helps', 'hurts', 'random'])
                assert 0 <= row['helps'] + row['hurts'] <= row['changed'] <= row['opened'] <= 2048
            assert len(row['by_class']) == 6
            scores[arm] = {k: row[k] for k in fields}
        data['orders'][key] = dict(passes=results['passes'], methods=scores, timing=results['timing'], gpu=results['gpu'])
    encoded = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (folder / 'comparison.html').write_text(HTML.replace('@@RESULTS@@', encoded))


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F102 · When should both branches compete?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#132f35;--low:#486269;--line:#d6e0dc;--sea:#006958;--rust:#a74913;--mist:#e3f2e9}
body{background:#f1f5ef;color:var(--ink);margin:0;font:16px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,95%);margin:30px auto 60px}
header p{max-width:760px;margin:8px 0}
h1,h2{font:normal 30px/1.14 Georgia,serif;margin:5px 0 12px}
h1{font-size:clamp(34px,5vw,55px);letter-spacing:-.035em}
h2{font-size:clamp(24px,3.2vw,30px)}
.kicker{font:700 13px/1.5 monospace;color:var(--sea);text-transform:uppercase;letter-spacing:.09em}
.controls,.grid,.stats{display:grid;gap:16px}
.controls{background:var(--ink);color:white;grid-template-columns:1fr 1fr;align-items:end;
padding:18px;border-radius:12px;margin:22px 0 16px;font-weight:600;font-size:14px}
select,button{font:inherit;cursor:pointer}
select{display:block;width:100%;padding:10px;background:white;color:var(--ink);border:none;border-radius:5px;margin-top:5px}
label,section,.grid>div{min-width:0}
:focus-visible{outline:3px solid #ed9d32;outline-offset:2px}
.grid{grid-template-columns:1.25fr 1fr;margin:16px 0}
section{background:#fffefb;border:1px solid var(--line);padding:20px;border-radius:12px}
p{margin:10px 0}
.note,small{color:var(--low);font-size:14px}
#verdict{background:var(--mist);padding:12px 16px;border-left:4px solid var(--sea);border-radius:5px}
#verdict.miss{background:#fff3e5;border-color:var(--rust)}
.stats{grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.stats b{display:block;font-size:clamp(19px,2.4vw,27px);letter-spacing:-.025em}
.stats small{display:block;font-size:13px}
.stats>div{background:#edf3ef;border-radius:6px;padding:9px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:right;border-bottom:1px solid var(--line);padding:7px 4px;vertical-align:middle}
th{text-align:left;font-weight:600}
thead th{font-size:13px;color:var(--low)}
thead th:not(:first-child){text-align:right}
tr.on{background:var(--mist);font-weight:bold}
td.bad,.bad{color:var(--rust)}
.good,a{color:var(--sea)}
#scores button{padding:0;text-align:left;color:inherit;border:none;background:none;text-decoration:underline;text-decoration-color:#97b5b2;text-underline-offset:3px}
.key{display:inline-block;border:2px solid currentColor;width:11px;height:11px;margin-right:7px;border-radius:50%}
.key.full{border-radius:1px}.key.direct{border-radius:0;transform:rotate(45deg)}
#chart svg{display:block;width:100%;overflow:visible}
.line{display:flex;height:13px;background:#d9e2df;border-radius:6px;overflow:hidden;margin:14px 0 5px}
.line span{display:block}
.line span:first-child{background:var(--sea)}.line span:last-child{background:var(--rust)}
#checks td{white-space:nowrap}
summary{cursor:pointer;font-weight:600}
@media(max-width:850px){.grid{grid-template-columns:1fr}}
@media(max-width:580px){.controls{grid-template-columns:1fr;padding:12px}main{margin-top:18px}section{padding:13px}
 table{font-size:13px}th,td{padding:7px 2px}thead th{font-size:12px}.stats{gap:4px}.stats>div{padding:6px}
 .stats small{font-size:12px}.stats b{font-size:17px}.key{width:9px;height:9px;margin-right:4px}}
</style>
<main>
<header><div class="kicker">F102 &nbsp; / &nbsp; Reusable predictors</div>
<h1>When should both branches compete?</h1>
<p>A selector picks one pair of children. When the choice is close, all four can compete.
The first 32 characters decide who predicts the next 96. The Transformers stay frozen.</p>
<p id="verdict"></p></header>
<div class="controls">
<label>Original training order<select id="order">
<option value="SG">Shakespeare → stories</option><option value="GS">Stories → Shakespeare</option>
</select></label>
<label>Routing policy<select id="arm">
<option value="cheap25">Table · 25th percentile</option><option value="cheap50">Table · 50th percentile</option>
<option value="full25">Full parents · 25th percentile</option><option value="full50">Full parents · 50th percentile</option>
</select></label></div>
<div class="grid">
<section><div class="kicker">2,048 new tests</div><h2>Forecast cost and prediction loss</h2>
<div id="chart"></div>
<p class="note">Lower and farther left is better. The shaded area meets both the 3.2 candidate budget
and the new loss limit. The ring marks the selected policy. Frozen is shown only in the table.</p>
<p class="note">Cost counts Transformers scoring the prefix, including both parents where used.
Each policy also uses one winner for the continuation. One batch timing includes grouping and recomputing the prefix with the winner.</p>
</section>
<section><h2>How do the alternatives compare?</h2>
<table><thead><tr><th>Method</th><th>Cost</th><th>Loss</th><th>vs Free</th></tr></thead>
<tbody id="scores"></tbody></table>
<p class="note">Loss is in bits per character. Positive differences mean worse predictions. Select an underlined policy to inspect it.</p>
<details><summary>How each method works</summary>
<p><b>Table</b> counts transitions between letters and spaces. <b>Full</b> runs the two original parent
Transformers. Each picks one pair unless the gap in its scores is small enough to invite the other pair.</p>
<p><b>Only two</b> always keeps that first pair. <b>25</b> and <b>50</b> refer to percentiles of
the gap on calibration passages. The number of openings on fresh tests can differ.</p>
<p><b>Free</b> lets all four children compete on every prefix. <b>Flat</b> uses four other children
trained with direct competition. <b>Frozen</b> predicts with the original two parents alone.</p>
</details></section></div>
<div class="grid">
<section aria-live="polite"><div class="kicker" id="policy"></div><h2>When did opening help?</h2>
<div id="outcomes"></div>
<p class="note">Wins and losses compare the new winner with the child selected from the first pair.
Random spreads the same number of openings uniformly over new tests. The comparison uses its exact expected loss.</p>
</section>
<section><h2>Did the policy qualify?</h2>
<div id="checks"></div>
<p class="note">The table policy must pass every check in both orders. The two full parents serve as a diagnostic.
The new loss limit is 0.03 above the better of Free and Flat. Each old limit is 0.03 above the better of Frozen and Free.</p>
</section></div>
<section><div class="kicker" id="device"></div><h2>How much time did the batch take?</h2>
<table><thead><tr><th>Policy</th><th>Scored targets</th><th>Time</th><th>Time saved</th></tr></thead>
<tbody id="speed"></tbody></table><p class="note">Median over nine timed runs per policy on 2,560 excerpts, including old probes.
The models already reside on the GPU. Times include routing, prefix forecasts and scoring the entire excerpt again
with the winner. Only the three policies shown here ran with actual selective execution.</p></section>
<section><h2>What survived on each source?</h2>
<table><thead><tr><th>Passages</th><th>Selected</th><th>Free</th><th>Flat</th><th>Frozen</th></tr></thead>
<tbody id="classes"></tbody></table>
<p class="note">Each source contributes 512 new passages. Each is tested twice, once unchanged and once with
<b>i</b> and <b>o</b> exchanged. Each return uses 256 earlier passages. Return scores are separate from the new mean.</p>
<a href="summary.json">Open the full numerical results</a></section>
</main>
<script>
const data=@@RESULTS@@;
const el=id=>document.getElementById(id), number=x=>x.toFixed(5);
const delta=x=>(x>=0?'+':'−')+number(Math.abs(x)), pct=x=>(x*100).toFixed(1)+'%';
const count=x=>x.toLocaleString('en-US');
const names={cheap:'Table · only two',cheap25:'Table · 25',cheap50:'Table · 50',full:'Full · only two',
 full25:'Full · 25',full50:'Full · 50',free:'Free',flat:'Flat',frozen:'Frozen'};
const type=k=>k.startsWith('cheap')?'cheap':k.startsWith('full')?'full':'direct';
const color=k=>({cheap:'#006958',full:'#a74913',direct:'#4d5b91'})[type(k)];
const status=x=>x?'Pass':'Miss';
const short=['Shakespeare','Shakespeare i↔o','Stories','Stories i↔o','Old Shakespeare','Old stories'];
function plot(m,arm,limit){
 const keys=Object.keys(names).filter(k=>k!=='frozen');
 const losses=keys.map(k=>m[k].loss);
 const min=Math.min(...losses,limit),max=Math.max(...losses,limit);
 const span=Math.max(.01,max-min);
 const x=v=>79+(v-2)*97,y=v=>262-(v-min)/span*223;
 let svg='<svg viewBox="0 0 500 315" role="img" aria-label="Candidates versus loss. Exact values in the adjacent table." font-size="14" fill="#37555a">';
 svg+='<rect x="63" y="'+y(limit)+'" width="'+(x(3.2)-63)+'" height="'+(278-y(limit))+'" fill="#def2e5"/>';
 for(let i=0;i<=4;i++){
  const value=min+i*span/4,cy=y(value);
  svg+='<path d="M63 '+cy+'H483" stroke="#cfdad6" stroke-dasharray="3 4"/>'+
       '<text x="54" y="'+(cy+5)+'" text-anchor="end">'+value.toFixed(3)+'</text>'+
       '<text x="'+x(i+2)+'" y="295" text-anchor="middle">'+(i+2)+'</text>';
 }
 svg+='<path d="M63 20V278H483" fill="none" stroke="#8ba4a1"/>'+
      '<text x="63" y="13">Bits per character</text><text x="270" y="313" text-anchor="middle">Mean Transformer candidates</text>';
 for(const group of ['cheap','full']){
  const pairs=keys.filter(k=>type(k)===group).map(k=>[x(m[k].candidates),y(m[k].loss)].join(','));
  svg+='<polyline points="'+pairs.join(' ')+'" fill="none" stroke="'+color(group)+'" stroke-width="2"/>';
 }
 for(const k of [...keys.filter(k=>k!==arm),arm]){
  const s=m[k],cx=x(s.candidates),cy=y(s.loss);
  svg+='<g transform="translate('+cx+','+cy+')" fill="'+color(k)+'" stroke="white" stroke-width="1.4"><title>'+
       names[k]+' · '+s.candidates.toFixed(3)+' candidates · '+number(s.loss)+' bits per character</title>';
  if(k===arm)svg+='<circle r="12" stroke="'+color(k)+'" fill="none" stroke-width="2"/>';
  svg+=type(k)==='cheap'?'<circle r="6"/>':'<rect width="11" height="11" x="-5.5" y="-5.5" transform="rotate('+(k==='full'?0:45)+')"/>';
  svg+='</g>';
 }
 el('chart').innerHTML=svg+'</svg>';
}
function draw(){
 const arm=el('arm').value,o=data.orders[el('order').value],m=o.methods,s=m[arm],hard=m[type(arm)];
 const limit=Math.min(m.free.loss,m.flat.loss)+.03;
 plot(m,arm,limit);
 el('scores').innerHTML=Object.entries(names).map(([k,name])=>{
  const r=m[k],key='<span aria-hidden="true" style="color:'+color(k)+'" class="key '+type(k)+'"></span>';
  const link=k.endsWith('25')||k.endsWith('50')?'<button value="'+k+'">'+name+'</button>':name;
  return '<tr class="'+(k===arm?'on':'')+'"><th scope="row">'+key+link+'</th><td>'+r.candidates.toFixed(3)+
   '</td><td>'+number(r.loss)+'</td><td>'+(k==='free'?'—':delta(r.loss-m.free.loss))+'</td></tr>';
 }).join('');
 for(const b of el('scores').querySelectorAll('button'))b.onclick=()=>{el('arm').value=b.value;draw();el('arm').focus()};
 el('policy').textContent=names[arm]+' · '+el('order').value;
 el('outcomes').innerHTML='<div class="stats">'+
  [[count(s.opened),'Opened both pairs'],[count(s.changed),'Changed winner'],[pct(s.opened/2048),'Share opened']]
   .map(([n,label])=>'<div><b>'+n+'</b><small>'+label+'</small></div>').join('')+'</div>'+
  '<div class="line"><span style="width:'+pct(s.helps/Math.max(s.opened,1))+'"></span>'+
  '<span style="margin-left:auto;width:'+pct(s.hurts/Math.max(s.opened,1))+'"></span></div>'+
  '<p><b class="good">'+count(s.helps)+' helped</b> · '+count(s.opened-s.helps-s.hurts)+' unchanged · '+
  '<b class="bad">'+count(s.hurts)+' hurt</b></p>'+
  '<table><thead><tr><th>Decision</th><th>Loss</th><th>vs selected</th></tr></thead><tbody>'+
  [['Selected',s.loss],['Only two',hard.loss],['Random',s.random]].map(([label,v])=>
   '<tr><th>'+label+'</th><td>'+number(v)+'</td><td>'+(label==='Selected'?'—':delta(v-s.loss))+'</td></tr>').join('')+'</tbody></table>';
 const tests=[['Candidates',s.candidates,3.2],['Only two',s.loss,hard.loss,true],['Random',s.loss,s.random,true],['New mean',s.loss,limit],
  ...[4,5].map(i=>[short[i],s.by_class[i],Math.min(m.free.by_class[i],m.frozen.by_class[i])+.03])];
 el('checks').innerHTML='<b>'+ (type(arm)==='full'?'Diagnostic only':status(o.passes[arm])+' in this order')+'</b>'+
  '<table><thead><tr><th>Check</th><th>Value</th><th>Limit</th></tr></thead><tbody>'+
  tests.map(([name,v,t,strict],i)=>{const ok=strict?v<t:v<=t;
   return '<tr><th>'+name+'</th><td class="'+(ok?'good':'bad')+'">'+(ok?'✓':'×')+' '+v.toFixed(i?5:3)+'</td><td>'+
    (strict?'&lt; ':'≤ ')+t.toFixed(i?5:3)+'</td></tr>'}).join('')+'</tbody></table>';
 el('device').textContent=o.gpu;
 el('speed').innerHTML=['cheap25','cheap50','free'].map(k=>{
   const t=o.timing[k];
   return '<tr class="'+(arm===k?'on':'')+'"><th scope="row">'+names[k]+'</th><td>'+count(t.targets)+'</td>'+
     '<td>'+t.median_ms.toFixed(1)+' ms</td><td>'+pct(1-t.median_ms/o.timing.free.median_ms)+'</td></tr>';
 }).join('');
 el('classes').innerHTML=short.map((label,i)=>'<tr><th scope="row">'+label+'</th>'+
  [arm,'free','flat','frozen'].map(k=>'<td>'+m[k].by_class[i].toFixed(4)+'</td>').join('')+'</tr>').join('');
}
el('verdict').textContent=data.selected?names[data.selected]+' qualified across both training orders.':
 'Neither table threshold qualified across both training orders.';
if(!data.selected)el('verdict').className='miss';
el('arm').value=data.selected||'cheap25';
for(const id of ['order','arm'])el(id).onchange=draw;
draw();
</script></html>
"""


if __name__ == '__main__':
    page(Path(sys.argv[1]))
