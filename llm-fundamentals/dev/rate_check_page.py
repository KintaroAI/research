"""F148: offline comparison of the four training trajectories."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def collect(out):
    review = json.loads((out/'verified.json').read_text())
    rows = {}
    for name, result in review['fits'].items():
        raw = (out/f'{name}.json').read_bytes()
        assert sha256(raw).hexdigest() == result['record_sha']
        info = json.loads(raw)
        trace = info['trace']
        assert len(trace) == result['updates'] and info['validation'] == result['validation']
        means = [[sum(col)/100 for col in zip(*trace[i:i+100])] for i in range(0, len(trace), 100)]
        rows[name] = dict(valid=result['validation'], report=result['report'], collapse=result['collapse'],
                          stop=result['stop'], trace=means, weights=info['weight_rms'])
    return dict(rows=rows, trial=review['trial'], implicated=review['rate_implicated'])


PAGE = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F148 · Rate and graph replay</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#162f3a;background:#faf9f5;font:16px/1.56 system-ui,sans-serif}
main{max-width:970px;margin:auto;padding:3.5rem 1.2rem}
h1,h2{font:600 2rem/1.12 Georgia,serif;letter-spacing:-.025em;margin:1em 0 .35em}
h1{margin:.2em 0 .36em;font-size:clamp(2.15rem,5.8vw,3.8rem)}
p{margin:.55em 0;max-width:80ch}
small,.note{color:#47616b}.eyebrow{font-size:.78rem;font-weight:700;letter-spacing:.14em;text-transform:uppercase}
.controls{display:flex;gap:1.25rem;align-items:center;flex-wrap:wrap;margin:1.5rem 0 .5rem}
label,select{font:inherit;color:inherit}select{padding:.34em .5em;border:1px solid #8fa5a4;border-radius:.3em;background:white;max-width:100%}
label{display:flex;gap:.45em;align-items:center;max-width:100%}
[hidden]{display:none}svg{width:100%;display:block;touch-action:pan-y}
svg text{fill:#47616b;font:14px system-ui,sans-serif}
.read{display:grid;grid-template-columns:1fr 1fr;gap:.35rem 1.5rem;font-variant-numeric:tabular-nums}
.read>div{display:flex;align-items:center;justify-content:space-between}
.key{font-weight:650;white-space:nowrap}.key::before{content:"";display:inline-block;width:1.7em;border-top:3px solid;vertical-align:middle;margin-right:.6em}.eager::before{border-top-style:dashed}
.step{margin:1rem 0 .5rem;font-variant-numeric:tabular-nums}input{flex:1;accent-color:#345b65}output{min-width:4em}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;font-size:.95em;font-variant-numeric:tabular-nums}
th,td{padding:.6rem .5rem;border-bottom:1px solid #c5d0cd;white-space:nowrap}th:first-child,td:first-child{text-align:left;padding-left:0}
@media(max-width:620px){main{padding:1.4rem 1rem}.read{grid-template-columns:1fr}.controls{gap:.55em}.step{margin:.3rem 0}h2{font-size:1.5em}
thead{display:none}tbody,tr{display:block}tr{display:grid;grid-template-columns:1fr 1fr;gap:.25rem .9rem;border-bottom:1px solid #c5d0cd;padding:.6rem 0}
td{border:0;text-align:left;padding:0;font-size:.93em}td:first-child{grid-column:1/-1}
td::before{display:block;color:#47616b;font-size:.89em}
td:nth-child(2)::before{content:"Validation"}td:nth-child(3)::before{content:"Report"}
td:nth-child(4)::before{content:"Correct bytes"}td:nth-child(5)::before{content:"Collapse"}}
</style>
<main>
<div class=eyebrow>F148 · TinyStories · Dense · seed 1461</div>
<h1>Learning rate and graph replay</h1>
<p id=answer></p>
<p>All four runs start from the same weights and read the same 8 × 2,048 bytes at each step.
Graph replays a captured sequence of GPU operations. Eager submits each operation separately.
Both ramp to their assigned learning rate in 1,000 steps and then hold it.</p>
<div class=controls>
<label>Measure <select id=metric>
<option value=bpb>Validation bits per byte</option>
<option value=loss>Training loss in nats</option>
<option value=norm>Gradient norm</option>
<option value=q>Query activation RMS</option><option value=k>Key activation RMS</option>
<option value=v>Value activation RMS</option>
<option value=wq>Query weight RMS</option><option value=wk>Key weight RMS</option>
<option value=wv>Value weight RMS</option>
</select></label>
<label id=layers hidden>Layer <select id=layer><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
<label><input type=checkbox id=log> Log scale</label></div>
<svg id=plot role=img aria-label="Selected metric by number of updates"></svg>
<label class=step>Update <output id=count></output><input type=range id=step min=0 step=1></label>
<div class=read id=values aria-live=polite></div>
<p id=hint class=note></p>
<h2>Scores at 20,000 updates</h2>
<div class=scroll><table><thead><tr><th>Update mode and rate</th><th>Validation</th><th>Report</th><th>Correct bytes</th><th>Collapse</th></tr></thead><tbody id=scores></tbody></table></div>
<p>Lower bits per byte mean the model assigned more probability to the actual next byte.
Validation covers 524,288 bytes. Report scores and accuracy cover a separate 8,388,608 bytes.</p>
<p>A collapse means a rise of at least 0.50 bits per byte from a previous validation best
at or below 1.5, or a nonfinite result after reaching that level.
A fit qualifies at 1.5 or below on both sets with no validation setback over 0.10 from step 6,000 onward.
The low rate also requires agreement within 0.05 on the report text.</p>
<p class=note>One start on one RTX 3090. Correlated changes in the scales of attention projections
cannot identify the underlying mechanism. Stability beyond 20,000 updates needs a separate test.</p>
</main>
<script>
const D=__DATA__, $=id=>document.getElementById(id), names=Object.keys(D.rows)
const fmt=x=>x.toLocaleString('en-US'), val=x=>x==null?'—':x.toFixed(4)
const ink={'graph-high':'#a13522','eager-high':'#8a5500','graph-low':'#006a5a','eager-low':'#315e9a'}
function key(name){
 const [mode,rate]=name.split('-')
 return '<span class="key '+mode+'" style="color:'+ink[name]+'">'+(mode==='graph'?'Graph':'Eager')+' · '+(rate==='high'?'0.0015':'0.0003')+'</span>'
}
$('answer').textContent=(D.implicated?'Both higher-rate runs collapsed, including the eager run.':'The cause of the earlier collapse remains open.')+
 (D.trial?' The lower rate qualified in both modes for a longer trial.':' The lower rate missed the requirements for a longer trial.')
$('scores').innerHTML=names.map(name=>{
 const r=D.rows[name]
 return '<tr>'+[key(name),r.stop?'Stopped':val(r.valid.at(-1).bpb),val(r.report?.bpb),
 r.report?(100*r.report.accuracy).toFixed(2)+'%':'—',r.collapse==null?'Untested':r.collapse?'Yes':'No'].map(x=>'<td>'+x+'</td>').join('')+'</tr>'
}).join('')
let steps=[],data={},active=10000,X,Y
function read(){
 active=steps[Number($('step').value)]
 $('count').textContent=fmt(active)
 $('values').innerHTML=names.map(name=>'<div>'+key(name)+'<strong>'+val(data[name].get(active))+'</strong></div>').join('')
 $('marker').innerHTML='<path d="M'+X(active)+' 18V258" stroke="#173744" opacity=".5"/>'+names.map(name=>{
 const z=data[name].get(active)
 return z==null?'':'<circle r="4" fill="'+ink[name]+'" stroke="white" cx="'+X(active)+'" cy="'+Y(z)+'"/>'
 }).join('')
}
function draw(){
 const m=$('metric').value,w=m.startsWith('w'),t=m==='loss'||m==='norm',j='qkv'.indexOf(m.at(-1)),log=$('log').checked
 $('layers').hidden=!w
 $('hint').textContent=w?'Root mean square across all weights of the chosen projection in this layer, sampled every 100 steps.':
 t?'Each value averages the last 100 updates. Loss is measured before learning and gradient norm before clipping.':
 (m==='bpb'?'Each dot scores the same 256 validation rows.':'Each dot shows the root mean square of first-layer projections on the first eight validation rows.')+' Lines connect observations.'
 for(const name of names){
  const r=D.rows[name]
  data[name]=new Map(w?r.weights.map((a,i)=>[i*100,a[Number($('layer').value)-1][j]]):
    t?r.trace.map((a,i)=>[100*(i+1),a[m==='norm'?1:0]]):r.valid.map(a=>[a.step,m==='bpb'?a.bpb:a.first_rms[j]]))
 }
 steps=Array.from(new Set(names.flatMap(k=>[...data[k].keys()]))).sort((a,b)=>a-b)
 const end=steps.at(-1)||1, W=Math.max(310,$('plot').clientWidth), right=W-25
 $('plot').setAttribute('viewBox','0 0 '+W+' 298')
 const f=v=>log?Math.log10(Math.max(v,1e-8)):v
 const values=names.flatMap(k=>[...data[k].values()]).map(f)
 const lo=log?Math.floor(Math.min(...values)):0
 const hi=log?Math.max(lo+1,Math.ceil(Math.max(...values))):Math.max(.01,Math.max(...values)*1.04)
 X=x=>61+(right-61)*x/end
 Y=v=>258-239*(f(v)-lo)/(hi-lo)
 let svg=''
 const divisions=log?Math.min(6,hi-lo):5
 for(let i=0;i<=divisions;i++){
  const p=lo+(hi-lo)*i/divisions,v=log?10**p:p,y=Y(v)
  svg+='<path d="M61 '+y+'H'+right+'" stroke="#d1dcd9"/><text x="53" y="'+(y+5)+'" text-anchor="end">'+Number(v.toPrecision(3))+'</text>'
 }
 const nx=W<500?4:5
 for(let i=0;i<=nx;i++){
  const n=end*i/nx
  svg+='<text x="'+X(n)+'" y="282" text-anchor="middle">'+(n>=1000?n/1000+'k':n)+'</text>'
 }
 for(const name of names){
  const pts=[...data[name]],color=ink[name]
  svg+='<polyline points="'+pts.map(([x,y])=>X(x)+','+Y(y)).join(' ')+'" stroke="'+color+'" fill="none" stroke-width="2.4" '+(name.startsWith('eager')?'stroke-dasharray="6 4"':'')+'/>'
  if(!w&&!t)for(const [x,y] of pts)svg+='<circle r="3.2" fill="'+color+'" cx="'+X(x)+'" cy="'+Y(y)+'"/>'
 }
 $('plot').innerHTML=svg+'<g id="marker"></g>'
 $('step').max=steps.length-1
 $('step').value=steps.reduce((i,n,j)=>Math.abs(n-active)<Math.abs(steps[i]-active)?j:i,0)
 read()
}
$('metric').onchange=()=>{$('log').checked=['q','k','v','norm'].includes($('metric').value);draw()}
$('layer').onchange=$('log').onchange=draw
$('step').oninput=read
$('plot').onpointermove=event=>{
 const x=event.clientX-$('plot').getBoundingClientRect().left
 $('step').value=steps.reduce((i,n,j)=>Math.abs(X(n)-x)<Math.abs(X(steps[i])-x)?j:i,0)
 read()
}
window.addEventListener('resize',draw)
draw()
</script></html>'''


def page(out):
    data = json.dumps(collect(out), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (out/'comparison.html').write_text(PAGE.replace('__DATA__', data))


if __name__ == '__main__':
    page(Path(sys.argv[1]))
