"""Self-contained F151 reader for the verified trajectories and timing samples."""
import json
from pathlib import Path
import sys

PAGE = '''<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>F151 · A bound on attention scores</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#faf9f5;color:#162f3a;font:16px/1.55 system-ui,sans-serif}
main{max-width:1020px;margin:auto;padding:3rem 1.25rem}
h1,h2,h3{font:600 1.8rem/1.13 Georgia,serif;letter-spacing:-.02em;margin:1em 0 .3em}
h1{font-size:clamp(2.15rem,6vw,3.5rem);margin:.2em 0 .4em}
h3{font-size:1.35rem;margin:0 0 .5em}
p{max-width:78ch;margin:.6rem 0}
small,.note{color:#47616b}.kicker{font-size:.78em;font-weight:750;letter-spacing:.14em;text-transform:uppercase}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.4rem}
article{background:#fff;border:1px solid #d1dcd9;padding:1rem;border-radius:.4rem}
.controls{display:flex;gap:1rem;align-items:center;justify-content:space-between;flex-wrap:wrap;margin:1.4rem 0 .85rem}
select{padding:.36em .6em;border:1px solid #99aaa8;background:white;border-radius:.35em;font:inherit;color:inherit;max-width:100%}
label{display:flex;align-items:center;gap:.45rem;max-width:100%;font-size:.95rem}
input{flex:1 1 auto;min-width:2em;accent-color:#185a77}.slide{flex:1 1 18rem}
output{font-variant-numeric:tabular-nums;min-width:4em}
svg{display:block;width:100%;touch-action:pan-y}svg text{font:13px system-ui;fill:#47616b}
.line{display:flex;justify-content:space-between;gap:.5em;font-variant-numeric:tabular-nums;font-weight:650}
.plain{color:#ab462c}.rms{color:#006b61}.line span:first-child:before{content:'';display:inline-block;width:1.25rem;vertical-align:middle;margin-right:.4em;border-top:3px solid}
.plain span:first-child:before{border-top-style:dashed}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%;font-size:.94rem}
td,th{text-align:right;border-bottom:1px solid #c5d0cd;padding:.55em .35em}
td:first-child,th:first-child{text-align:left;padding-left:0}
@media(max-width:700px){main{padding:1.4rem .85rem}.grid{grid-template-columns:1fr;gap:.75em}article{padding:.75rem}h2{font-size:1.4rem}
thead{display:none}tbody,tr{display:block}tr{display:grid;grid-template-columns:1fr 1fr;gap:.25rem .9rem;border-bottom:1px solid #c5d0cd;padding:.5rem 0}
td{border:0;text-align:left;padding:0;font-size:.92em}td:first-child{grid-column:1/-1;font-weight:650}
td[data-label]::before{display:block;color:#47616b;font-size:.9em;content:attr(data-label)}}
</style>
<main>
<div class=kicker>F151 · TinyStories · 20,000 updates · seed 1461</div>
<h1>A bound on attention scores</h1>
<p>Can we preserve learning at a high rate by keeping queries and keys from growing too large?
At each byte, the modified reader divides each head’s query and key vectors by their own root mean square with a small stabilizing term.
The resulting score magnitude is at most eight before rounding. Values are unchanged.</p>
<p>Dense reads all earlier bytes. Cross reads nearby bytes in detail and compresses older blocks.
The four fits start from matching weights within each architecture. All use the same training text
and the same 0.0015 peak learning rate.</p>
<div class=controls>
<label>Measure <select id=metric>
<option value=bpb>Validation bits per byte</option><option value=near_one>Saturated out of 512</option>
<option value=bits>Attention entropy in bits</option><option value=query_rms>Query RMS</option>
<option value=key_rms>Key RMS</option><option value=norm>Gradient norm</option>
</select></label>
<label class=slide>Update <output id=count></output><input type=range min=0 max=9 id=tick step=1 value=8></label>
</div>
<div class=grid id=panels></div>
<p id=caption class=note></p>
<h2>Held stories and update cost</h2>
<table><thead><tr><th>Reader</th><th>Report bits / byte</th><th>Correct bytes</th><th>Update time</th><th>Peak memory</th></tr></thead>
<tbody id=scores></tbody></table>
<p class=note>The final report scores cover 8,388,608 held bytes. The separate timing test uses
15 synchronized samples of 16 full updates per reader, including data gathering and optimizer work.
Each table entry gives the median time per update and the largest peak allocation on one RTX 3090.</p>
<h2>What counts as a rescue?</h2>
<p>A collapse requires a loss increase of at least half a bit from an earlier best at or below 1.5,
or a later nonfinite result. To count as rescued, a reader must stay usable and finish no more than
0.05 bits per byte above the original reader’s best validation loss. When the original remains usable,
the same margin applies to the final report scores. Usable fits score at most 1.5 on both sets and avoid a validation setback above 0.10 from 6,000 onward.</p>
<p id=decision></p>
<p class=note>One start. The plain Dense trajectory is the verified F148 control on this same device.
All timing samples are fresh. A low saturation count alone cannot establish useful learning.
The diagnostic uses the first layer on eight fixed validation rows. It includes the last query
in each of 16 blocks in all four heads and counts the distributions putting more than
99.9% on one key. The measurements use double precision on saved weights.</p>
</main>
<script>
const D=__DATA__, el=id=>document.getElementById(id), arms=['Dense','Cross']
const fmt=x=>x.toLocaleString('en-US'), fixed=(x,k=4)=>x==null?'—':x.toFixed(k)
const ink=['#ab462c','#006b61'], steps=[0,500,1200,3000,6000,7700,10000,12000,15400,20000]
const rows=Object.keys(D.fits), headings=Array.from(document.querySelectorAll('th'),h=>h.textContent)
el('panels').innerHTML=arms.map(a=>'<article><h3>'+a+'</h3><svg role="img" aria-label="'+a+' training curves" id="'+a+'"></svg><div id="'+a+'Values"></div></article>').join('')
el('scores').innerHTML=arms.flatMap(a=>[a,a+'RMS']).map(n=>{
 const r=D.fits[n].report,t=D.benchmark[n]
 return '<tr>'+[n.replace('RMS',' + RMS'),fixed(r?.bpb),r?fixed(100*r.accuracy,2)+'%':'Stopped',
 fixed(t.median_ms,2)+' ms',fmt(Math.round(t.peak_MiB))+' MiB'].map((z,i)=>'<td '+(i?'data-label="'+headings[i]+'"':'')+'>'+z+'</td>').join('')+'</tr>'
}).join('')
el('decision').textContent=arms.map(a=>{
 const pair=D.pairs[a], overhead=100*(D.benchmark[a+'RMS'].relative_ms-1)
 return a+(pair.mode==='inconclusive'?' was inconclusive':(pair.passed?' passed the ':' missed the ')+pair.mode+' test')+
 '. Normalization changed its median update time by '+(overhead>=0?'+':'')+fixed(overhead,1)+'%.'
}).join(' ')
let selected=15400
function chart(){
 const metric=el('metric').value, grad=metric==='norm', log=grad||metric.endsWith('rms')
 const data={},layout=grad?Array.from({length:200},(_,i)=>(i+1)*100):steps
 el('tick').max=layout.length-1
 let best=layout.reduce((i,x,j)=>Math.abs(x-selected)<Math.abs(layout[i]-selected)?j:i,0)
 el('tick').value=best
 selected=layout[best]
 el('count').textContent=fmt(selected)
 for(const n of rows){
  const r=D.fits[n]
  data[n]=grad?r.training.map((v,i)=>[(i+1)*100,v[1]]):r.validation.map(v=>[v.step,metric==='bpb'?v.bpb:v.attention[metric]])
 }
 const f=y=>log?Math.log10(Math.max(y,1e-8)):y, values=rows.flatMap(n=>data[n].map(p=>f(p[1])))
 const lo=log?Math.floor(Math.min(...values)):0,hi=log?Math.ceil(Math.max(...values)):metric==='near_one'?512:Math.ceil(Math.max(...values))
 for(const arm of arms){
  const svg=el(arm),width=Math.max(270,svg.clientWidth)
  svg.setAttribute('viewBox','0 0 '+width+' 230')
  const X=n=>48+(width-67)*n/20000,Y=y=>193-179*(f(y)-lo)/Math.max(hi-lo,.000001)
  let plot=''
  for(let i=0;i<=4;i++){
   const q=lo+(hi-lo)*i/4,y=log?10**q:q
   plot+='<path d="M48 '+Y(y)+'H'+X(20000)+'" stroke="#d1dcd9"/><text x="41" y="'+(Y(y)+5)+'" text-anchor="end">'+Number(y.toPrecision(3))+'</text>'
   plot+='<text x="'+X(i*5000)+'" y="219" text-anchor="middle">'+(i?i*5+'k':'0')+'</text>'
  }
  plot+='<path d="M'+X(selected)+' 10V193" stroke="#51696a" opacity=".6"/>'
  let legend=''
  for(const [i,n] of [arm,arm+'RMS'].entries()){
   const pts=data[n], color=ink[i]
   plot+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" '+(i?'':'stroke-dasharray="6 4"')+' points="'+pts.map(([x,y])=>X(x)+','+Y(y)).join(' ')+'"/>'
   for(const [x,y] of pts) if(!grad||x===selected)plot+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="'+(x===selected?5:2.7)+'" stroke="white" fill="'+color+'"/>'
   const v=pts.find(p=>p[0]===selected)?.[1]
   legend+='<div class="line '+(i?'rms':'plain')+'"><span>'+(i?'Normalized':'Plain')+'</span><span>'+fixed(v,metric==='near_one'?0:4)+'</span></div>'
  }
  svg.innerHTML=plot
  el(arm+'Values').innerHTML=legend
  svg.onpointermove=ev=>{
   const x=ev.clientX-svg.getBoundingClientRect().left
   const choice=layout.reduce((i,z,j)=>Math.abs(X(z)-x)<Math.abs(X(layout[i])-x)?j:i,0)
   if(layout[choice]!==selected){selected=layout[choice];chart()}
  }
 }
 el('caption').textContent=(log?'The vertical axis is logarithmic. ':'')+
 (grad?'Each point averages the previous 100 updates before clipping.':metric==='bpb'?'Lower is better on the same 524,288 validation targets. Dots mark checkpoints.':
 'First layer, eight fixed validation rows. Dots mark checkpoints.')
}
el('metric').onchange=chart
el('tick').oninput=()=>{const i=Number(el('tick').value);selected=el('metric').value==='norm'?100*(i+1):steps[i];chart()}
window.addEventListener('resize',chart)
chart()
</script></html>'''


def render(out):
    data = json.loads((out/'verified.json').read_text())
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (out/'comparison.html').write_text(PAGE.replace('__DATA__', payload))


if __name__ == '__main__':
    render(Path(sys.argv[1]))
