"""Build the offline F654 learning curves and per-combination histories."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def build(out):
    audit = json.loads((out/"audit.json").read_text())
    for f,h in audit["files"].items():
        if sha256((out/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    if [row["step"] for row in audit["history"]]!=[0,128,256,512,768,1024,1280,1536,1792,2048]:
        raise ValueError("incomplete history")
    payload = {k:audit[k] for k in ("shared","history","pairs","colors","passed")}
    encoded = json.dumps(payload,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (out/"index.html").write_text(PAGE.replace("__DATA__",encoded),encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F654 · Which combinations stay solved?</title>
<style>
*{box-sizing:border-box}
:root{--ink:#162e36;--dull:#4f6669;--line:#d1ddd9;--a:#a43d27;--b:#006b71}
body{max-width:1080px;margin:auto;padding:clamp(14px,3vw,36px);
font:15px/1.5 system-ui,sans-serif;color:var(--ink);background:#f7f7f1;font-variant-numeric:tabular-nums}
header,.row{display:flex;align-items:center;flex-wrap:wrap;gap:12px;justify-content:space-between}
header{border-top:3px solid;padding-top:12px;font:bold 12px ui-monospace,monospace;letter-spacing:.08em}
h1{font:500 clamp(32px,4vw,48px)/1.04 Georgia,serif;letter-spacing:-.035em;margin:24px 0 8px}
p{max-width:88ch;margin:8px 0 18px}h2{font-size:20px;letter-spacing:-.025em;margin:0}
section{margin:22px 0;border:1px solid var(--line);background:#fffefa;padding:clamp(10px,2vw,22px);border-radius:12px}
label,footer,.sub{font-size:13px;color:var(--dull)}select{color:var(--ink);font:inherit;font-size:15px;
min-height:40px;border:1px solid #93aeaa;border-radius:5px;background:white;padding:6px 10px;margin:3px 0}
b.r{color:var(--a)}b.v{color:var(--b)}
#finding{font-weight:600;border-left:3px solid var(--b);padding-left:12px}
#chart{width:100%;display:block;height:238px;overflow:visible;font:12px ui-monospace,monospace}
#matrix{display:grid;grid-template-columns:minmax(68px,1.5fr) repeat(10,minmax(0,1fr));gap:3px}
.tile{min-width:0;background:#edf0eb;text-align:center;border-radius:3px;font-size:13px;padding:4px 0}
.yes{background:var(--b);color:white}.was{background:#f9e4c9;color:#8a3422}
.axis{font-weight:600;text-align:center;color:var(--dull);font-size:12px}
.who{font-size:13px;align-self:center}.group{grid-column:1/-1;font-size:12px;text-transform:uppercase;
letter-spacing:.08em;margin:10px 0 2px;font-weight:700;color:var(--dull)}
table{border-collapse:collapse;width:100%;text-align:right;font-size:14px}
td,th{padding:5px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
#end{font-weight:600;color:var(--dull)}
@media(max-width:600px){#chart{height:211px;font-size:11px}table{font-size:12px}
th,td{padding:5px 2px}.axis{writing-mode:vertical-rl;transform:rotate(180deg);justify-self:center}
.who{font-size:11px}.tile{font-size:11px;align-content:center}
#matrix{gap:2px;grid-template-columns:74px repeat(10,minmax(0,1fr))}
header{font-size:10px}.controls{display:flex;flex-direction:column}select{width:100%}}
</style></head><body>
<header><span>F654 &nbsp; / &nbsp; MEMORY</span><span>2,048 UPDATES · 8 PAIRS</span></header>
<h1>Which combinations stay solved?</h1>
<p>Two readers learned who gave or received a box. One trained only on red boxes.
The other saw red, blue, green and yellow. Neither trained on white, black, orange or pink.</p>
<p id="finding"></p>
<section><div class="row"><h2>Learning over time</h2>
<span><b class="r">● Red only</b> &nbsp; <b class="v">◆ Four colors</b></span></div>
<div class="controls"><label>Box color <select id="group"></select></label>
<label>Measure <select id="metric"><option value="rows">Correct answers</option>
<option value="panels">Complete panels</option><option value="role_pairs">Both questions</option>
<option value="reversal_pairs">Both name orders</option><option value="ties">Ties</option></select></label></div>
<svg id="chart" role="img" aria-label="Measured values over optimizer updates"></svg>
<div class="sub">Optimizer updates. Shading marks the two checkpoints in the final test.</div>
<p id="explain" class="sub"></p>
<table id="curve"><thead><tr><th>Update</th><th>Red only</th><th>Four colors</th><th>Difference</th></tr></thead><tbody></tbody></table>
</section>
<section><div class="row"><h2>All 32 unused combinations</h2>
<label>Training <select id="mode"><option value="varied">Four colors</option><option value="red">Red only</option></select></label></div>
<p id="turn" class="sub"></p>
<p class="sub">Each check means all eight answers were correct for that pair and color.
A cross marks a combination lost since the preceding observation. A dot means it remained unsolved.</p>
<div id="matrix" role="group" aria-label="Solved combinations by update"></div></section>
<h2 id="end"></h2><p id="why"></p>
<footer>Two verbs, two name orders and two questions make eight answers per panel.
Ties count as errors. These are sampled checkpoints with one initialization, familiar
names and input normalization from all eight colors. Only a small input projection
changed. The language model stayed frozen.</footer>
<script>
const data=__DATA__, el=id=>document.getElementById(id), rows=data.history
const groups=['Four unused colors','Four training colors',...data.colors.map(c=>c[0].toUpperCase()+c.slice(1))]
for(const [i,s] of groups.entries())el('group').add(new Option(s,i))
const metrics={rows:[64,'An untied correct answer.'],panels:[8,'All eight answers must be correct.'],
 role_pairs:[32,'Both questions about the same sentence must be correct.'],
 reversal_pairs:[32,'The same question must be right for both orders of the names.'],
 ties:[64,'Ties for the highest score count as errors. Lower is better.']}
function draw(){
 const g=+el('group').value,k=el('metric').value,n=metrics[k][0]*(g<2?4:1)
 const get=a=>g===0?a.unused[k]:g===1?a.training[k]:a.colors[g-2].scores[k]
 const s=rows.map(r=>[r.step,get(r.red),get(r.varied)])
 el('curve').tBodies[0].innerHTML=s.map(([t,a,b])=>'<tr><th>'+t+'</th><td>'+a+'/'+n+'</td><td>'+
   b+'/'+n+'</td><td>'+(b>a?'+':'')+(b-a)+'</td></tr>').join('')
 el('explain').textContent=metrics[k][1]+' Difference is the four-color count minus the red-only count.'
 const svg=el('chart'),w=svg.clientWidth,h=svg.clientHeight
 const x=t=>39+(w-58)*t/2048,y=v=>h-27-(h-45)*v
 svg.setAttribute('viewBox','0 0 '+w+' '+h)
 const label=(u,v,s,a='middle')=>'<text x="'+u+'" y="'+v+'" fill="#4f6669" text-anchor="'+a+'">'+s+'</text>'
 let html='<rect x="'+(x(1792)-6)+'" width="'+(x(2048)-x(1792)+12)+'" y="8" height="'+(h-31)+'" fill="#e6f1ee"/>'
 for(const j of [0,.25,.5,.75,1])html+='<path d="M39 '+y(j)+' H'+x(2048)+'" stroke="#d1ddd9"/>'+label(33,y(j)+4,j*100+'%','end')
 for(const [t] of s)if(t%512===0||(w>460&&t%256===0)||(w>740))html+=label(x(t),h-6,t)
 for(const j of [1,2]){
  const c=j===1?'#a43d27':'#006b71',p=s.map(a=>[x(a[0]),y(a[j]/n)])
  html+='<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+p.map(d=>d.join(',')).join(' ')+'"/>'
  for(const [i,[a,b]] of p.entries())html+='<g transform="translate('+a+' '+b+')"><title>'+s[i][0]+
   ' updates · '+(j===1?'Red only':'Four colors')+' · '+s[i][j]+'/'+n+'</title>'+
   (j===1?'<circle r="5" fill="#fffefa" stroke="'+c+'" stroke-width="2"/>':'<path d="M0 -5 L5 0 L0 5 L-5 0 Z" fill="'+c+'"/>')+'</g>'
 }
 svg.innerHTML=html
}
function matrix(){
 const arm=el('mode').value,last=rows.at(-1).transition[arm].unused
 el('turn').textContent='From 1,792 to 2,048 updates this reader kept '+last.kept.length+' combinations, gained '+
    last.gained.length+' and lost '+last.lost.length+'.'
 let s='<div></div>'+rows.map(r=>'<div class="axis">'+r.step+'</div>').join('')
 for(let c=4;c<8;c++){
  s+='<div class="group">'+data.colors[c]+'</div>'
  for(const [i,pair] of data.pairs.entries()){
   s+='<div class="who">'+pair.join(' / ')+'</div>'
   let prev=false
   for(const r of rows){
    const ok=r[arm].colors[c].solved.includes(i)
    const name=[pair.join(' and '),data.colors[c],r.step+' updates',ok?'solved':prev?'lost':'unsolved'].join(' · ')
    s+='<span title="'+name+'" aria-label="'+name+'" class="tile '+(ok?'yes':prev?'was':'')+'">'+(ok?'✓':prev?'×':'·')+'</span>'
    prev=ok
   }
  }
 }
 el('matrix').innerHTML=s
}
const last=rows.at(-1),a=last.varied.unused,b=last.red.unused,u=data.shared
el('finding').textContent='At 2,048 updates the four-color reader solved '+a.panels+' of 32 unused panels and the red-only reader solved '+
 b.panels+'. Of the four-color successes, '+u.panels.length+' were also correct at 1,792.'
el('end').textContent=data.passed?'Passed the persistence test':'The persistence test fell short'
const count=rows.slice(-2).filter(d=>d.decision.passed).length
el('why').textContent='The original transfer requirements held at '+count+' of two final checkpoints. The same '+
 u.panels.length+' solved combinations spanned '+u.pairs.length+' name pairs and '+u.colors.length+
 ' unused colors. The test required both checkpoints to pass and at least four shared combinations across three pairs and two colors.'
for(const k of ['group','metric'])el(k).addEventListener('change',draw)
el('mode').addEventListener('change',matrix)
draw();matrix()
new ResizeObserver(draw).observe(el('chart'))
</script></body></html>"""


if __name__=="__main__":
    build(Path(sys.argv[1]))
