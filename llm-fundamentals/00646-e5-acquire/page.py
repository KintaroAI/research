"""F646. Per-color inspector for the verified acquisition curve."""
from hashlib import sha256
import json
from pathlib import Path
import sys

FIELDS = ("rows","panels","reversal_pairs","ties")


def build(out):
    audit = json.loads((out/"audit.json").read_bytes())
    if not all(sha256((out/f).read_bytes()).hexdigest()==h for f,h in audit["files"].items()):
        raise ValueError("changed archive")
    rows = []
    for r in audit["history"]:
        points = [[c["scores"][k] for k in FIELDS] for c in r["colors"]]
        points.insert(1,[r["unused"][k] for k in FIELDS])
        rows.append([r["step"],points])
    (out/"index.html").write_text(PAGE.replace("HISTORY",json.dumps(rows,allow_nan=False)))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F646 · Four memory slots</title>
<style>
*{box-sizing:border-box}body{max-width:930px;margin:auto;padding:clamp(16px,4vw,42px);
background:#f4f4ef;color:#142d33;font-family:system-ui;line-height:1.5}
header{font:700 12px monospace;letter-spacing:.13em;color:#49615c}
h1{font-size:clamp(24px,4vw,37px);line-height:1.12;letter-spacing:-.03em;margin:.5em 0}
p{max-width:76ch;font-size:15px}main{padding:16px;background:white;border:1px solid #d9e2df;border-radius:12px}
section,label{display:flex;flex-wrap:wrap;align-items:center;gap:12px}section{justify-content:space-between}
select{font:inherit;border-radius:6px;padding:6px;border:1px solid #94aba8;background:#fff;color:inherit}
svg{display:block;width:100%;font:16px monospace;margin-top:8px}
table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right}
h2{font-size:18px}td,th{border-bottom:1px solid #d9e2df;padding:9px 4px}
th:first-child,td:first-child{text-align:left}th{font-size:13px}b{color:#01635b}
em{font-style:normal;color:#873e16;font-weight:700}small{display:block;margin:1em 0}
@media(max-width:540px){main{padding:9px}table{font-size:13px}th{font-size:11px}label{font-size:14px}}
</style>
<header>F646 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</header>
<h1>Can four slots remember who gave a box to whom?</h1>
<p>The adapter trains on red boxes. Ask about the same eight pairs with another color.
A panel requires eight correct answers across both questions, verbs and name orders.</p>
<main>
<section><label>Measure <select id="metric">
<option>Correct answers</option><option>Complete panels</option>
<option>Both actor orders</option><option>Ties</option></select></label>
<label>Compare with <select id="group"></select></label></section>
<svg viewBox="0 0 780 310" role="img" aria-label="Scores by optimizer steps"></svg>
<section><b>● Red · trained</b><em id="legend"></em><span>Optimizer steps →</span></section>
</main>
<h2 id="name"></h2>
<table><thead><tr><th>Step</th><th>Red</th><th>Other</th>
<th>Difference in points</th></tr></thead><tbody></tbody></table>
<small>Ties count as errors. The dotted line on answer accuracy marks 48/64.
A pass also requires all four verb and role groups to reach 9/16, lower KL and at least one complete
panel. The last two red checkpoints must both pass. Other colors are diagnostic only.</small>
<script>
const data=HISTORY
const names=['Red','All seven other colors','Blue','Green','Yellow','White','Black','Orange','Pink']
const pick=id=>document.getElementById(id)
for(let i=1;i<names.length;i++)pick('group').add(new Option(names[i],i))
function draw(){
 const j=+pick('group').value,m=pick('metric').selectedIndex,base=[64,8,32,64][m],n=j===1?base*7:base
 const x=t=>65+t*680/1024,y=p=>255-p*2.25
 let svg='',table='',a=[],b=[]
 for(const p of [0,25,50,75,100]){
  svg+='<path d="M65 '+y(p)+' h680" stroke="#d6ded8"/><text x="56" y="'+(y(p)+5)+'" text-anchor="end">'+p+'%</text>'
 }
 if(m===0)svg+='<path d="M65 '+y(75)+' h680" stroke="#71817d" stroke-dasharray="4 4"/>'
 for(const [t,v] of data){
  const first=v[0][m],second=v[j][m],l=first/base*100,r=second/n*100
  svg+='<text x="'+x(t)+'" y="284" text-anchor="middle">'+t+'</text>'
  a.push([x(t),y(l)]);b.push([x(t),y(r)])
  table+='<tr><td>'+t+'</td><td>'+first+'/'+base+'</td><td>'+second+'/'+n+'</td><td>'+(l-r).toFixed(1)+'</td></tr>'
 }
 for(const [line,color] of [[a,'#01635b'],[b,'#ae541d']]){
   svg+='<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+line.map(p=>p.join(',')).join(' ')+'"/>'
   for(const [cx,cy] of line)svg+='<circle cx="'+cx+'" cy="'+cy+'" r="5" fill="'+color+'" stroke="white"/>'
 }
 document.querySelector('svg').innerHTML=svg
 document.querySelector('tbody').innerHTML=table
 pick('legend').textContent='● '+names[j]+' · diagnostic'
 pick('name').textContent=pick('metric').selectedOptions[0].textContent+' · red versus '+names[j].toLowerCase()
}
pick('group').onchange=pick('metric').onchange=draw;draw()
</script></html>"""


if __name__=="__main__":
    build(Path(sys.argv[1]))
