"""F648. Standalone viewer built from verified, matched F646 and F648 archives."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build(red,out,html=None):
    old,data = [json.loads((root/"audit.json").read_bytes()) for root in (red,out)]
    if data["red_sha256"]!=digest(red/"audit.json") or any(
            digest(root/f)!=h for root,a in ((red,old),(out,data)) for f,h in a["files"].items()):
        raise ValueError("changed archive")
    if [r["step"] for r in data["history"]]!=[0,128,256,512,768,1024]:
        raise ValueError("incomplete schedule")
    payload = dict(history=data["history"],passed=data["passed"],
                   initial=data["reference"]["probe"]["initial"]["loss"])
    encoded = json.dumps(payload,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (html or out/"index.html").write_text(PAGE.replace("__DATA__",encoded),encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F648 · Training with four box colors</title>
<style>
*{box-sizing:border-box}
:root{--ink:#182f35;--muted:#53686a;--rule:#d8e0dc;--paper:#fffefa;--red:#ad4329;--blue:#006b71}
body{margin:auto;max-width:1120px;padding:clamp(16px,4vw,42px);background:#f4f4ef;
color:var(--ink);font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.tools,.legend,.heading{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{border-top:3px solid var(--ink);padding-top:14px;justify-content:space-between;
font:700 12px ui-monospace,monospace;letter-spacing:.12em;color:var(--muted)}
h1{font:500 clamp(32px,4.4vw,49px)/1.04 Georgia,serif;letter-spacing:-.035em;margin:24px 0 12px}
h2{font-size:20px;letter-spacing:-.02em;line-height:1.25;margin:0}
p{max-width:82ch;margin:6px 0 18px}
#finding{font-weight:600;border-left:3px solid var(--blue);padding-left:12px}
main{background:var(--paper);border:1px solid var(--rule);padding:clamp(12px,2.3vw,24px);border-radius:12px}
label{color:var(--muted);font-size:13px;font-weight:600}
select{display:block;color:var(--ink);font:500 15px system-ui;background:white;border:1px solid #a6b7b8;
border-radius:6px;padding:7px 10px;margin-top:4px;min-height:40px;width:100%}
.tools{align-items:end;justify-content:space-between}
.controls{display:flex;flex-wrap:wrap;gap:12px}
.legend{font-weight:650;padding-bottom:7px;font-size:14px}
.red{color:var(--red)}.varied{color:var(--blue)}
.plots{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(315px,1fr);gap:24px;align-items:center;margin-top:18px}
figure{margin:0;min-width:0}
svg{display:block;width:100%;height:262px;font:12px ui-monospace,monospace;overflow:visible}
figcaption,#explain,footer,.sub{font-size:13px;color:var(--muted)}
figcaption{text-align:center}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px}
th,td{border-bottom:1px solid var(--rule);padding:9px 5px}
th:first-child,td:first-child{text-align:left}
thead th{font-size:13px;white-space:nowrap}
tbody th{font-weight:500}
#curve tr:nth-last-child(-n+2){background:#edf4f1}
#curve tr:hover{background:#e0eeeb}
#explain{border-top:1px solid var(--rule);margin:18px 0 0;padding-top:12px}
.heading{justify-content:space-between;margin-top:28px}
#verdict{font-weight:700;font-size:13px;border:1px solid currentColor;padding:4px 10px;border-radius:20px}
#checks{background:var(--paper);border:1px solid var(--rule)}
#checks td,#checks th{padding:9px 12px}
#checks td{font-weight:650;white-space:nowrap}
.met{color:#096956}.miss{color:#9b341b;background:#fff0e7}
#checks small{color:var(--muted);font-size:13px;font-weight:400;margin-left:6px}
footer{margin-top:18px}
@media(max-width:850px){.plots{grid-template-columns:1fr;gap:16px}.legend{padding-bottom:0}}
@media(max-width:540px){
body{font-size:14px}header{font-size:11px}.controls{width:100%;gap:8px}.controls label{width:100%}
svg{height:215px;font-size:11px}
table{font-size:13px}thead th{font-size:12px}
#checks td,#checks th{padding:8px 5px}
#checks small{display:block;margin:2px 0 0;font-size:12px}
}
</style></head><body>
<header><span>F648 &nbsp; / &nbsp; FROZEN MEMORY</span><span>8 NAME PAIRS</span></header>
<h1>Does varying the box color help memory?</h1>
<p>One run trained on red boxes. The other rotated through red, blue, green and yellow.
Both used the same eight pairs of people and the same number of updates. The reader answered
who gave or received the box.</p>
<p id="finding"></p>
<main>
<div class="tools">
<div class="controls">
<label>Box color<select id="group"></select></label>
<label>Measure<select id="metric"></select></label>
</div>
<div class="legend"><span class="red">● Red only</span><span class="varied">◆ Four colors</span></div>
</div>
<div class="plots">
<figure><svg id="chart" role="img" aria-label="Fraction correct across six checkpoints"></svg>
<figcaption>Optimizer updates · shaded checkpoints determine the result</figcaption></figure>
<table id="curve" aria-label="Scores at each update"><thead><tr><th>Step</th><th class="red">Red only</th>
<th class="varied">Four colors</th><th>Δ count</th></tr></thead><tbody></tbody></table>
</div>
<p id="explain" aria-live="polite"></p>
</main>
<div class="heading"><h2>Did four-color training pass?</h2><span id="verdict"></span></div>
<p><span id="timing"></span> Every requirement must hold at both checkpoints.
Each complete panel needs eight correct
answers across two name orders, two verbs and two questions. A tie counts as an error.</p>
<table id="checks" aria-label="Thresholds and individual checkpoint results"><thead>
<tr><th>Requirement</th><th>768</th><th>1,024</th></tr></thead><tbody></tbody></table>
<footer>White, black, orange and pink supplied no training updates in either run. Both runs
used normalization from the full training bank. These results cover familiar names and questions
under one initialization. They do not measure generalization to new people.</footer>
<script>
const data=__DATA__
const el=id=>document.getElementById(id)
const names=['Red','Blue','Green','Yellow','White','Black','Orange','Pink']
const groups=['Four unused colors','Red','Four training colors',...names.slice(1)]
const metrics=[
 ['rows','Correct answers',64,'A correct answer is the untied top choice.'],
 ['panels','Complete panels',8,'A panel requires all eight answers for one name pair and one color.'],
 ['role_pairs','Both questions',32,'Both giver and recipient must be correct for the same sentence.'],
 ['reversal_pairs','Both name orders',32,'Ask the same question after reversing the names. Both answers must be correct.'],
 ['ties','Tied answers',64,'Equal scores for the top two choices count as errors. Lower is better.']]
for(const [i,g] of groups.entries())el('group').add(new Option(g,i))
for(const [i,m] of metrics.entries())el('metric').add(new Option(m[1],i))
const delta=n=>n>0?'+'+n:n<0?'−'+(-n):'0'
function value(arm,g,k){
 if(g===0)return arm.unused[k]
 if(g===2)return arm.training[k]
 return arm.colors[g===1?0:g-2].scores[k]
}
function draw(){
 const g=+el('group').value,[key,label,base,msg]=metrics[+el('metric').value]
 const n=base*(g===0||g===2?4:1)
 const series=data.history.map(d=>[d.step,value(d.red,g,key),value(d.varied,g,key)])
 el('curve').tBodies[0].innerHTML=series.map(([t,a,b])=>
  '<tr><th scope="row">'+t+'</th><td>'+a+'/'+n+'</td><td>'+b+'/'+n+'</td><td>'+delta(b-a)+'</td></tr>').join('')
 const part=g===0?'White, black, orange and pink. ':g===2?'Red, blue, green and yellow. ':''
 el('explain').textContent=part+msg+' Δ is the four-color count minus the red-only count.'
 const svg=el('chart'),w=svg.clientWidth,h=svg.clientHeight
 const x=t=>45+(w-64)*t/1024,y=v=>h-28-(h-46)*v
 svg.setAttribute('viewBox','0 0 '+w+' '+h)
 svg.setAttribute('aria-label',groups[g]+', '+label.toLowerCase()+'. Exact values are in the adjacent table.')
 const text=(x,y,s,anchor='middle')=>'<text x="'+x+'" y="'+y+'" fill="#53686a" text-anchor="'+anchor+'">'+s+'</text>'
 let chart='<rect x="'+(x(768)-8)+'" y="8" width="'+(x(1024)-x(768)+16)+'" height="'+(h-31)+'" fill="#edf4f1"/>'
 for(const p of [0,.25,.5,.75,1]){
  chart+='<path d="M45 '+y(p)+' H'+x(1024)+'" stroke="#d8e0dc"/>'+text(37,y(p)+4,(p*100)+'%','end')
 }
 for(const [t] of series)chart+=text(x(t),h-6,t)
 if(key==='rows'&&(g===0||g===1)){
  const line=y(g===0?.5:.75)
  chart+='<path d="M45 '+line+' H'+x(1024)+'" stroke="#596f70" stroke-dasharray="4 4"/>'
  chart+=text(50,line-7,'Minimum','start')
  el('explain').textContent+=' The dashed line marks the minimum for the four-color run.'
 }
 for(const j of [1,2]){
  const color=j===1?'#ad4329':'#006b71'
  const pts=series.map(d=>[x(d[0]),y(d[j]/n)])
  chart+='<polyline fill="none" stroke="'+color+'" stroke-width="2.5" points="'+pts.map(p=>p.join(',')).join(' ')+'"/>'
  for(const [i,[a,b]] of pts.entries()){
   const shape=j===1?'<circle r="5" fill="#fffefa" stroke="'+color+'" stroke-width="2.4"/>':
    '<path d="M0 -5 L5 0 L0 5 L-5 0 Z" fill="'+color+'"/>'
   chart+='<g transform="translate('+a+' '+b+')"><title>'+series[i][0]+' updates · '+(j===1?'Red only':'Four colors')+' · '+series[i][j]+'/'+n+'</title>'+shape+'</g>'
  }
 }
 svg.innerHTML=chart
}
function checks(){
 const passed=data.passed
 const last=data.history.at(-1),before=last.red,after=last.varied
 el('finding').textContent='At 1,024 updates, four-color training got '+after.unused.rows+
   '/256 answers right on unused colors, compared with '+before.unused.rows+
   '/256 for red-only training. On red boxes, the two runs scored '+
   after.colors[0].scores.rows+'/64 and '+before.colors[0].scores.rows+'/64, respectively.'
 const steps=data.history.slice(-2).filter(d=>d.decision.passed).map(d=>d.step)
 el('timing').textContent=steps.length===2?'Both checkpoints passed.':steps.length===1?
   'Only the checkpoint at '+steps[0].toLocaleString('en-US')+' updates passed.':'Neither checkpoint passed.'
 el('verdict').textContent=passed?'Passed both checkpoints':'Did not pass'
 el('verdict').className=passed?'met':'miss'
 const items=[
 ['red_answers','Red answers','At least 48 of 64',d=>d.varied.colors[0].scores.rows+'/64'],
 ['red_cells','Weakest red group','At least 9 of 16 for each verb and role',d=>Math.min(...d.varied.colors[0].scores.cells.flat())+'/16'],
 ['red_panel','Red panels','At least 1 complete panel',d=>d.varied.colors[0].scores.panels+'/8'],
 ['red_loss','Red loss','Below the initial KL of '+data.initial.toFixed(3),d=>d.varied.colors[0].loss.toFixed(3)],
 ['unused_answers','Unused colors','At least 128 correct answers',d=>d.varied.unused.rows+'/256'],
 ['unused_better','Answer gain','Beat red only on unused colors',d=>delta(d.changes.unused.answer_delta)],
 ['net_panels','Panel gain','At least 4 more on unused colors',d=>delta(d.changes.unused.net)],
 ['gain_pairs','Name pairs with new panels','At least 3 pairs',d=>d.changes.unused.pairs.length+'/8'],
 ['gain_colors','Unused colors with new panels','At least 2 colors',d=>d.changes.unused.colors.length+'/4'],
 ['collapsed','Repeated name order','Zero complete panels',d=>d.varied.training.collapsed_panels+d.varied.unused.collapsed_panels]]
 el('checks').tBodies[0].innerHTML=items.map(([k,title,rule,fn])=>'<tr><th scope="row">'+title+
  '<small>'+rule+'</small></th>'+data.history.slice(-2).map(d=>{
   const ok=d.decision[k]
   return '<td class="'+(ok?'met':'miss')+'">'+fn(d)+(ok?' ✓':' ✕')+'</td>'
  }).join('')+'</tr>').join('')
}
for(const id of ['group','metric'])el(id).addEventListener('change',draw)
checks();draw()
new ResizeObserver(draw).observe(el('chart'))
</script></body></html>"""


if __name__=="__main__":
    if len(sys.argv) not in (3,4):
        sys.exit("usage: python page.py RED OUT [HTML]")
    build(*map(Path,sys.argv[1:]))
