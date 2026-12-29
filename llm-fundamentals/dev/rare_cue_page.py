"""Explore the two failed F145 Dense controls, including all recorded decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from rare_cue import cases

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which digit came first? · F145</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f1ea;color:#172d36;font:16px/1.5 system-ui,sans-serif}
main{max-width:990px;margin:auto;padding:2rem 1rem 3rem}header{border-top:4px solid #163743;padding:1rem 0}
small,.meta{color:#4f6064;font-size:.85rem}h1,h2{margin:.4rem 0;font:normal clamp(2.1rem,6vw,3.9rem)/1.1 Georgia,serif}
h2{font-size:1.6rem}p{margin:.65rem 0}header p{max-width:73ch}section{padding:1.25rem;background:white;margin-top:1rem;border-radius:10px}
label{font-weight:600;color:#334b53;font-size:.88rem}select,input,button{font:inherit;padding:.4rem;background:white;border:1px solid #819295;border-radius:5px;color:#123846}
button{cursor:pointer}button:hover,button:focus,button[aria-pressed=true]{background:#153c49;color:white}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem;margin:.85rem 0}
#track{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin:1rem 0 .45rem;font-size:clamp(.65rem,2vw,.92rem)}
#track span{text-align:center;padding:.4rem 0;background:#e1ebe8;border-top:3px solid #acbdb9}
#track .near{background:#b5d3ec}#track .signal{background:#0c675d;color:white}#track .noise{background:#944117;color:white}
#track .edge{border-left:2px solid #657c83}
.line{display:grid;grid-template-columns:6.2rem 1fr 9rem;gap:.65rem;align-items:center;margin:.5rem 0;font-variant-numeric:tabular-nums}
.track{position:relative;height:1.5rem;background:#ebefed}.fill{height:100%;background:#678490}
.track.target:after{content:'';position:absolute;top:-4px;bottom:-4px;left:90%;border-left:1px dashed #172d36}
.line strong{text-align:right;font-size:.88rem}.focus{background:#0c675d}.decoy{background:#944117}
table{border-collapse:collapse;width:100%;font:1rem/1.3 ui-monospace,monospace}
th,td{text-align:center;padding:.48rem .1rem;border-bottom:2px solid white}
th:first-child{text-align:left;width:20%}.good{background:#d2ede3}.bad{background:#f5dace}.other{background:#e3e9ec}.match{border-top:3px solid #944117}
@media(max-width:520px){.line{grid-template-columns:4.5rem 1fr 7.4rem;gap:.25rem;font-size:.83rem}
.line strong{font-size:.75rem}section{padding:.8rem}th,td{font-size:.8rem}main{padding:1rem .55rem 2rem}}
</style>
<main><header><small>F145 &nbsp; / &nbsp; DENSE PILOTS &nbsp; / &nbsp; 29 DECEMBER 2026</small>
<h1>Which digit came first?</h1>
<p>Two digits appear in 2,048 bytes. Dense must predict the first when it reaches the question mark. It missed the 90% floor on both pilots. The comparison with pooled attention stopped here.</p>
</header>
<div class="controls">
<label>Pilot <select id="pilot"><option value="1450">Random · 480 updates</option><option value="1453">Centered · 960 updates</option></select></label>
<label>Cue block <select id="block"><option>1</option><option>5</option><option>9</option></select></label>
<label>Weights <select id="weights"><option value="final">Final</option><option value="initial">Initial</option></select></label>
</div>
<section><h2>When the digits disagree</h2>
<div id="chart" aria-live="polite"></div>
<p class="meta" id="foot"></p>
<p>Each of 64 held fillers has eight possible answers. Seven differ from the second digit. The dashed mark shows how often Dense needed to pick the first digit.</p>
</section>
<section><h2>Change only the first digit</h2>
<div class="controls"><label>Filler <select id="example"></select></label><button id="miss">Next decoy error</button></div>
<div id="track"></div><p id="context"></p><table id="matrix"></table>
<p class="meta">Each column is a separate input. Green marks the correct answer, peach a copied decoy and grey a different error. The line above a digit marks the coincidence excluded from the chart.</p>
</section>
<p class="meta">The pilots differ in training budget, placement, initialization and filler. They cannot isolate the effect of centering. This synthetic test leaves single-digit recall without a decoy open.</p></main>
<script>
const data=__DATA__, get=id=>document.getElementById(id)
for(let i=0;i<64;i++){get('example').add(new Option((i+1)+' / 64',i))}
function draw(){
  const b=+get('block').value, start=(b-1)*16, weights=get('weights').value
  const run=data[get('pilot').value], rows=run[weights]
  const selected=+get('example').value, ix=start+selected
  const [p,q,d]=run.examples[ix]
  get('track').innerHTML=Array.from({length:16},(_,i)=>{
    const j=i+1
    const cls=j===b?'signal':j===b+1?'noise':j===16?'near':''
    return '<span class="'+cls+'">'+j+'</span>'
  }).join('')
  const counts=[0,0,0]
  let paired=0
  for(let i=start;i<start+64;i++){
    const decoy=run.examples[i][2]
    rows[i].forEach((answer,label)=>{
      if(label===decoy){if(answer===label)paired++;return}
      counts[answer===label?0:answer===decoy?1:2]++
    })
  }
  get('chart').innerHTML=counts.map((n,i)=>{
    const pct=100*n/448
    return '<div class="line"><span>'+['First digit','Decoy','Other'][i]+'</span><div class="track '+
      (i===0?'target':'')+'"><div class="fill '+['focus','decoy',''][i]+'" style="width:'+pct+
      '%"></div></div><strong>'+n+'/448 · '+pct.toFixed(1)+'%</strong></div>'
  }).join('')
  get('foot').textContent='Including the 64 matching cases, Dense returned the correct digit '+(counts[0]+paired)+' times in 512.'
  get('context').textContent='The answer occupies byte '+p+'. The second digit is '+d+' at byte '+q+'. The query is byte 2,048.'
  get('matrix').innerHTML='<thead><tr><th>Answer</th>'+Array.from({length:8},(_,i)=>
    '<th class="'+(i===d?'match':'')+'">'+i+'</th>').join('')+'</tr></thead><tbody>'+
    '<tr><th>Dense</th>'+rows[ix].map((pred,j)=>
      '<td class="'+(j===pred?'good':pred===d?'bad':'other')+'">'+pred+'</td>').join('')+'</tr></tbody>'
  let next=null
  for(let step=1;step<=64;step++){
    const i=start+(selected+step)%64
    if(rows[i].some((v,k)=>v!==k && run.examples[i][2]===v)){next=i-start;break}
  }
  get('miss').disabled=next===null
  get('miss').onclick=()=>{get('example').value=next;draw()}
}
for(const name of ['pilot','block','example','weights'])get(name).onchange=draw
draw()
</script></html>
"""


def render(folder):
    data = {}
    for seed in [1450, 1453]:
        row = json.loads((folder/f'decoy-Dense-{seed}.json').read_text())
        probe = cases('decoy', row['probe'], row['centered'], held=True)
        if row['held'] != probe.identity():
            raise ValueError('changed probe')
        examples = []
        for x in probe.x[:, 0]:
            first, last = np.flatnonzero(x < 56).tolist()
            examples.append([first+1, last+1, int(x[last])-48])
        data[seed] = dict(examples=examples, initial=row['initial']['predictions'],
                          final=row['final']['predictions'])
    path = folder/'comparison.html'
    path.write_text(PAGE.replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    render(parser.parse_args().folder)
