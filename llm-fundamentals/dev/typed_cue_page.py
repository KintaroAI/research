"""Write the offline F147 probe viewer using recorded final-checkpoint decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from typed_cue import cases, HELD, TASKS, STARTS, PILOT, PROBE
from rare_cue import ARMS

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One digit in 2,048 · F147</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f2f1ea;color:#172d36;font:16px/1.5 system-ui,sans-serif}
main{max-width:990px;margin:auto;padding:2rem 1rem 3rem}header{border-top:4px solid #163743;padding:1rem 0}
small,.meta{color:#4f6064;font-size:.85rem}h1,h2{margin:.4rem 0;font:normal clamp(2.1rem,6vw,3.9rem)/1.1 Georgia,serif}
h2{font-size:1.6rem}p{margin:.65rem 0}header p{max-width:73ch}section{padding:1.25rem;background:white;margin-top:1rem;border-radius:10px}
label{font-weight:600;color:#334b53;font-size:.88rem}select,input,button{font:inherit;padding:.4rem;background:white;border:1px solid #819295;border-radius:5px;color:#123846}
button{cursor:pointer}button:disabled{opacity:.55;cursor:default}button:hover,button:focus,button[aria-pressed=true]{background:#153c49;color:white}
.controls{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem;margin:.85rem 0}
#track{display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin:1rem 0 .45rem;font-size:clamp(.65rem,2vw,.92rem)}
#track span{text-align:center;padding:.4rem 0;background:#e1ebe8;border-top:3px solid #acbdb9}
#track .near{background:#b5d3ec}#track .signal{background:#0c675d;color:white}#track .noise{background:#944117;color:white}
#track .edge{border-left:2px solid #657c83}
.line{display:grid;grid-template-columns:6.2rem 1fr 9rem;gap:.65rem;align-items:center;margin:.5rem 0;font-variant-numeric:tabular-nums}
.track{position:relative;height:1.5rem;background:#ebefed}.fill{height:100%;background:#678490}
.track:after{content:'';position:absolute;top:-4px;bottom:-4px;left:90%;border-left:1px dashed #172d36}
.line strong{text-align:right;font-size:.88rem}.focus{background:#0c675d}.muted{background:#a3b2b8}
table{border-collapse:collapse;width:100%;font:1rem/1.3 ui-monospace,monospace}
th,td{text-align:center;padding:.48rem .1rem;border-bottom:2px solid white}
th:first-child{text-align:left;width:20%}.good{background:#d2ede3}.bad{background:#f5dace}.match{border-top:3px solid #944117}
@media(max-width:520px){.line{grid-template-columns:4.5rem 1fr 7.4rem;gap:.25rem;font-size:.83rem}
.line strong{font-size:.75rem}section{padding:.8rem}th,td{font-size:.8rem}main{padding:1rem .55rem 2rem}}
</style>
<main><header><small>F147 &nbsp; / &nbsp; HELD RECALL &nbsp; / &nbsp; 29 DECEMBER 2026</small>
<h1>One digit in 2,048 bytes</h1>
<p>Can a reader copy one distant digit? Compare a full block of repetitions with a single byte, then put a lowercase distractor in the next block.</p>
<p id="setup" class="meta"></p></header>
<section><h2>Did the full reader qualify?</h2>
<table id="overview"></table>
<p class="meta">Lowest accuracy over all distances and any conflicting indices. Dense needed at least 90% for each pilot and main start. Cross ran only after both starts qualified. Its column shows the weaker of its two starts. A dash indicates a stopped test.</p></section>
<div id="detail"><div class="controls" id="tasks"></div>
<div class="controls">
<label>Cue block <select id="block"><option>1</option><option>5</option><option>9</option></select></label>
<label>Start <select id="seed"><option value="1470">Pilot 1470</option><option selected>1471</option><option>1472</option></select></label>
<label id="filter"><input type="checkbox" id="conflict" checked> Different indices only</label></div>
<section><h2>Where is the cue?</h2>
<div id="track"></div><p id="path"></p>
<p class="meta">Each square holds 128 bytes. Dense and Exact read all blocks directly. Cross reads the last two blocks directly. Vertical lines divide four older ranges, each contributing one mean key and value per head. Earlier layers can relay information.</p>
</section>
<section><h2>Correct answers</h2>
<div id="chart" aria-live="polite"></div>
<p class="meta" id="foot"></p>
<p id="explain"></p><p>When a task qualifies, Exact has the same starting weights and channel groups as Cross, with full attention. Dense also mixes all channels. Local never gets remote summaries. Erased removes them from the trained Cross at test time.</p>
</section>
<section><h2>Change only the answer</h2>
<div class="controls"><label>Filler <select id="example"></select></label><button id="miss">Next Cross error</button></div>
<p id="context"></p><table id="matrix"></table>
<p class="meta">All eight alternatives appear here. Green cells match the digit. Peach cells are errors. Each column is a separate model input.</p>
</section>
<p class="meta">Main starts share 64 held fillers per distance. The pilot uses another 64. Each cue condition has separate fits. The answer comes from eight logits after a fixed question mark. These runs test synthetic recall only.</p></div></main>
<script>
const data=__DATA__, get=id=>document.getElementById(id)
let task='1'
get('setup').textContent=data.setup
get('overview').innerHTML='<tr><th>Copies</th><th>Pilot</th><th>Dense<br>1471</th><th>Dense<br>1472</th><th>Cross<br>min.</th></tr>'+
  ['128','16','1','typed'].map(t=>'<tr><th>'+(t==='typed'?'1 + letter':t)+'</th>'+
    data[t].worst.map(v=>v===null?'<td>—</td>':'<td class="'+(v>=.9?'good':'bad')+'">'+(100*v).toFixed(1)+'%</td>').join('')+'</tr>').join('')
for(const [key,name] of [['128','128 copies'],['16','16 copies'],['1','One digit'],['typed','One + letter']]){
  const b=document.createElement('button')
  b.textContent=name
  b.dataset.key=key
  b.onclick=()=>{task=key;draw()}
  get('tasks').appendChild(b)
}
for(let i=0;i<64;i++){get('example').add(new Option((i+1)+' / 64',i))}
function draw(){
  const b=+get('block').value, start=(b-1)*16, noisy=task==='typed'
  const filter=noisy && get('conflict').checked
  const select=get('seed')
  for(const option of select.options)option.disabled=!data[task][option.value]
  if(!data[task][select.value])select.value=data[task]['1471']?'1471':'1470'
  const {rows,examples}=data[task][select.value]
  const arms=rows.Cross?['Dense','Exact','Cross','Local','Erased']:['Dense']
  const focus=rows.Cross?'Cross':'Dense'
  get('explain').textContent=select.value==='1470'?'This is the separate Dense pilot.':rows.Cross?'Both Dense starts qualified.':'A Dense start missed the floor. No other readers trained on this task.'
  const selected=+get('example').value, ix=start+selected
  const [p,q,d]=examples[ix]
  for(const node of get('tasks').children) node.setAttribute('aria-pressed',node.dataset.key===task)
  get('filter').hidden=!noisy
  get('track').innerHTML=Array.from({length:16},(_,i)=>{
    const j=i+1
    const cls=j===b?'signal':noisy && j===b+1?'noise':j>=15?'near':''
    return '<span class="'+cls+([8,12,14,15].includes(j)?' edge':'')+'">'+j+'</span>'
  }).join('')
  get('path').textContent='In the planned Cross layout, the cue in block '+b+(noisy?' and decoy in block '+(b+1)+' feed':' feeds')+
    ' the same summary as every byte in blocks '+(b===9?'8–11.':'1–7.')
  let copies=0
  get('chart').innerHTML=arms.map(a=>{
    let n=0,correct=0
    for(let i=start;i<start+64;i++){
      const decoy=examples[i][2]
      rows[a][i].forEach((answer,label)=>{
        if(filter && label===decoy)return
        n++
        if(answer===label)correct++
        else if(a===focus && answer===decoy)copies++
      })
    }
    const pct=100*correct/n
    return '<div class="line"><span>'+a+'</span><div class="track"><div class="fill '+
      (a===focus?'focus':a==='Local'||a==='Erased'?'muted':'')+'" style="width:'+pct+
      '%"></div></div><strong>'+correct+'/'+n+' · '+pct.toFixed(1)+'%</strong></div>'
  }).join('')
  get('foot').textContent='Dashed line at the registered 90% floor.'+
    (noisy?' For scoring, letters a–h have indices 0–7. '+focus+' returned the letter index in '+copies+' of 448 conflicts. The index is hidden from the reader.':'')
  get('context').textContent='The answer starts at byte '+p+
    (noisy?'. The fixed letter is '+String.fromCharCode(97+d)+' at byte '+q+'.':'. All other bytes outside the cue stay fixed.')
  get('matrix').innerHTML='<thead><tr><th>Answer</th>'+Array.from({length:8},(_,i)=>
    '<th class="'+(d===i?'match':'')+'">'+i+'</th>').join('')+'</tr></thead><tbody>'+
    arms.map(a=>'<tr><th>'+a+'</th>'+rows[a][ix].map((pred,j)=>
      '<td class="'+(j===pred?'good':'bad')+'">'+pred+'</td>').join('')+'</tr>').join('')+'</tbody>'
  let next=null
  for(let step=1;step<=64;step++){
    const i=start+(selected+step)%64
    if(rows[focus][i].some((v,k)=>v!==k && (!filter || examples[i][2]!==k))){next=i-start;break}
  }
  get('miss').textContent=next===null?'No '+focus+' errors':'Next '+focus+' error'
  get('miss').disabled=next===null
  get('miss').onclick=()=>{get('example').value=next;draw()}
}
for(const name of ['seed','block','example','conflict'])get(name).onchange=draw
if(task)draw()
</script></html>
"""


def render(folder):
    verdict = json.loads((folder/'decision.json').read_text())
    data = dict(setup='480 updates · Random offsets · Eight answers per update')
    for task in TASKS:
        data[task] = {}
        dense, cross = [], []
        for seed in (PILOT, *STARTS):
            if not (folder/f'{task}-Dense-{seed}.json').is_file():
                dense.append(None)
                continue
            probe = cases(task, PROBE if seed==PILOT else HELD)
            examples = []
            for x in probe.x[:, 0]:
                first = int(np.flatnonzero(x < 56)[0])
                other = int(np.argmax(x >= 97))
                examples.append([first+1, other+1, int(x[other])-97 if task=='typed' else -1])
            rows = {}
            data[task][seed] = dict(examples=examples, rows=rows)
            arms = ARMS if task in verdict['levels'] and seed != PILOT else ['Dense']
            for arm in arms:
                row = json.loads((folder/f'{task}-{arm}-{seed}.json').read_text())
                if row['held'] != probe.identity():
                    raise ValueError('changed probe')
                rows[arm] = row['final']['predictions']
                if arm == 'Cross':
                    rows['Erased'] = row['erased']['predictions']
                if arm in ('Dense', 'Cross'):
                    groups = row['final']['groups']
                    values = [g['correct']/512 for g in groups]
                    values.extend(g['recovered']/448 for g in groups if 'recovered' in g)
                    (dense if arm == 'Dense' else cross).append(min(values))
        data[task]['worst'] = [*dense, min(cross, default=None)]
    path = folder/'comparison.html'
    path.write_text(PAGE.replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    render(parser.parse_args().folder)
