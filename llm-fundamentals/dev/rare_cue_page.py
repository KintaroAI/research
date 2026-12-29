"""Write the offline F145 probe viewer using recorded final-checkpoint decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from rare_cue import cases, HELD, TASKS, STARTS, ARMS

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>One digit in 2,048 · F145</title>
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
.track:after{content:'';position:absolute;top:-4px;bottom:-4px;left:90%;border-left:1px dashed #172d36}
.line strong{text-align:right;font-size:.88rem}.focus{background:#0c675d}.muted{background:#a3b2b8}
table{border-collapse:collapse;width:100%;font:1rem/1.3 ui-monospace,monospace}
th,td{text-align:center;padding:.48rem .1rem;border-bottom:2px solid white}
th:first-child{text-align:left;width:20%}.good{background:#d2ede3}.bad{background:#f5dace}.match{border-top:3px solid #944117}
@media(max-width:520px){.line{grid-template-columns:4.5rem 1fr 7.4rem;gap:.25rem;font-size:.83rem}
.line strong{font-size:.75rem}section{padding:.8rem}th,td{font-size:.8rem}main{padding:1rem .55rem 2rem}}
</style>
<main><header><small>F145 &nbsp; / &nbsp; HELD RECALL &nbsp; / &nbsp; 29 DECEMBER 2026</small>
<h1>One digit in 2,048 bytes</h1>
<p>Which digit came first? Four readers practiced this question. Choose how many times it appears, then see what happens when a second digit occupies the next block.</p>
<p id="setup" class="meta"></p></header>
<div class="controls" id="tasks"></div>
<div class="controls">
<label>Cue block <select id="block"><option>1</option><option>5</option><option>9</option></select></label>
<label>Start <select id="seed"><option>1451</option><option>1452</option></select></label>
<label id="filter"><input type="checkbox" id="conflict" checked> Conflicting digits only</label></div>
<section><h2>What reaches the last byte?</h2>
<div id="track"></div><p id="path"></p>
<p class="meta">Each square holds 128 bytes. The last query reads the last two blocks directly. Vertical lines divide four older ranges, each contributing one mean key and value per head. Earlier layers can relay information.</p>
</section>
<section><h2>Correct answers</h2>
<div id="chart" aria-live="polite"></div>
<p class="meta" id="foot"></p>
<p>Exact has the same starting weights and channel groups as Cross, with full attention. Dense also mixes all channels. Local never gets remote summaries. Erased removes them from the trained Cross at test time.</p>
</section>
<section><h2>Change only the answer</h2>
<div class="controls"><label>Filler <select id="example"></select></label><button id="miss">Next Cross error</button></div>
<p id="context"></p><table id="matrix"></table>
<p class="meta">All eight alternatives are shown here, including coincidences. Green cells match the first digit. Peach cells are errors. Each column is a separate model input.</p>
</section>
<p class="meta">All starts share the same 64 held fillers per distance. Each cue condition has separate fits. The answer comes from eight logits after a fixed question mark. These runs test synthetic recall only.</p></main>
<script>
const data=__DATA__, get=id=>document.getElementById(id)
let task='decoy'
const arms=['Dense','Exact','Cross','Local','Erased']
get('setup').textContent=data.setup
for(const [key,name] of [['128','128 copies'],['16','16 copies'],['1','One digit'],['decoy','One + decoy']]){
  const b=document.createElement('button')
  b.textContent=name
  b.dataset.key=key
  b.onclick=()=>{task=key;draw()}
  get('tasks').appendChild(b)
}
for(let i=0;i<64;i++){get('example').add(new Option((i+1)+' / 64',i))}
function draw(){
  const b=+get('block').value, start=(b-1)*16, noisy=task==='decoy'
  const filter=noisy && get('conflict').checked
  const rows=data[task][get('seed').value]
  const examples=data[task].examples
  const selected=+get('example').value, ix=start+selected
  const [p,q,d]=examples[ix]
  for(const node of get('tasks').children) node.setAttribute('aria-pressed',node.dataset.key===task)
  get('filter').hidden=!noisy
  get('track').innerHTML=Array.from({length:16},(_,i)=>{
    const j=i+1
    const cls=j===b?'signal':noisy && j===b+1?'noise':j>=15?'near':''
    return '<span class="'+cls+([8,12,14,15].includes(j)?' edge':'')+'">'+j+'</span>'
  }).join('')
  get('path').textContent='The cue in block '+b+(noisy?' and decoy in block '+(b+1)+' feed':' feeds')+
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
        else if(a==='Cross' && answer===decoy)copies++
      })
    }
    const pct=100*correct/n
    return '<div class="line"><span>'+a+'</span><div class="track"><div class="fill '+
      (a==='Cross'?'focus':a==='Local'||a==='Erased'?'muted':'')+'" style="width:'+pct+
      '%"></div></div><strong>'+correct+'/'+n+' · '+pct.toFixed(1)+'%</strong></div>'
  }).join('')
  get('foot').textContent='Dashed line at the registered 90% floor.'+
    (noisy?' Cross copied the wrong digit in '+copies+' of 448 conflicts.':'')
  get('context').textContent='The answer starts at byte '+p+
    (noisy?'. The fixed decoy is '+d+' at byte '+q+'.':'. All other bytes outside the cue stay fixed.')
  get('matrix').innerHTML='<thead><tr><th>Answer</th>'+Array.from({length:8},(_,i)=>
    '<th class="'+(d===i?'match':'')+'">'+i+'</th>').join('')+'</tr></thead><tbody>'+
    arms.map(a=>'<tr><th>'+a+'</th>'+rows[a][ix].map((pred,j)=>
      '<td class="'+(j===pred?'good':'bad')+'">'+pred+'</td>').join('')+'</tr>').join('')+'</tbody>'
  let next=null
  for(let step=1;step<=64;step++){
    const i=start+(selected+step)%64
    if(rows.Cross[i].some((v,k)=>v!==k && (!filter || examples[i][2]!==k))){next=i-start;break}
  }
  get('miss').disabled=next===null
  get('miss').onclick=()=>{get('example').value=next;draw()}
}
for(const name of ['seed','block','example','conflict'])get(name).onchange=draw
draw()
</script></html>
"""


def render(folder):
    setup = json.loads((folder/'setup.json').read_text())
    text = '960 updates · Centered cues' if setup['centered'] else '480 updates · Random cue offsets'
    data = dict(setup=text+' · Eight answers per update · 2,048 input bytes')
    for task in TASKS:
        probe = cases(task, HELD, setup['centered'], held=True)
        examples = []
        for x in probe.x[:, 0]:
            positions = np.flatnonzero(x < 56)
            first, last = int(positions[0]), int(positions[-1])
            examples.append([first+1, last+1, int(x[last])-48 if task == 'decoy' else -1])
        data[task] = dict(examples=examples)
        for seed in STARTS:
            rows = data[task][seed] = {}
            for arm in ARMS:
                row = json.loads((folder/f'{task}-{arm}-{seed}.json').read_text())
                if row['held'] != probe.identity():
                    raise ValueError('changed probe')
                rows[arm] = row['final']['predictions']
                if arm == 'Cross':
                    rows['Erased'] = row['erased']['predictions']
    path = folder/'comparison.html'
    path.write_text(PAGE.replace('__DATA__', json.dumps(data, separators=(',', ':'))))
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    render(parser.parse_args().folder)
