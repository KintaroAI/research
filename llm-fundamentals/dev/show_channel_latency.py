"""F171. Render verified CUDA event timings in a standalone browser page."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


READERS = {
    'Dense2048': 'Dense 2,048', 'Cycle2048': 'Cycle 2,048', 'Fixed2048': 'Fixed 2,048',
    'Butterfly2048': 'Butterfly 2,048', 'Dense512': 'Dense 512',
    'Cycle256x2048': 'Cycle256 · 2,048', 'Layer256x2048': 'Layer256 · 2,048',
}


def pack(out):
    """Check the verified input and reconstruct the seven paired round medians."""
    signed = json.loads((out/'verified.json').read_bytes())
    raw = (out/'timing.json').read_bytes()
    if sha256(raw).hexdigest() != signed['timing']:
        raise ValueError('Timing records changed since verification')
    data = json.loads(raw)
    initial = (out/'setup.json').read_bytes()
    setup = json.loads(initial)
    for doc in (signed, data):
        if 'setup' in doc and doc['setup'] != sha256(initial).hexdigest():
            raise ValueError('Setup changed since timing')
        if 'device' in doc and doc['device'] != setup['device']:
            raise ValueError('Different device during timing')
    order = data['order']
    if (len(order) != 7 or set(order) != READERS.keys() or len(data['rounds']) != 7
            or data['replays'] != 32):
        raise ValueError('Missing readers, rounds or replays')
    models = {}
    for key, label in READERS.items():
        width = 512 if key == 'Dense512' else 2048
        # Four layers, 512 slots, both K/V and two bytes per BF16 element.
        models[key] = dict(label=label, cache=4*512*2*width*2, slots=[], prefill=[], decode=[])
    for i, trial in enumerate(data['rounds']):
        if trial['order'] != order[i:]+order[:i] or trial['times'].keys() != models.keys():
            raise ValueError('Bad timing rotation')
        for slot, name in enumerate(trial['order'], 1):
            model = models[name]
            model['slots'].append(slot)
            for stage in ('prefill', 'decode'):
                times = trial['times'][name][stage]
                if len(times) != 5 or not all(0 < t < math.inf for t in times):
                    raise ValueError('Invalid time group')
                # Input milliseconds already divide the event interval by 32.
                model[stage].append(dict(us=[1000*t for t in times], ms=median(times)))
    for name, model in models.items():
        model['median'] = {}
        for stage in ('prefill', 'decode'):
            model['median'][stage] = median(t for row in data['rounds'] for t in row['times'][name][stage])
            if 'summary' in signed:
                ref = signed['summary']['models'][name]
                if (ref['kv_bytes'] != model['cache'] or ref[stage]['ms'] != model['median'][stage]
                        or ref[stage]['by_round_ms'] != [row['ms'] for row in model[stage]]):
                    raise ValueError('Medians disagree with verification')
    gates = {obs['group']: obs['value'] for obs in setup.get('observations', [])}
    return dict(models=models, gates=gates)


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F171 · Cached inference</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f40;--muted:#4c6373;--edge:#d5e2e1;--teal:#087564;--rust:#a54623}
body{font:16px/1.49 system-ui,sans-serif;color:var(--ink);background:#f2f6f5;margin:0}
main{max-width:1050px;margin:auto;padding:27px 20px 44px}
h1,h2{letter-spacing:-.035em;line-height:1.15;margin:8px 0 12px}
h1{font-size:clamp(32px,4.2vw,46px)}h2{font-size:clamp(21px,3vw,27px)}
p{max-width:93ch;margin:8px 0}
.tag{font:bold 12px/1.6 ui-monospace,monospace;color:var(--teal);text-transform:uppercase;letter-spacing:.08em}
small,.note{color:var(--muted);font-size:14px}
section{background:white;border:1px solid var(--edge);padding:22px 24px;border-radius:14px;margin:16px 0}
.line,.row{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
.line{justify-content:space-between}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:15px 0}
.cards div{border-radius:10px;background:#f0f4f7;padding:13px 17px}
.cards div:first-child{background:#e7f5ef}
.cards b{display:block;letter-spacing:-.025em;font-size:25px}
button,select{border-radius:7px;padding:8px 11px;cursor:pointer;font:600 14px system-ui;max-width:100%;
 color:var(--ink);background:white;border:1px solid #bfd2d4}
button:hover{background:#ecf4f3}button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
:focus-visible{outline:3px solid #ec9222;outline-offset:2px}
#verdict{font-weight:650;background:#ecf3f7;padding:5px 10px;border-radius:6px}
.scroll{overflow:auto;margin:14px 0}
table{width:100%;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;white-space:nowrap}
td,th{padding:9px 8px;border-bottom:1px solid var(--edge)}
th:first-child{position:sticky;left:0;text-align:left;background:white;z-index:1;padding-left:4px}
thead th{font-size:13px;color:var(--muted)}
tr.active th,tr.active td{background:#e8f5ef}
.up{color:var(--teal)}.down{color:var(--rust)}b,th,strong{font-weight:650}
th button{background:transparent;border:0;text-decoration:underline;text-underline-offset:3px;padding:2px;text-align:left}
.track{min-width:140px;height:11px;border-radius:4px;background:#edf1f4}
.track i{display:block;height:100%;border-radius:4px;background:#91a5b5}
.active .track i{background:var(--teal)}
.ref .track i{background:#435484}
.mobile{display:none}details{margin-top:14px}summary{cursor:pointer;font-weight:600}
@media(max-width:730px){main{padding:14px 9px}section{padding:13px}
 button,select,th button{font-size:13px;padding:7px}td,th{padding:8px 5px}table{font-size:13px}
 th button{padding:2px 0}.mobile{display:inline}.cards{grid-template-columns:1fr}
 .chart{display:none}#compare th:first-child{max-width:105px;white-space:normal}
 .line{gap:11px}}
</style>
<main>
<div class="tag">F171 · TinyStories · RTX 4090 · Batch one</div>
<h1>How long does one cached byte take?</h1>
<p>First the reader processes 511 bytes and saves keys and values in all four layers.
Then it takes byte 512 as input, writes just the final cache slot and attends to all 512 positions.
Both operations return next-byte logits on the GPU.</p>
<section>
<div class="line"><div class="tag">Primary comparison · Cached step</div><span id="verdict"></span></div>
<h2>Cycle versus Dense at width 2,048</h2>
<div class="cards" id="primary"></div>
<p id="decision"></p>
<p class="note">A speedup requires a median ratio of at least 1.10× with Cycle faster in at least six rounds.
The same rule in reverse identifies a slowdown. Other comparisons are descriptive.</p>
</section>
<section>
<div class="line">
<div class="row"><button id="decode">Cached byte 512</button><button id="prefill">Prefix of 511 bytes</button></div>
<div class="row"><label for="base"><b>Compare with</b></label>
<select id="base"><option value="Dense2048">Dense 2,048</option><option value="Dense512">Dense 512</option></select></div>
</div>
<h2 id="operation"></h2>
<p id="explanation"></p>
<div class="scroll"><table id="compare"></table></div>
<p class="note"><span class="mobile">Scroll sideways to see the cache sizes. </span>Times are the median of all 35 groups in microseconds. Lower is better.
For speed we divide the reference time by the reader time within each round, then take the median of those seven ratios.
A value above 1× means faster.</p>
<p class="note">The cache column counts four layers × 512 positions × two tensors × model width × two bytes per element.
It measures storage for keys and values alone. All readers use 64 channels per head. Cycle256 and Layer256 use
groups of 256 channels inside a 2,048-wide reader.</p>
</section>
<section>
<div class="line"><div class="tag">Round by round</div><select id="reader" aria-label="Reader to inspect"></select></div>
<h2 id="detail"></h2>
<p id="summary"></p>
<div class="scroll"><table id="rounds"></table></div>
<p class="note">Every reader occupies each timing slot once. A round’s time is the median of five groups.
Each group uses CUDA events to time 32 graph replays and divides by 32. The ratio summary is the median
of the seven round ratios.</p>
<details><summary>See all five group times per round</summary>
<div class="scroll"><table id="raw"></table></div></details>
</section>
<section>
<h2>What this measurement covers</h2>
<p>These are frozen models after 20,000 training updates from start 1461. The 4090 runs one stream with the same
validation bytes on every replay. Each cached step starts at the same length, so repeatedly decoding here
does not extend the story.</p>
<p>Timing covers the device-resident input through the logits. It includes projection work, rearranging channels,
full causal Flash attention and cache writes. The graphs are already warm. Sampling, tokenization, scheduling
and CPU transfers are excluded.</p>
<p class="note" id="checks"></p>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict'
const {models,gates}=JSON.parse(document.getElementById('data').textContent)
const el=id=>document.getElementById(id)
let stage='decode'
const median=a=>[...a].sort((a,b)=>a-b)[3]
const us=ms=>(1000*ms).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2})
const ratio=n=>n.toFixed(3)+'×'
function pair(name,base,op){
 const r=models[name][op], b=models[base][op], ratios=r.map((m,i)=>b[i].ms/m.ms)
 return {ms:models[name].median[op],speed:median(ratios),ratios,
  wins:ratios.filter(x=>x>1).length,losses:ratios.filter(x=>x<1).length}
}
function primary(){
 const c=pair('Cycle2048','Dense2048','decode'), d=pair('Dense2048','Cycle2048','decode')
 el('verdict').textContent=c.speed>=1.1&&c.wins>=6?'Faster':c.speed<=1/1.1&&c.losses>=6?'Slower':'Unresolved'
 el('primary').innerHTML=[['Cycle 2,048',c],['Dense 2,048',d]].map(([name,r])=>
   '<div>'+name+'<b>'+us(r.ms)+' µs</b><small>Median time per cached step</small></div>').join('')
 el('decision').textContent='Cycle ran at '+ratio(c.speed)+' the speed of Dense and finished faster in '+c.wins+' of 7 rounds.'
}
function table(id,heads,rows){
 el(id).innerHTML='<thead><tr>'+heads.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>'
}
function render(){
 const name=el('reader').value,base=el('base').value,m=models[name],d=models[base]
 const scores=Object.keys(models).map(id=>({id,...pair(id,base,stage)})).sort((a,b)=>a.ms-b.ms)
 const max=Math.max(...scores.map(r=>r.ms))
 el('operation').textContent=stage==='decode'?'Time for one byte with a filled cache':'Time to read the prefix and fill the cache'
 el('explanation').textContent=stage==='decode'?
  'The next-byte computation reads 511 stored positions alongside the new byte. The prefix stays unchanged.':
  'This operation starts from the first byte and fills the first 511 slots in each layer.'
 for(const mode of ['decode','prefill'])el(mode).setAttribute('aria-pressed',mode===stage)
 const head=['Reader','Median µs','<span class="chart">Time per replay</span>','Speed','Faster rounds','KV cache']
 table('compare',head,scores.map(r=>{
  const target=models[r.id], same=base===r.id, tint=same?'':r.speed>1?'up':'down'
  return '<tr class="'+(same?'ref ':'')+(name===r.id?'active':'')+'"><th scope="row"><button data-id="'+r.id+
    '">'+target.label+'</button></th><td>'+us(r.ms)+'</td><td class="chart"><div class="track"><i style="width:'+
    100*r.ms/max+'%"></i></div></td><td class="'+tint+'"><b>'+(same?'Reference':ratio(r.speed))+'</b></td><td>'+
    (same?'—':r.wins+'/7')+'</td><td title="'+target.cache.toLocaleString('en-US')+' bytes">'+target.cache/1048576+' MiB</td></tr>'
 }))
 el('compare').tHead.rows[0].cells[2].className='chart'
 const c=pair(name,base,stage)
 el('detail').textContent=m.label+' · '+(stage==='decode'?'cached byte':'prefix')
 el('summary').textContent=name===base?'This reader is the selected reference. Pick another reader or reference for a paired comparison.':
  m.label+' ran at '+ratio(c.speed)+' the speed of '+d.label+'. It was faster in '+c.wins+' rounds and slower in '+c.losses+'.'
 table('rounds',['Round','Reader slot','Reader µs','Reference slot','Reference µs','Speed'],c.ratios.map((s,i)=>
  '<tr><th scope="row">'+(i+1)+'</th><td>'+m.slots[i]+'</td><td>'+us(m[stage][i].ms)+'</td><td>'+d.slots[i]+
  '</td><td>'+us(d[stage][i].ms)+'</td><td>'+ratio(s)+'</td></tr>'))
 table('raw',['Round','1 · µs','2 · µs','3 · µs','4 · µs','5 · µs'],m[stage].map((r,i)=>
  '<tr><th scope="row">'+(i+1)+'</th>'+r.us.map(x=>'<td>'+x.toFixed(3)+'</td>').join('')+'</tr>'))
}
for(const id of Object.keys(models))el('reader').add(new Option(models[id].label,id))
el('reader').value='Cycle2048'
for(const mode of ['decode','prefill'])el(mode).onclick=()=>{stage=mode;render()}
el('base').onchange=el('reader').onchange=render
el('compare').onclick=e=>{if(e.target.tagName==='BUTTON'){el('reader').value=e.target.dataset.id;render()}}
if(Number.isFinite(gates.probability)&&Number.isFinite(gates.distribution)){
 el('checks').textContent='Against ordinary full forwards on two prefixes, the largest absolute probability difference was '+
 gates.probability.toPrecision(4)+' and the largest total variation distance was '+gates.distribution.toPrecision(4)+
 '. Both limits were 0.05.'
}
primary();render()
</script></html>
"""


def main(out):
    payload = json.dumps(pack(out), separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    path = out/'comparison.html'
    path.write_text(PAGE.replace('__DATA__', payload), encoding='utf-8')
    print(path)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
