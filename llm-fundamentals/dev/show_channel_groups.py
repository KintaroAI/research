"""F169. Offline view comparing the two routes with earlier scores."""
import json
from pathlib import Path
import sys

from crossed_graph import digest


def render(out):
    data = json.loads((out/'verified.json').read_text())
    assert data['setup'] == digest(out/'setup.json')
    for w, v in data['widths'].items():
        assert v['verified'] == digest(out/w/'verified.json')
    payload = json.dumps(data['widths'], separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    (out/'comparison.html').write_text(PAGE.replace('RECORDS_HERE', payload), encoding='utf-8')


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Four heads together · F169</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f4;color:#142b39;font:16px/1.5 system-ui,sans-serif}
main{max-width:1050px;margin:auto;padding:32px 18px}h1{font-size:clamp(30px,5vw,50px);letter-spacing:-.025em}
h1,h2,p{margin:0 0 .6em}h2{letter-spacing:-.02em}p{max-width:82ch}b{color:#066a5d}
header{margin-bottom:25px}section{margin:18px 0;padding:20px;background:white;border-radius:16px;border:1px solid #d5dfdd}
small,.sub{color:#4d6472}select{font:inherit;color:inherit;padding:6px 10px;border:1px solid #a4bbc1;background:white;border-radius:7px}
form{display:flex;gap:14px;flex-wrap:wrap;align-items:center}label{display:flex;align-items:center;gap:7px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:9px;white-space:nowrap;border-bottom:1px solid #dae2e0}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white}
tr.now, tr.now td:first-child{color:#036f5d;background:#eff9f6;font-weight:650}tr:last-child td{border:0}
.legend{font-size:14px;letter-spacing:.045em;text-transform:uppercase;font-weight:700;color:#076556}
.bar{display:flex;gap:2px;margin:5px 0 16px}.bit{flex:1;text-align:center;border-radius:5px;padding:7px 0}
.bit:nth-child(4n+1){margin-left:8px}.bit:first-child{margin-left:0}
.c0{background:#b5dfd5}.c1{background:#d9def6}.c2{background:#efdebe}.c3{background:#e6d5e9}
@media(max-width:620px){main{padding:22px 10px}section{padding:12px}th,td{font-size:14px;padding:8px 6px}}
</style>
<main><header><div class="legend">F169 &nbsp; · &nbsp; Full attention &nbsp; · &nbsp; TinyStories</div>
<h1>Four heads together</h1>
<p>Each group now carries 256 channels, enough for four 64-channel heads.
Does choosing partners more often help? Both schedules start from identical weights.
All readers use the entire causal prefix up to 512 bytes.</p></header>
<form><label>Width <select id="width"><option>1024</option><option>2048</option></select></label>
<label>Start <select id="seed"><option>1461</option><option>1462</option></select></label></form>
<section><h2>When the partners change</h2>
<p>The four cells in a block represent QKV, attention output, feed-forward expansion and contraction.
Each number identifies the bit that differs between two paired bundles of 128 channels.
The first four bundles pair as AB/CD at bit 0 and AC/BD at bit 1.</p>
<b>Cycle256</b> · change after every map<div class="bar" id="cycle"></div>
<b>Layer256</b> · change after every layer<div class="bar" id="layer"></div>
</section>
<section><h2>How much of the gap closed?</h2>
<p id="answer"></p><p id="details"></p>
<div class="scroll"><table><thead><tr><th>Reader</th><th>Parameters</th><th>Bits/byte ↓</th><th>Accuracy ↑</th><th>Seconds ↓</th></tr></thead><tbody id="totals"></tbody></table></div>
<p class="sub" id="device"></p></section>
<footer class="sub">The main test requires at least half of the gap to close on both starts at width 1,024.
The schedule comparison looks for a gain of 0.01 bits per byte on both starts.
Timings include optimizer updates and exclude scoring. Earlier controls ran separately.</footer></main>
<script id="payload" type="application/json">RECORDS_HERE</script>
<script>
const el=id=>document.getElementById(id), study=JSON.parse(el('payload').textContent);
function refresh(){
 const w=el('width').value,seed=el('seed').value,g=study[w],r=g.result;
 for(const id of ['cycle','layer']){
  el(id).replaceChildren();
  for(let j=0;j<16;j++){
   const i=(id==='cycle'?j:Math.floor(j/4))%Math.log2(Number(w)/128);
   const span=document.createElement('span');span.className='bit c'+i;span.textContent=i;el(id).append(span)
  }
 }
 const p=r.matches.find(m=>m.seed===Number(seed));
 el('answer').textContent=p&&p.fraction_recovered!=null?'Doubling group width closed '+(100*p.fraction_recovered).toFixed(1)+
 '% of the original gap to same-width Dense. Layer256 minus Cycle256 was '+p.layer_gap.toFixed(5)+' bits per byte.':'Incomplete comparison or no original gap.';
 el('details').textContent='Across starts, the half-gap test was graded “'+r.half+'” and the layer schedule test “'+r.layer+'”.';
 const rows=[];
 for(const [dict,type] of [[g.fits,'now'],[g.wide,'wide'],[g.compact,'compact']]){
  for(const [name,a] of Object.entries(dict)){
   if(!name.endsWith('-'+seed)||!a.report)continue;
   rows.push([type,name.split('-')[0],a])
  }
 }
 el('totals').replaceChildren();
 for(const [type,name,a] of rows.sort((a,b)=>a[2].report.bpb-b[2].report.bpb)){
  const row=el('totals').insertRow();row.className=type;
  for(const val of [name,a.parameters.toLocaleString('en-US'),a.report.bpb.toFixed(5),(100*a.report.accuracy).toFixed(2)+'%',a.seconds.toFixed(1)])
   row.insertCell().textContent=val
 }
 el('device').textContent=g.device.name+' · Each completed fit saw 40,960,000 target bytes. The two new readers are highlighted.'
}
el('width').oninput=el('seed').oninput=refresh;refresh()
</script></html>"""


if __name__ == '__main__':
    render(Path(sys.argv[1]))
