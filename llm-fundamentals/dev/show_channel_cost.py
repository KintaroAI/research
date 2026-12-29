"""Render F165's verified timings and an offline channel wiring explorer."""
import json
from pathlib import Path
import sys


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F165 · Crossing channels in a full-attention Transformer</title>
<style>
:root{--ink:#142b39;--light:#506575;--edge:#d8e1df;--paper:#f3f6f4;--teal:#087464}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.48 system-ui,sans-serif}
main{max-width:1110px;margin:auto;padding:34px 22px}
header{padding:0 2px 8px}
h1,h2,h3,p{margin:0 0 .55em}
h1,h2{letter-spacing:-.035em;line-height:1.14}
h1{font-size:clamp(30px,4vw,48px)}
h2{font-size:clamp(22px,3vw,30px)}
h3{font-size:18px}
p{max-width:86ch}
small,.note,footer{color:var(--light);font-size:14px}
.tag{font:bold 12px/1.6 ui-monospace,monospace;letter-spacing:.09em;text-transform:uppercase;color:var(--teal)}
section,.selector{border:1px solid var(--edge);border-radius:15px;background:white}
section{margin:16px 0;padding:clamp(15px,2.7vw,29px)}
.stack,.choices,.selector,.line{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.stack,.line{justify-content:space-between}
.stack{margin-bottom:12px}
.selector{padding:10px 15px;position:sticky;top:6px;z-index:2;
 box-shadow:0 4px 18px #1838430c;background:#fcfdfc}
.selector small{margin-left:auto}
.choices{gap:4px}
button,select{font:inherit;font-weight:600;font-size:14px;color:var(--ink);border-radius:7px;
 border:1px solid var(--edge);background:white;cursor:pointer;padding:7px 12px}
button:hover{background:#e9f4f1}
button:disabled{opacity:.4;cursor:default}
[aria-pressed="true"],[aria-pressed="true"]:hover{color:white;background:var(--ink);border-color:var(--ink)}
input[type=range]{accent-color:var(--teal);min-width:100px;flex:1;cursor:pointer}
:focus-visible{outline:3px solid #e58924;outline-offset:2px}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:13px 0}
.card{background:#edf3f6;padding:12px 17px;border-radius:10px}
.card strong{font-size:21px}
.good,.bad{font-weight:650;color:var(--teal)}
.bad{color:#a13f20}
.scale{margin:22px 0 0}
#scale span{display:block;text-align:center;padding:6px 10px;border-radius:5px}
#scale .good{background:#e5f5ee}
#scale .bad{background:#fcf0e8}
#scale [aria-current="true"]{box-shadow:inset 0 0 0 1px currentColor}
.overflow{max-width:100%;overflow-x:auto;margin:12px 0}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:10px 9px;border-bottom:1px solid var(--edge)}
th{font-weight:620}
thead th{font-size:13px;color:var(--light)}
th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
.bar{display:flex;min-width:112px;height:11px;background:#edf1f3;border-radius:4px;overflow:hidden}
.bar i,.key{background:var(--color)}
.key{display:inline-block;height:11px;width:11px;border-radius:3px;margin-right:5px}
.legend{display:flex;flex-wrap:wrap;gap:4px 18px;font-size:13px;margin:8px 0}
summary{font-weight:650;cursor:pointer}
details{padding-top:12px}
.controls{margin:18px 0 10px;display:grid;gap:10px}
#mapName{min-width:15em}
#sweep{padding:12px 14px;border-radius:10px;background:var(--paper);margin-top:15px}
#mechanism{padding:15px 0 0}
#diagram{width:100%;display:block;max-height:285px}
#diagram text{font:600 13px ui-monospace,monospace;text-anchor:middle}
#diagram [data-bundle]{cursor:pointer}
#diagram [data-bundle]:hover rect{stroke:#c85113;stroke-width:3}
#reach{margin:14px 0 0}
.row{display:grid;grid-template-columns:84px 1fr 66px;gap:9px;align-items:center;font-size:14px;
 font-variant-numeric:tabular-nums;padding:4px 0}
.row b:last-child{text-align:right}
.track{display:flex;gap:2px}
.track span{height:14px;flex:1;border-radius:2px}
code{overflow-wrap:anywhere}
footer{padding:5px 2px 25px}
@media(max-width:720px){main{padding:18px 10px}.cards{grid-template-columns:1fr}
 .selector{gap:6px;padding:8px}.selector small{display:none}.selector button{padding:6px 9px}
 .row{grid-template-columns:69px 1fr 52px;gap:5px;font-size:12px}.track{gap:1px}
 #mapName{min-width:100%}#sweep{padding:9px}th,td{padding:8px 6px}}
</style>
<main>
<header>
 <div class="stack"><span class="tag">F165 &nbsp; / &nbsp; LLM fundamentals</span><small id="device"></small></div>
 <h1>Can crossing channels speed up training?</h1>
 <p>Every model sees the same full causal history. Only the way it mixes features changes.
 Each update uses four sequences of 512 random bytes, four layers and 64 channels per head.</p>
</header>
<nav class="selector" aria-label="Select model width">
 <strong>Width D</strong><div id="widths" class="choices"></div><small id="widthLabel"></small>
</nav>

<section>
 <div class="tag">01 &nbsp; / &nbsp; Measured updates</div>
 <h2 id="title"></h2>
 <p id="finding" aria-live="polite"></p>
 <div class="overflow"><table>
  <thead><tr><th>Wiring</th><th>Time per update</th><th>ms ↓</th><th>Speed vs Dense</th>
   <th>Bytes/s ↑</th><th>Parameters</th><th>Peak MiB</th></tr></thead>
  <tbody id="timings"></tbody>
 </table></div>
 <p class="note">Speed = Dense time ÷ model time. Below 1× means slower.
 Each time is the median of 20 synchronized batches divided by 16 updates.
 Peak allocation includes graph setup and is the largest of four rounds.</p>
 <div class="cards" id="cards"></div>
 <p class="note" id="criterion"></p>
 <details>
  <summary>Four paired rounds and startup cost</summary>
  <div class="overflow"><table>
   <thead><tr><th>Time per update</th><th>Round 1</th><th>Round 2</th><th>Round 3</th><th>Round 4</th>
   <th>Graph setup</th></tr></thead><tbody id="rounds"></tbody>
  </table></div>
  <div class="overflow"><table>
   <thead><tr><th>Speed ratio</th><th>Round 1</th><th>Round 2</th><th>Round 3</th><th>Round 4</th>
   <th>Overall</th></tr></thead><tbody id="ratios"></tbody>
  </table></div>
  <p class="note">Each round uses the median of five batches per model. Overall ratios use the pooled
  times above. Graph setup is the median startup cost per job. Timed steps include forward, backward,
  clipping, fused AdamW, byte and rate copies. Eight warmups, graph capture and disk access are excluded.</p>
 </details>
 <h3 class="scale">Speed relative to Dense at each width</h3>
 <div class="overflow"><table>
  <thead><tr><th>Overall</th><th>D = 256</th><th>D = 512</th><th>D = 1,024</th><th>D = 2,048</th></tr></thead>
  <tbody id="scale"></tbody>
 </table></div>
 <p class="note">Fixed is a control. It spends the same projection budget as Cycle while
 reaching only two bundles. A fast update can still have limited connectivity.</p>
</section>

<section>
 <div class="tag">02 &nbsp; / &nbsp; Wiring explorer</div>
 <h2>Follow one bundle through the network</h2>
 <p>A bundle starts as 64 neighboring channels. Each line shows a possible route.
 Moving the pairing bit lets two groups exchange information with different neighbors.</p>
 <div class="controls">
  <div class="line"><label for="source">Starting bundle &nbsp; <select id="source"></select></label>
   <span id="bundleLabel" class="note"></span></div>
  <div class="line"><label for="map" id="mapName"></label>
   <button id="prev" aria-label="Previous projection">←</button>
   <input type="range" id="map" min="1" max="16" value="1">
   <button id="next" aria-label="Next projection">→</button></div>
 </div>
 <h3>Reach after this completed projection</h3>
 <div id="reach"></div>
 <div class="legend" id="legend"></div>
 <p class="note">Each square represents a bundle, ordered left to right. The count follows direct
 projection paths from the network input. Layer normalization and the shared byte readout can also
 mix information. Structural reach alone cannot tell us what the model learns.</p>
 <div id="sweep">
  <div class="line"><div class="choices" id="styles"></div><div class="line" id="factor">
    <label for="stage" id="stageName"></label>
    <input id="stage" type="range" min="1" value="1"></div></div>
  <div id="mechanism">
   <strong id="pair"></strong>
   <div class="overflow"><svg id="diagram" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="pair"></svg></div>
   <p id="wiring" aria-live="polite"></p>
   <p class="note">Top row enters this stage. Bottom row leaves it. Select any label to change
   the starting bundle. The heavy line follows its current partner. The summary above always
   includes every stage in the selected projection.</p>
  </div>
 </div>
</section>

<section>
 <div class="tag">03 &nbsp; / &nbsp; Arithmetic</div>
 <h2>What scales with width?</h2>
 <p id="cost"></p>
 <div class="legend" id="costLegend"></div>
 <div class="overflow"><table>
  <thead><tr><th>Wiring</th><th>Total work</th><th>Projections</th><th>Attention</th><th>Readout</th>
   <th>Total</th><th>vs Dense</th></tr></thead>
  <tbody id="macs"></tbody>
 </table></div>
 <p class="note">Billions of forward multiply–accumulates per batch. Counts omit elementwise work,
 regrouping, memory traffic, backpropagation and the optimizer. All of these can affect measured time.</p>
 <h3>Context still costs quadratic work</h3>
 <p>Each head attends to all T(T + 1)/2 causal pairs, including the current byte.
 At T = 512 that is 131,328 pairs per head, sequence and layer.
 Full attention costs O(T²D). The byte readout costs O(256TD).</p>
 <p>Dense projections cost O(TD²). Butterfly uses O(TD log₂(D/64)) with fixed bundle width.
 Cycle and Fixed use O(TD) at fixed depth. Cycle needs log₂(D/64) successive maps to spread
 across the width. Fixed always pairs the same neighbors.</p>
 <details>
  <summary>Exact projection counts and measurement limits</summary>
  <p class="note">For D channels and S = log₂(D/64), one layer uses 12D² projection weights
  in Dense, 128D × [12 + 4(S − 1)] in Butterfly and 128D × 12 in Cycle and Fixed.
  QKV expands threefold and the feed-forward layer expands fourfold. The final expansion
  and first contraction stages carry the extra channels.</p>
  <div class="overflow"><table>
   <thead><tr><th>Wiring</th><th>Projection weights</th><th>All parameters</th><th>Forward MACs</th></tr></thead>
   <tbody id="exact"></tbody>
  </table></div>
  <p class="note">Four rounds rotate model order. All four models start from the same byte embedding
  within each width and round. Cycle and Fixed start from identical parameter values. BF16 Flash
  attention uses normalized queries and keys, FP32 parameters and FP32 loss. Timings are specific to
  these kernels and shapes. The benchmark cannot establish text quality or recall.</p>
 </details>
</section>
<footer>
 <strong>F165 · Full causal attention</strong> &nbsp; Offline copy of verified.json
 <details><summary>Source fingerprints</summary><div id="hashes"></div></details>
</footer>
</main>
<script id="data" type="application/json">__REPORT__</script>
<script>
'use strict';
const report = JSON.parse(document.getElementById('data').textContent);
const $ = id => document.getElementById(id);
const put = (id, text) => $(id).textContent = text;
const widths = [256,512,1024,2048];
const arms = ['Dense','Butterfly','Cycle','Fixed'];
const colors = {Dense:'#496176',Butterfly:'#6c53ab',Cycle:'#087464',Fixed:'#b0642d'};
const macColors = ['#4167b2','#c87232','#168878'];
const from = '#163246', retained = '#148471', added = '#f8b554', idle = '#dae2e6';
const fmt = x => Math.round(x).toLocaleString('en-US');
const multiple = x => x.toFixed(3)+'×';
const dot = color => '<i class="key" style="--color:'+color+'"></i>';
const key = (color, text) => '<span>'+dot(color)+text+'</span>';
const bar = parts => '<div class="bar">'+parts.map(([c,p]) =>
 '<i style="--color:'+c+';width:'+(p*100)+'%"></i>').join('')+'</div>';
const row = (label, values) => '<tr><th scope="row">'+label+'</th>'+
 values.map(x => '<td>'+x+'</td>').join('')+'</tr>';
const sum = a => a.reduce((v,x) => v + x, 0);
let width = 2048, arm = 'Butterfly', n = 32, steps = 5, start = 0, stage = 2;
function buttons(id, choices, active, choose) {
 $(id).innerHTML = '';
 for (const value of choices) {
   const button = document.createElement('button');
   button.textContent = value;
   button.setAttribute('aria-pressed', String(active===value));
   button.onclick = () => {
     for (const other of $(id).children) other.setAttribute('aria-pressed', String(other===button));
     choose(value);
   };
   $(id).append(button);
 }
}

function measures() {
 const {arms:stats, ratios} = report.widths[width];
 const slow = Math.max(...arms.map(a => stats[a].ms));
 const work = Math.max(...arms.map(a => stats[a].forward_macs));
 const fastest = [...arms].sort((a,b) => stats[a].ms - stats[b].ms)[0];
 const speed = a => a==='Dense' ? 1 : ratios['Dense/'+a].overall;
 put('title', 'Training at width '+fmt(width));
 put('finding', fastest+' had the shortest median update at '+stats[fastest].ms.toFixed(3)+
     ' ms. This benchmark measures speed on random bytes. Language quality remains untested.');
 $('timings').innerHTML = arms.map(a => {
   const v = stats[a];
   const cls = speed(a) < 1 ? 'bad' : 'good';
   const relative = a==='Dense' ? '1.000×' : '<span class="'+cls+'">'+multiple(speed(a))+'</span>';
   return row(dot(colors[a])+a, [bar([[colors[a],v.ms/slow]]),v.ms.toFixed(3),relative,
       fmt(v.targets_per_second),fmt(v.parameters),fmt(v.peak_MiB)]);
 }).join('');
 $('cards').innerHTML = ['Butterfly','Cycle'].map(a => {
   const rounds = ratios['Dense/'+a].by_round;
   const cleared = rounds.filter(x => x>=1.25).length;
   const verdict = cleared===4 ? 'Passed' : cleared===0 ? 'Missed' : 'Inconclusive';
   const message = width===2048 ? verdict+' · ' : '';
   const cls = cleared===4 ? 'good' : cleared===0 ? 'bad' : '';
   return '<div class="card"><div class="line"><b>'+dot(colors[a])+a+'</b><small>'+
     (a==='Butterfly'?'Primary':'Alternative')+'</small></div><strong>'+
     multiple(Math.min(...rounds))+' – '+multiple(Math.max(...rounds))+
     '</strong> <small>vs Dense</small><div class="'+cls+'">'+message+cleared+
     ' of 4 rounds reached 1.25×</div></div>';
 }).join('');
 put('criterion', width===2048 ?
    'At D = 2,048 each candidate must reach 1.25× the Dense speed in every round. Missing in all four is negative. Mixed rounds are inconclusive.' :
    'These widths are descriptive. The preselected test applies at D = 2,048 only.');
 $('rounds').innerHTML = arms.map(a => row(a,[...stats[a].by_round_ms, stats[a].startup_ms]
    .map(v => v.toFixed(3)+' ms'))).join('');
 $('ratios').innerHTML = ['Dense/Butterfly','Dense/Cycle','Dense/Fixed','Cycle/Fixed'].map(label =>
    row(label,[...ratios[label].by_round, ratios[label].overall].map(multiple))).join('');
 $('scale').innerHTML = arms.slice(1).map(a => row(dot(colors[a])+a, widths.map(d => {
    const ratio = report.widths[d].ratios['Dense/'+a].overall;
    const cls = ratio<1 ? 'bad' : 'good';
    return '<span class="'+cls+'" aria-current="'+(d===width)+'">'+multiple(ratio)+'</span>';
 }))).join('');
 $('macs').innerHTML = arms.map(a => {
   const v = stats[a], parts = [v.projection_macs,v.attention_macs,v.readout_macs];
   return row(a,[bar(parts.map((x,i) => [macColors[i],x/work])),
     ...parts.concat(v.forward_macs).map(x => (x/1e9).toFixed(3)),
     (100*v.forward_macs/stats.Dense.forward_macs).toFixed(1)+'%']);
 }).join('');
 $('exact').innerHTML = arms.map(a => row(a,[stats[a].projection_parameters,
    stats[a].parameters,stats[a].forward_macs].map(fmt))).join('');
 put('cost','At D = '+fmt(width)+', Butterfly runs '+steps+' stages per projection. Cycle and Fixed use one. '+
    'All four models spend '+(stats.Dense.attention_macs/1e9).toFixed(3)+' billion multiply–accumulates on attention.');
}

const maps = ['QKV','attention output','expansion','contraction'];
const labels = () => Array.from({length:n}, (_,i) => i);
const factors = a => a==='Butterfly' ? steps : 1;
const bit = (a, index, sub) => a==='Butterfly' ? sub : a==='Cycle' ? index%steps : 0;
function advance(before, a, index, sub) {
 const stride = 1 << bit(a,index,sub);
 return before.map((v,i) => a==='Dense' || v || before[i^stride]);
}
function spread(a, completed, partial=0) {
 let live = labels().map(i => i===start);
 for (let index=0; index<completed; index++)
   for (let sub=0; sub<factors(a); sub++) live = advance(live,a,index,sub);
 for (let sub=0; sub<partial; sub++) live = advance(live,a,completed,sub);
 return live;
}
const shade = (i, before, after) => i===start ? from : before[i] ? retained : after[i] ? added : idle;
function diagram(index) {
 const factor = arm==='Butterfly' ? stage-1 : 0;
 const before = spread(arm,index,factor), after = advance(before,arm,index,factor);
 const k = bit(arm,index,factor), stride = 1 << k, other = start^stride;
 $('factor').style.display = arm==='Butterfly' ? 'flex' : 'none';
 put('stageName','Stage '+stage+' of '+steps);
 put('pair',arm+' · bit '+k+' · '+start+' ↔ '+other+' · '+sum(before)+' → '+sum(after)+' reachable');
 const edge = Math.min(88,940/n), w = edge*n, h = 169;
 const center = i => edge*(i+.5);
 let svg = '';
 function line(i,j,color,weight,opacity) {
   return '<line x1="'+center(i)+'" x2="'+center(j)+'" y1="32" y2="'+(h-32)+
     '" stroke="'+color+'" stroke-width="'+weight+'" stroke-opacity="'+opacity+'"/>';
 }
 // The diagonal is a paired bundle. A vertical line retains the same label.
 for (const i of labels()) {
   svg += line(i,i,before[i] ? retained : '#adbdc4',1.5,.7);
   if (!before[i]) svg += line(i,i^stride,'#95a8b1',1,.5);
 }
 for (const i of labels())
   if (before[i] && i!==start) svg += line(i,i^stride,retained,1.7,.7);
 svg += line(start,other,from,3.5,1);
 for (const i of labels()) {
   const size = Math.min(edge-4,48);
   for (const y of [0,h-32]) {
     const c = shade(i,before,y ? after : before);
     const text = (c===from || c===retained) ? '#fff' : from;
     svg += '<g data-bundle="'+i+'"><title>Start at bundle '+i+'</title><rect x="'+
       (center(i)-size/2)+'" y="'+y+'" width="'+size+'" height="32" rx="5" fill="'+c+
       '"/><text x="'+center(i)+'" y="'+(y+21)+'" fill="'+text+'">'+i+'</text></g>';
   }
 }
 $('diagram').setAttribute('viewBox','0 0 '+w+' '+h);
 $('diagram').style.minWidth = Math.max(220, n*25)+'px';
 $('diagram').innerHTML = svg;
 const description = {
   Butterfly:'Butterfly runs all '+steps+' pairing bits inside each map. Move the stage slider on map 1 to watch reach double.',
   Cycle:'Cycle uses one bit per map and advances it across layers. Starting from the input, it reaches all '+n+' bundles after '+steps+' maps.',
   Fixed:'Fixed always flips bit 0. It keeps reaching the same two labels, even after all 16 maps.'
 };
 put('wiring',description[arm]+' Here each label i pairs with i XOR '+stride+'.');
}

function draw() {
 const index = Number($('map').value)-1;
 $('prev').disabled = index===0;
 $('next').disabled = index===15;
 put('mapName','Map '+(index+1)+' · Layer '+(1+Math.floor(index/4))+' · '+maps[index%4]);
 put('bundleLabel','Input channels '+fmt(64*start)+'–'+fmt(64*start+63)+' · '+n+' bundles');
 $('source').value = start;
 $('reach').innerHTML = arms.map(a => {
   const before = spread(a,index), after = spread(a,index+1);
   const cells = labels().map(i => '<span title="Bundle '+i+'" style="background:'+
       shade(i,before,after)+'"></span>').join('');
   return '<div class="row"><b>'+a+'</b><div class="track">'+cells+'</div><b>'+
      sum(after)+' / '+n+'</b></div>';
 }).join('');
 diagram(index);
}
function resize(d) {
 width = d;
 n = width/64;
 steps = Math.log2(n);
 start %= n;
 stage = Math.min(stage,steps);
 $('stage').max = steps;
 $('stage').value = stage;
 $('source').innerHTML = labels().map(i => '<option>'+i+'</option>').join('');
 put('widthLabel',n+' heads · 64 channels each · T = 512');
 measures();
 draw();
}
put('device',report.device.name+' · 4 rounds · BF16');
for (const name of ['setup','timing','verifier']) {
 const p = document.createElement('p');
 const code = document.createElement('code');
 code.textContent = report[name];
 p.append(name+' · ',code);
 $('hashes').append(p);
}
$('legend').innerHTML = key(from,'Starting label')+key(retained,'Already reached')+
  key(added,'Newly reached')+key(idle,'Unreached');
$('costLegend').innerHTML = ['Projections','Attention','Byte readout'].map((label,i) =>
  key(macColors[i],label)).join('');
$('source').onchange = e => {start=Number(e.target.value);draw()};
$('diagram').onclick = e => {
 const group = e.target.closest('[data-bundle]');
 if (group) {start=Number(group.dataset.bundle);draw()}
};
$('map').oninput = draw;
$('stage').oninput = e => {stage=Number(e.target.value);draw()};
$('prev').onclick = () => {$('map').stepDown();draw()};
$('next').onclick = () => {$('map').stepUp();draw()};
buttons('styles',['Butterfly','Cycle','Fixed'],arm, a => {arm=a;draw()});
buttons('widths',widths,width,resize);
resize(width);
</script>
</html>
"""


def render(out):
    """Embed a single verified report. The page makes no network requests."""
    report = json.loads((out / 'verified.json').read_bytes())
    for d in (256, 512, 1024, 2048):
        group = report['widths'][str(d)]
        for name in ('Dense', 'Butterfly', 'Cycle', 'Fixed'):
            arm = group['arms'][name]
            if len(arm['by_round_ms']) != 4 or arm['ms'] <= 0:
                raise ValueError(f'Incomplete timing for {name} at width {d}')
    payload = json.dumps(report, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    path = out / 'comparison.html'
    path.write_text(PAGE.replace('__REPORT__', payload), encoding='utf-8')
    return path


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -B show_channel_cost.py OUT')
    print(render(Path(sys.argv[1])))
