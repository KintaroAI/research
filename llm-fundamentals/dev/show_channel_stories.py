"""Build an offline F166 comparison from the verified report and both sample sets."""
from hashlib import sha256
import json
from pathlib import Path
import sys


WIDTHS = (1024, 2048)
ARMS = ('Dense', 'Cycle', 'Butterfly', 'Fixed')
SEEDS = (1461, 1462)
PROMPTS = (
    'On her walk to the pond, Mia saw a little green frog with a hat.',
    'Ben made a red kite. A strong wind took it all the way up into a',
    '"Can I help?" asked Jo. Her dad gave her a bowl and a big spoon.',
    'The sun went down. Two little foxes hid under a tree and waited.',
)
# SHA-256 of F166 channel_samples.uniforms().numpy().tobytes(), 4 × 192 float64.
UNIFORMS = 'b421fb92244f973abdc332b1f0c200996bc292e4102e25e928efa14a5a063a70'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_contrasts(group):
    """Preserve both starts, the preselected Dense prerequisite and partial results."""
    fits = group['fits']
    expected = {f'{a}-{s}' for a in ARMS for s in SEEDS}
    complete = fits.keys() == expected and all(f['status'] == 'complete' for f in fits.values())
    require(fits.keys() <= expected and complete == group['complete'], 'Incorrect coverage')
    scores = {}
    for label, fit in fits.items():
        require(label == f"{fit['arm']}-{fit['seed']}" and fit['width'] == group['width']
                and fit['status'] in ('complete', 'nonfinite', 'regression', 'timeout', 'bigram'),
                f'Wrong fit {label}')
        if fit['status'] == 'complete':
            require(fit['step'] == 20000 and fit['report'] is not None, f'Incomplete {label}')
            scores[label] = fit['report']['bpb']
        else:
            require(fit['report'] is None, f'Unexpected report for {label}')
    dense_ok = all(scores.get(f'Dense-{s}', float('inf')) < 1.5 for s in SEEDS)
    elapsed = sum(f['seconds'] for f in fits.values())
    require(dense_ok == group['dense_ok'] and abs(elapsed-group['training_seconds']) < 1e-8,
            'Incorrect control or duration')
    eligible = complete and dense_ok and group['training_seconds'] <= 65*60
    for key in ('Cycle', 'Butterfly', 'Fixed', 'Cycle-Fixed'):
        left, right, limit = ('Cycle', 'Fixed', -.01) if key == 'Cycle-Fixed' else (key, 'Dense', .05)
        check = group['contrasts'][key]
        require((check['left'], check['right'], check['limit']) == (left, right, limit)
                and check['seeds'] == list(SEEDS),
                f'Unexpected comparison {key}')
        gaps, passes = [], []
        for seed in SEEDS:
            a, b = scores.get(f'{left}-{seed}'), scores.get(f'{right}-{seed}')
            if a is None or b is None:
                gaps.append(None)
            else:
                gaps.append(a-b)
                # Match the verifier's addition order at the decision boundary.
                passes.append(a <= b+limit)
        verdict = 'descriptive'
        if eligible:
            verdict = 'pass' if all(passes) else 'fail' if not any(passes) else 'inconclusive'
        require(gaps == check['gaps'] and verdict == check['verdict'], f'Incorrect comparison {key}')
    require(group['verdict'] == group['contrasts']['Cycle']['verdict'], 'Wrong primary verdict')


def check_samples(samples, group, setup, sampler):
    """Tie every displayed byte to its prompt, generation run and verified model."""
    width = group['width']
    require(samples['width'] == width and samples['setup'] == setup and samples['device'] == group['device'],
            f'{width} samples refer to a different setup')
    require(samples['sampler'] == sampler and samples['uniforms'] == UNIFORMS
            and samples['temperature'] == .8 and samples['max_bytes'] == 192,
            f'Unexpected sampler for width {width}')
    fits = group['fits']
    skipped = {k: f['status'] for k, f in fits.items() if f['status'] != 'complete'}
    require(samples['skipped'] == skipped and samples['fits'].keys() == fits.keys()-skipped.keys(),
            f'Unexpected sample coverage for width {width}')
    for label, generated in samples['fits'].items():
        require(generated['sha'] == fits[label]['checkpoint'] and generated['max_error'] == 0
                and generated['replayed'] == 4*192, f'Checkpoint or replay mismatch for {width} {label}')
        for i, (row, prompt) in enumerate(zip(generated['rows'], PROMPTS, strict=True)):
            raw = bytes.fromhex(row['hex'])
            require(row['prompt'] == prompt and row['seed'] == 16600+i and len(raw) == row['n'] == 192
                    and raw.hex() == row['hex'] and sha256(raw).hexdigest() == row['sha256']
                    and raw.decode(errors='replace') == row['continuation'],
                    f'Corrupt sample for {width} {label} prompt {i+1}')


def load(out):
    raw = (out/'verified.json').read_bytes()
    report = json.loads(raw)
    require(report['held_targets'] == {'report': 1048576, 'validation': 131072},
            'Unexpected held-out sample size')
    sampler = sha256(Path(__file__).with_name('channel_samples.py').read_bytes()).hexdigest()
    hashes = {'verified.json': sha256(raw).hexdigest(), 'setup.json': report['setup'],
              'channel_samples.py': sampler, 'Uniform draws': UNIFORMS}
    # The comparison can also be rebuilt from the three portable JSON files alone.
    if (out/'setup.json').is_file():
        require(sha256((out/'setup.json').read_bytes()).hexdigest() == report['setup'], 'Setup digest mismatch')
    samples = {}
    for width in WIDTHS:
        key = str(width)
        group = report['widths'][key]
        require(group['width'] == width, f'Wrong width {width}')
        check_contrasts(group)
        name = f'{width}/samples.json'
        raw = (out/name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        generated = json.loads(raw)
        check_samples(generated, group, report['setup'], sampler)
        samples[key] = {k: v['rows'] for k, v in generated['fits'].items()}
    return dict(widths=report['widths'], samples=samples, hashes=hashes, prompts=PROMPTS)


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F166 · TinyStories with full causal attention</title>
<style>
:root{--ink:#192d3d;--soft:#4e6473;--line:#d7e1e2;--teal:#077466;--paper:#f3f6f5;--navy:#173448}
*{box-sizing:border-box}
body{color:var(--ink);background:var(--paper);margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:1100px;margin:auto;padding:34px 22px}
header{padding:0 2px 12px}
h1,h2,h3,p{margin:0 0 .55em}
h1,h2,h3{line-height:1.16;letter-spacing:-.03em}
h1{font-size:clamp(31px,4.5vw,50px)}
h2{font-size:clamp(23px,3.2vw,31px)}
h3{font-size:19px;margin-top:1.2em}
p{max-width:87ch}
a{color:var(--teal);text-underline-offset:3px}
small,.note,footer{color:var(--soft);font-size:14px}
.tag{font:650 12px/1.8 ui-monospace,monospace;color:var(--teal);letter-spacing:.08em;text-transform:uppercase}
.line,.cluster,.options,.nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.line,.nav{justify-content:space-between}
.line{margin:0 0 12px}
.options{gap:4px}
section,.nav{border:1px solid var(--line);background:white;border-radius:15px}
section{padding:clamp(14px,2.7vw,29px);margin:16px 0;scroll-margin-top:100px}
.nav{padding:11px 16px;position:sticky;top:5px;z-index:3;box-shadow:0 4px 16px #18384312}
button,select{background:white;border:1px solid var(--line);border-radius:7px;color:var(--ink);
 font:620 14px system-ui,sans-serif;padding:8px 12px;cursor:pointer}
button:hover{background:#ecf4f2}
button:disabled{opacity:.5;cursor:default}
button[aria-pressed=true]{background:var(--navy);border-color:var(--navy);color:white}
:focus-visible{outline:3px solid #dd701c;outline-offset:2px}
summary{font-weight:650;cursor:pointer}
details{margin-top:15px}
details>p{margin-top:8px}
.overflow{overflow-x:auto;max-width:100%;margin:12px 0}
table{width:100%;border-collapse:collapse;text-align:right;font-size:14px;
 font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{border-bottom:1px solid var(--line);padding:10px}
th{font-weight:630}
thead th{color:var(--soft);font-size:13px}
th:first-child{text-align:left;padding-left:0}
td:last-child,th:last-child{padding-right:0}
.picked{background:#eff5f5}
.badge{font-size:13px;font-weight:650;border-radius:6px;padding:4px 8px;background:#e9eef1;color:#3b5365}
.pass{background:#e0f4ec;color:#076255}
.fail{background:#fbe9e1;color:#983f1b}
.inconclusive{background:#fff2cf;color:#865610}
.swatch{width:11px;height:11px;background:var(--arm);border-radius:3px;display:inline-block;margin-right:6px}
#legend{gap:16px;font-size:14px}
#legend label,.check{cursor:pointer}
input{accent-color:var(--teal);cursor:pointer}
input[type=checkbox]{margin:0 5px 0 0;vertical-align:middle}
input[type=range]{width:calc(100% - 26px);margin:0 0 0 27px}
#plot{display:block;width:100%;height:310px;touch-action:pan-y;cursor:crosshair}
#plot text{fill:var(--soft);font:12px system-ui,sans-serif}
#cursorBox{padding:10px 15px;border-radius:10px;background:var(--paper)}
#cursorBox .line{margin:0 0 4px}
output{font-weight:620;font-variant-numeric:tabular-nums}
#focus{font-size:13px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
article{border:1px solid var(--line);border-top:3px solid var(--arm);border-radius:10px;padding:15px;min-width:0}
.story{font:18px/1.55 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere;margin:12px 0}
.prompt{color:#526878;background:#edf1f4}
article summary{font-size:13px;color:var(--soft)}
code{overflow-wrap:anywhere}
footer{padding:4px 2px 24px}
@media(max-width:740px){main{padding:18px 10px}.grid{grid-template-columns:1fr}
 .nav,.cluster{gap:6px}.nav{padding:9px}.nav strong{font-size:13px}
 button,select{padding:7px 9px;font-size:13px}
 .nav>.cluster{width:100%;justify-content:space-between}
 section{scroll-margin-top:130px}th,td{padding:8px 7px}
 th:first-child{position:sticky;left:0;background:white;box-shadow:2px 0 4px #ffffffaa}
 #legend{gap:8px}#plot{height:270px}}
</style>
<main>
<header>
 <div class="line"><span class="tag">F166 &nbsp; / &nbsp; LLM fundamentals</span>
 <small><a href="#report">Scores</a> &nbsp; <a href="#learning">Curves</a> &nbsp; <a href="#samples">Stories</a></small></div>
 <h1>Can crossed channels learn TinyStories?</h1>
 <p>Four Transformers mix channels differently. Every head keeps full causal attention over
 512 bytes. Each completed fit uses 20,000 updates and 40,960,000 targets.</p>
 <p class="note">Compare training time within a width. The two widths ran on different GPUs.
 The goal is to match Dense at the same width and training budget.</p>
</header>
<nav class="nav" aria-label="Choose a matched comparison">
 <div class="cluster"><strong>Width</strong><div id="widths" class="options"></div></div>
 <div class="cluster"><strong>Start</strong><div id="seeds" class="options"></div></div>
</nav>
<section id="report">
 <div class="tag" id="device"></div>
 <h2 id="headline" aria-live="polite"></h2>
 <p>Lower bits per byte means better next-byte prediction. Positive gaps mean the first model
 needed more bits. A candidate passes if it uses at most 0.05 bits more than Dense on
 <strong>each</strong> start.</p>
 <div class="overflow"><table>
  <thead><tr><th>Paired report gaps</th><th>Start 1461</th><th>Start 1462</th><th>Limit</th><th>Both starts</th></tr></thead>
  <tbody id="comparisons"></tbody>
 </table></div>
 <p class="note">Cycle versus Dense is the primary test. Cycle versus Fixed tests whether changing
 partners helps with identical initial weights and equal parameter counts. It requires at least
 0.01 fewer bits on both starts. Split results are inconclusive. Decisions use unrounded scores.</p>
 <p id="qualification" class="note"></p>
 <h3 id="scoresTitle"></h3>
 <div class="overflow"><table>
  <thead><tr><th>Model</th><th>Bits/byte ↓</th><th>Accuracy ↑</th><th>Train time</th>
    <th>Speed vs Dense</th><th>Parameters</th><th>Status</th></tr></thead>
  <tbody id="scores"></tbody>
 </table></div>
 <p class="note">Report scores use 1,048,576 separate held-out targets after reloading the final weights.
 Accuracy counts exact next-byte hits. Speed is Dense training time divided by model training time
 at 20,000 updates. A faster run can still finish with higher loss.</p>
 <details><summary>Where in the row do errors occur?</summary>
  <p class="note">Mean report loss by target position in each 512-byte row. Position 1 has one input byte.
  The final prediction can attend to all 512. This profile alone cannot establish long-range recall.</p>
  <div class="overflow"><table>
   <thead><tr><th>Bits/byte</th><th>1</th><th>2–16</th><th>17–64</th><th>65–128</th>
      <th>129–256</th><th>257–512</th></tr></thead><tbody id="positions"></tbody>
  </table></div>
 </details>
</section>

<section id="learning">
 <div class="tag">Open validation &nbsp; / &nbsp; 131,072 targets</div>
 <h2>How quickly did each model learn?</h2>
 <div class="line">
  <div id="axes" class="options"></div>
  <label class="check"><input id="zoom" type="checkbox" checked>From 4,000 updates</label>
 </div>
 <div class="line"><div id="legend" class="cluster"></div><small>Bits per byte ↓</small></div>
 <svg xmlns="http://www.w3.org/2000/svg" id="plot" role="img" aria-label="Validation loss by model"></svg>
 <div id="cursorBox">
  <div class="line"><output id="selection" for="cursor"></output>
    <button id="focus">Use Dense’s final training time</button></div>
  <input type="range" id="cursor" min="0" max="10000" aria-label="Select recorded training point">
 </div>
 <div class="overflow"><table>
  <thead><tr><th>Last observation</th><th>Updates</th><th>Elapsed</th>
     <th>Bits/byte ↓</th><th>Accuracy ↑</th></tr></thead>
  <tbody id="readout"></tbody>
 </table></div>
 <p class="note">Point at the chart or use the slider. Each row gives the latest measured value
 at or before the cursor, including earlier points outside the zoom. The lines only connect
 observations. No model is extended beyond its run.</p>
 <h3>First observed threshold crossings</h3>
 <div class="overflow"><table>
  <thead><tr><th>Model</th><th>≤ 1.5 bits/byte</th><th>≤ 1.2 bits/byte</th></tr></thead>
  <tbody id="crossings"></tbody>
 </table></div>
 <p class="note">The clock counts training alone. It excludes evaluation, setup and checkpoint saves.
 An em dash marks an unavailable observation. A numerical stop omits the final attempted interval from the clock.</p>
</section>

<section id="samples">
 <div class="tag">Fixed prompts &nbsp; / &nbsp; Unfiltered samples</div>
 <h2>Read the continuations side by side</h2>
 <div class="line">
  <div class="cluster"><strong>Prompt</strong><div id="prompts" class="options"></div></div>
  <select id="pair" aria-label="Select models to read together">
   <option value="all">All four models</option>
   <option>Cycle / Dense</option><option>Cycle / Fixed</option>
   <option>Butterfly / Dense</option><option>Fixed / Dense</option>
  </select>
 </div>
 <p id="sampleInfo" class="note"></p>
 <div id="stories" class="grid"></div>
 <p class="note" style="margin-top:12px">The shaded 64-byte prefix is given. Every model draws
 192 more bytes from the full distribution at temperature 0.8. Sampling uses the same uniform
 draws across models for a given prompt. Invalid UTF-8 appears as �. The original bytes are available
 below each sample. Four short prompts cannot establish story coherence.</p>
</section>
<section>
 <div class="tag">Reading the evidence</div>
 <h2>What changes inside the Transformer?</h2>
 <p id="wiring"></p>
 <p>Dense mixes all features in each projection. Fixed always joins the same pairs of 64-channel bundles.
 Cycle changes the partner at each successive projection. Butterfly cycles through every pairing
 bit inside each projection. All four use four layers, normalized queries and keys, and a tied
 256-byte readout.</p>
 <p>At fixed depth, projection work is O(TD²) for Dense, O(TD) for Cycle and Fixed, and
 O(TD log₂(D/64)) for Butterfly. Full causal attention still costs <strong>O(T²D)</strong>.
 Every head can use all earlier tokens in the current row and the current token.</p>
 <p class="note">Within each start and width the models share embeddings at initialization, training
 examples, optimizer and learning-rate schedule. Only Cycle and Fixed match exactly in parameter count.
 The two starts assess repeatability on this schedule. Parameter-matched comparisons against smaller
 dense models and longer contexts remain open.</p>
</section>
<footer>
 <strong>F166 · TinyStories</strong> &nbsp; Offline comparison
 <details><summary>File fingerprints and verification</summary>
  <p>Final scores come from the verifier’s reload with FP64 log-softmax. Earlier validation points
  and training times come from recorded histories. The page builder checks the setup link,
  each sampled checkpoint identifier, prompt, sampling settings, replay count and continuation digest.</p>
  <div id="hashes"></div>
 </details>
</footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const data = JSON.parse($('payload').textContent);
const arms = ['Dense','Cycle','Butterfly','Fixed'];
const colors = {Dense:'#3b5c95',Cycle:'#027565',Butterfly:'#8046a9',Fixed:'#aa571b'};
const dash = {Dense:'',Cycle:'',Butterfly:'7 3',Fixed:'3 3'};
const verdicts = {pass:'Pass',fail:'Fail',inconclusive:'Inconclusive',descriptive:'Descriptive'};
const label = a => '<span class="swatch" style="--arm:'+colors[a]+'"></span>'+a;
const count = x => x.toLocaleString('en-US');
const gap = x => x==null ? '—' : (x<0?'−':x>0?'+':'')+Math.abs(x).toFixed(5);
const accuracy = x => (100*x).toFixed(3)+'%';
const seconds = x => x.toFixed(2)+' s';
const row = (name,cells) => '<tr><th scope="row">'+name+'</th>'+
 cells.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
const put = (id,text) => $(id).textContent=text;
let width = 1024, seed = 1461, promptIndex = 0, axis = 'step', cutoff = Infinity;
const group = () => data.widths[width];
const fit = a => group().fits[a+'-'+seed];
const historyFor = a => fit(a)?.history ?? [];

function options(id, values, initial, choose) {
 const parent = $(id);
 function select(value) {
   for (const b of parent.children) b.setAttribute('aria-pressed',String(b.value===String(value)));
 }
 for (const [value,name] of values) {
   const b = document.createElement('button');
   b.textContent = name;
   b.value = value;
   b.onclick = () => {select(value);choose(value)};
   parent.append(b);
 }
 select(initial);
 return select;
}

function scores() {
 const g = group();
 put('device','Paired test · D = '+count(width)+' · '+g.device.name);
 put('headline',{
   pass:'Cycle stayed within the Dense margin on both starts',
   fail:'Cycle missed the Dense margin on both starts',
   inconclusive:'Cycle met the Dense margin on one start',
   descriptive:'Only descriptive comparisons are available'
 }[g.verdict]);
 $('comparisons').innerHTML = ['Cycle','Butterfly','Fixed','Cycle-Fixed'].map(name => {
   const c = g.contrasts[name];
   return row(label(c.left)+' − '+c.right,[...c.gaps.map(gap),'≤ '+gap(c.limit),
     '<span class="badge '+c.verdict+'">'+verdicts[c.verdict]+'</span>']);
 }).join('');
 for (const r of $('comparisons').rows) r.cells[seed===1461 ? 1 : 2].className='picked';
 const issues = [];
 if (!g.complete) issues.push('Some runs are missing or stopped early.');
 if (!g.dense_ok) issues.push('Dense must finish below 1.5 bits per byte on both starts.');
 if (g.training_seconds>65*60) issues.push('Training exceeded the 65-minute budget.');
 put('qualification',issues.join(' '));
 put('scoresTitle','Final report · start '+seed);
 const dense = fit('Dense');
 $('scores').innerHTML = arms.map(a => {
   const f = fit(a), r = f?.report;
   const speed = r && dense?.report ? (dense.seconds/f.seconds).toFixed(3)+'×' : '—';
   return row(label(a),[r ? r.bpb.toFixed(5) : '—',r ? accuracy(r.accuracy) : '—',
      f?.history.length ? seconds(f.seconds) : '—',speed,f ? count(f.parameters) : '—',
      f?.status ?? 'missing']);
 }).join('');
 $('positions').innerHTML = arms.map(a => {
   const values = fit(a)?.report?.position;
   const boundaries = [0,1,16,64,128,256,512];
   return row(label(a),boundaries.slice(1).map((end,i) => {
     const start = boundaries[i];
     return values ? (values.slice(start,end).reduce((x,y)=>x+y,0)/(end-start)).toFixed(4) : '—';
   }));
 }).join('');
 $('crossings').innerHTML = arms.map(a => row(label(a),['1.5','1.2'].map(key => {
   const p = fit(a)?.crossings[key];
   return p ? count(p.step)+' updates · '+seconds(p.seconds) : '—';
 }))).join('');
 $('focus').disabled = !dense?.report;
 put('wiring','At D = '+count(width)+' there are '+(width/64)+' bundles of 64 channels. '+
   'Butterfly reaches all bundles in '+Math.log2(width/64)+' stages per projection. '+
   'Cycle spreads through them over '+Math.log2(width/64)+' successive projections.');
}

function stories() {
 const mode = $('pair').value;
 const shown = mode==='all' ? arms : mode.split(' / ');
 put('sampleInfo','Width '+count(width)+' · training seed '+seed+' · sampling seed '+(16600+promptIndex));
 $('stories').replaceChildren();
 for (const a of shown) {
   const card = document.createElement('article');
   card.style.setProperty('--arm',colors[a]);
   const title = document.createElement('strong');
   title.textContent = a;
   card.append(title);
   const sample = data.samples[width][a+'-'+seed]?.[promptIndex];
   const block = document.createElement('p');
   card.append(block);
   if (sample) {
     const prefix = document.createElement('span');
     prefix.className = 'prompt';
     prefix.textContent = sample.prompt;
     block.className = 'story';
     block.append(prefix,document.createTextNode(sample.continuation));
     const raw = document.createElement('details');
     const summary = document.createElement('summary');
     summary.textContent = 'Continuation bytes and SHA-256';
     const hex = document.createElement('code');
     hex.textContent = sample.hex;
     const hash = document.createElement('code');
     hash.textContent = sample.sha256;
     raw.append(summary,hex,document.createElement('hr'),hash);
     card.append(raw);
   } else {
     block.textContent = 'No completed model for this start. Status '+(fit(a)?.status ?? 'missing')+'.';
   }
   $('stories').append(card);
 }
}

const svg = $('plot');
let events = [], position, height, xScale, yScale;
function shape(tag, attrs, parent=svg, text='') {
 const el = document.createElementNS('http://www.w3.org/2000/svg',tag);
 for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v);
 el.textContent = text;
 parent.append(el);
 return el;
}
const visible = a => $('show'+a).checked;
const inView = p => !$('zoom').checked || p.step>=4000;
const nearest = value => events.reduce((best,t,i) =>
    Math.abs(t-value)<Math.abs(events[best]-value) ? i : best,0);

function inspect(index) {
 cutoff = events[index] ?? Infinity;
 // The thumb follows the same time scale as the plot, even for irregular evaluation times.
 $('cursor').value = events.length>1 ? 10000*(cutoff-events[0])/(events.at(-1)-events[0]) : 0;
 const title = axis==='step' ? count(cutoff)+' updates' : seconds(cutoff)+' training time';
 put('selection',events.length ? title : 'No recorded points in view');
 $('cursor').setAttribute('aria-valuetext',$('selection').textContent);
 if (position) {
   position.replaceChildren();
   shape('line',{x1:xScale(cutoff),x2:xScale(cutoff),y1:12,y2:height-46,
     stroke:'#5d747e','stroke-dasharray':'4 4'},position);
 }
 $('readout').innerHTML = arms.map(a => {
   const p = historyFor(a).filter(o=>o[axis]<=cutoff).at(-1);
   if (p && position && visible(a) && inView(p)) {
     shape('circle',{cx:xScale(p[axis]),cy:yScale(p.bpb),r:5,
        fill:colors[a],stroke:'white','stroke-width':1.5},position);
   }
   const fields = p && events.length ? [count(p.step),seconds(p.seconds),p.bpb.toFixed(5),accuracy(p.accuracy)]
                                   : ['—','—','—','—'];
   return row(label(a),fields);
 }).join('');
}

function plot() {
 svg.replaceChildren();
 position = null;
 const w = svg.clientWidth;
 height = svg.clientHeight;
 const left = 50, right = w-22, top = 12, bottom = height-46;
 const shown = a => historyFor(a).filter(inView);
 const all = arms.flatMap(shown);
 events = [...new Set(all.map(p=>p[axis]))].sort((x,y)=>x-y);
 $('cursor').disabled = events.length<=1;
 const selection = Number.isFinite(cutoff) && events.length ? nearest(cutoff) : events.length-1;
 const losses = arms.filter(visible).flatMap(shown).map(p=>p.bpb);
 if (!losses.length) {
   shape('text',{x:w/2,y:height/2,'text-anchor':'middle'},svg,'No selected observations in view');
   inspect(selection);
   return;
 }
 const x0 = events[0], x1 = events.at(-1);
 const low = Math.min(...losses), high = Math.max(...losses);
 const pad = Math.max(.005,(high-low)*.08);
 const y0 = Math.max(0,low-pad), y1 = high+pad;
 xScale = x => x0===x1 ? (left+right)/2 : left+(x-x0)/(x1-x0)*(right-left);
 yScale = y => bottom-(y-y0)/(y1-y0)*(bottom-top);
 for (let j=0; j<=5; j++) {
   const value = y0+(y1-y0)*j/5, y = yScale(value);
   shape('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#dce5e7'});
   shape('text',{x:left-7,y:y+4,'text-anchor':'end'},svg,value.toFixed(y1-y0<.1?3:2));
 }
 const intervals = w>620 ? 5 : 3;
 for (let j=0; j<=(x0===x1 ? 0 : intervals); j++) {
   const x = x0+(x1-x0)*j/intervals;
   const text = axis==='step' ? (x/1000).toFixed(1)+'k' : x.toFixed(x1-x0<8 ? 2 : 0);
   shape('text',{x:xScale(x),y:bottom+18,'text-anchor':'middle'},svg,text);
 }
 shape('text',{x:(left+right)/2,y:height-4,'text-anchor':'middle'},svg,
   axis==='step' ? 'Training updates' : 'Elapsed training seconds');
 for (const a of arms.filter(visible)) {
   const series = shown(a);
   if (!series.length) continue;
   const points = series.map(p=>xScale(p[axis])+','+yScale(p.bpb)).join(' ');
   shape('polyline',{points,fill:'none',stroke:colors[a],'stroke-width':2.3,'stroke-dasharray':dash[a]});
   for (const p of series) shape('circle',{cx:xScale(p[axis]),cy:yScale(p.bpb),r:3,fill:colors[a]});
 }
 position = shape('g',{});
 inspect(selection);
}
function track(e) {
 if (!position) return;
 const x = e.clientX-svg.getBoundingClientRect().left;
 const i = events.reduce((k,v,j)=>Math.abs(xScale(v)-x)<Math.abs(xScale(events[k])-x)?j:k,0);
 inspect(i);
}
svg.onpointerdown = track;
svg.onpointermove = e => {if (e.pointerType==='mouse' || e.buttons) track(e)};
$('cursor').oninput = e => {
 if (events.length) inspect(nearest(events[0]+(events.at(-1)-events[0])*e.target.value/10000));
};
$('cursor').onkeydown = e => {
 const delta = {ArrowRight:1,ArrowUp:1,ArrowLeft:-1,ArrowDown:-1,PageUp:4,PageDown:-4}[e.key];
 if (!delta) return;
 e.preventDefault();
 inspect(Math.min(events.length-1,Math.max(0,nearest(cutoff)+delta)));
};
$('zoom').onchange = plot;
$('pair').onchange = stories;
window.addEventListener('resize',plot);
for (const a of arms) {
 const el = document.createElement('label');
 el.innerHTML = '<input type="checkbox" id="show'+a+'" checked>'+label(a);
 $('legend').append(el);
 $('show'+a).onchange = plot;
}
function update() {
 cutoff = Infinity;
 $('zoom').disabled = !arms.some(a=>historyFor(a).some(p=>p.step>=4000));
 if ($('zoom').disabled) $('zoom').checked=false;
 scores();
 stories();
 plot();
}
options('widths',[1024,2048].map(d => [d,count(d)+' · '+
 data.widths[d].device.name.replace('NVIDIA GeForce RTX ','')]),width,d=>{width=d;update()});
options('seeds',[[1461,'1461'],[1462,'1462']],seed,s=>{seed=s;update()});
options('prompts',data.prompts.map((_,i)=>[i,String(i+1)]),promptIndex,i=>{promptIndex=i;stories()});
const selectAxis = options('axes',[['step','Updates'],['seconds','Training time']],axis,
 value=>{axis=value;cutoff=Infinity;plot()});
$('focus').onclick = () => {
 axis = 'seconds';
 selectAxis(axis);
 cutoff = fit('Dense').seconds;
 plot();
};
for (const [name,digest] of Object.entries(data.hashes)) {
 const p = document.createElement('p');
 const code = document.createElement('code');
 code.textContent = digest;
 p.append(name+' · ',code);
 $('hashes').append(p);
}
update();
</script>
</html>
"""


def render(out):
    payload = json.dumps(load(out), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    page = out/'comparison.html'
    page.write_text(PAGE.replace('__DATA__', payload), encoding='utf-8')
    return page


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -B show_channel_stories.py OUT')
    print(render(Path(sys.argv[1])))
