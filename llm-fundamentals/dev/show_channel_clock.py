"""F173. Offline curves, paired decisions and unfiltered TinyStories continuations."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

from show_channel_stories import PROMPTS, SEEDS, check_contrasts, check_samples, require


HERE = Path(__file__).resolve().parent
ARMS = ('Cycle', 'Butterfly', 'Dense')
KEYS = {f'{a}-{s}' for a in ARMS for s in SEEDS}
COUNTS = {'validation': 131072, 'report': 1048576}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_clock(run, old):
    """Recompute the paired decision from the same rows used to draw the figures."""
    require(run['width'] == old['width'] == 2048 and run['device'] == old['device'],
            'Wrong width or device')
    fits = run['fits']
    require(fits.keys() <= KEYS and set(run['missing']) == KEYS - fits.keys(), 'Unexpected fits')
    duration = sum(f['seconds'] for f in fits.values() if f['arm'] != 'Dense')
    require(abs(duration - run['training_seconds']) < 1e-8, 'Unexpected charged time')
    for key, fit in fits.items():
        baseline = old['fits'][key]
        for field in ('arm', 'seed', 'width', 'parameters', 'initial'):
            require(fit[field] == baseline[field], f'Incompatible {key} {field}')
        if fit['arm'] == 'Dense':
            for field in ('checkpoint', 'history', 'seconds', 'step', 'report'):
                require(fit[field] == baseline[field], f'Changed control {key} {field}')
        if fit['status'] != 'complete':
            require(fit['report'] is None, f'Stopped run scored for {key}')
            continue
        history = fit['history']
        require(history[0]['step'] == history[0]['seconds'] == 0 and
                history[-1]['seconds'] == fit['seconds'] and history[-1]['step'] == fit['step']
                and fit['targets'] == fit['step']*2048, f'Wrong endpoints for {key}')
        require(all(a['step'] < b['step'] and a['seconds'] < b['seconds']
                    for a, b in zip(history, history[1:])), f'Unordered curve for {key}')
        for p in history + [fit['report']]:
            require(0 <= p['accuracy'] <= 1 and 0 <= p['bpb'] < math.inf, f'Bad score for {key}')
    for arm in ARMS[:2]:
        paired, within = [], []
        for seed in SEEDS:
            trial = fits.get(f'{arm}-{seed}')
            dense = fits.get(f'Dense-{seed}')
            if not (trial and dense and trial['report'] and dense['report']):
                paired.append(None)
                continue
            loss, ref = trial['report']['bpb'], dense['report']['bpb']
            paired.append(loss-ref)
            if dense['seconds'] <= trial['seconds'] <= 1.001*dense['seconds'] and ref < 1.5:
                within.append(loss <= ref+.05)
        decision = 'inconclusive'
        if len(within) == 2 and duration <= 55*60:
            decision = 'pass' if all(within) else 'fail' if not any(within) else decision
        check = run['contrasts'][arm]
        require(check['left'] == arm and check['right'] == 'Dense' and
                check['seeds'] == list(SEEDS) and check['limit'] == .05 and
                paired == check['gaps'] and decision == check['verdict'],
                f'Wrong equal-time result for {arm}')


def load(out, prior):
    """Bind both sets of plots and stories to the verified checkpoints on the original GPU."""
    hashes = {}

    def read(path, label):
        raw = path.read_bytes()
        hashes[label] = sha256(raw).hexdigest()
        return json.loads(raw)

    run = read(out/'verified.json', 'F173 verified.json')
    old = read(prior/'verified.json', 'F166 verified.json')
    require(run['prior'] == hashes['F166 verified.json'] and
            run['held_targets'] == old['held_targets'] == COUNTS, 'Wrong reference or splits')
    ref = old['widths']['2048']
    check_contrasts(ref)
    check_clock(run, ref)
    sampler = digest(HERE/'channel_samples.py')
    payload = dict(prompts=PROMPTS, hashes=hashes, decisions=run['contrasts'])
    for dataset, folder, path, source, group, label in (
            ('clock', out, out/'samples.json', run, run, 'F173'),
            ('prior', prior, prior/'2048/samples.json', old, ref, 'F166')):
        if (folder/'setup.json').exists():
            require(source['setup'] == digest(folder/'setup.json'), f'{label} setup mismatch')
        samples = read(path, label+' samples.json')
        check_samples(samples, group, source['setup'], sampler)
        if dataset == 'clock':
            require(samples['verified'] == hashes['F173 verified.json'], 'Wrong verification record')
            require(samples['driver'] == digest(HERE/'channel_clock_samples.py'),
                    'Unexpected generation code')
        payload[dataset] = {}
        for key in sorted(KEYS & group['fits'].keys()):
            fit = group['fits'][key]
            record = {k: fit[k] for k in ('status', 'seconds', 'step', 'targets', 'history')}
            record['report'] = ({k: fit['report'][k] for k in ('bpb', 'accuracy')}
                                if fit['report'] else None)
            if key in samples['fits']:
                record['samples'] = [row['continuation'] for row in samples['fits'][key]['rows']]
            payload[dataset][key] = record
    for seed in SEEDS:
        key = f'Dense-{seed}'
        require(payload['clock'][key] == payload['prior'][key], f'Changed Dense samples on {seed}')
    return payload


def render(out, prior):
    # Keep model-generated bytes out of HTML parsing, even if a story contains a closing tag.
    data = json.dumps(load(out, prior), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    page = out/'comparison.html'
    page.write_text(PAGE.replace('RECORDS_HERE', data), encoding='utf-8')
    return page


PAGE = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
 content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>F173 · TinyStories in the same training time</title>
<style>
*{box-sizing:border-box}
:root{--ink:#192d3d;--sub:#475e6b;--rule:#d9e2e5;--paper:#f2f6f5;--teal:#09675f;
 --Cycle:#1867b2;--Butterfly:#b74c09;--Dense:#0d7a49}
body{background:var(--paper);color:var(--ink);margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:1190px;margin:auto;padding:28px 22px 45px}
h1,h2,h3,p{margin:0}
h1,h2,h3{letter-spacing:-.025em;line-height:1.2}
h1{font-size:clamp(29px,4.4vw,47px);margin:9px 0}
h2{font-size:clamp(23px,2.6vw,29px);margin:5px 0 10px}
h3{font-size:18px;margin-bottom:9px}
a{color:var(--teal);text-underline-offset:3px}
header p,p.note{max-width:96ch}
.kicker{color:var(--teal);font:650 12px/1.6 ui-monospace,monospace;text-transform:uppercase;letter-spacing:.07em}
small,.note{color:var(--sub);font-size:14px}
.line,.row,.options,nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.line,nav{justify-content:space-between}
.options{gap:4px}
nav,section{border:1px solid var(--rule);border-radius:13px;background:white;margin-top:16px}
nav{padding:10px 16px;position:sticky;top:3px;z-index:3;box-shadow:0 5px 16px #192d3d0a}
section{padding:clamp(15px,2.4vw,27px);scroll-margin-top:76px}
button,select{font:600 14px system-ui,sans-serif;color:var(--ink);border:1px solid #afc1c7;
 background:white;padding:8px 12px;border-radius:8px;cursor:pointer}
button[aria-pressed=true]{color:white;background:var(--ink);border-color:var(--ink)}
summary{font-weight:600;cursor:pointer}
:focus-visible{outline:3px solid var(--Butterfly);outline-offset:2px}
.plots,.stories{display:grid;grid-template-columns:1fr 1fr;gap:22px;margin:18px 0 12px}
.plots>div,.stories>article{min-width:0}
.plot{display:block;width:100%;height:270px;touch-action:pan-y}
.plot text{fill:var(--sub);font:12px system-ui,sans-serif;font-variant-numeric:tabular-nums}
.plot .hover text{fill:var(--ink);font-weight:600}
.key{display:inline-flex;align-items:center;gap:6px;color:var(--arm);font-weight:650}
.key svg{width:14px;height:14px}
.overflow{width:100%;overflow-x:auto;margin:10px 0 14px}
table{font-size:14px;border-collapse:collapse;width:100%;text-align:right;
 font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{padding:9px 10px;border-bottom:1px solid var(--rule)}
th{font-weight:620}
thead th{color:var(--sub);font-size:13px}
th:first-child{text-align:left;position:sticky;left:0;background:white;padding-left:0}
td:last-child,th:last-child{padding-right:0}
.flag{display:inline-block;font-size:13px;line-height:1.5;font-weight:650;border-radius:5px;padding:2px 8px}
.pass{background:#e0f4ec;color:#076255}
.fail{background:#fbe9e1;color:#983f1b}
.inconclusive{background:#fff2cf;color:#865610}
.stories{grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
article{border:1px solid var(--rule);border-top:3px solid var(--arm);border-radius:8px;padding:14px}
.story,.prompt{font:18px/1.55 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere}
.prompt{margin-top:13px;background:#edf4f3;border-radius:7px;padding:9px 14px}
details{margin-top:14px}
details p{margin-top:.6em}
details code{overflow-wrap:anywhere;font-size:13px}
@media(max-width:950px){
 .plots,.stories{grid-template-columns:1fr}
 .plot{height:255px}
}
@media(max-width:800px){
 table.responsive{display:block;white-space:normal}
 .responsive thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}
 .responsive tbody{display:block}
 .responsive tr{display:grid;grid-template-columns:repeat(3,1fr);gap:5px 8px;
  border-bottom:1px solid var(--rule);padding:11px 0}
 .responsive th,.responsive td{padding:0;border:0;text-align:left;font-size:14px}
 .responsive th:first-child{grid-column:1/-1;position:static}
 .responsive td::before{display:block;content:attr(data-label);color:var(--sub);font-size:12px}
}
@media(max-width:740px){
 main{padding:18px 10px}
 nav{padding:8px;gap:6px}
 nav .row{width:100%;justify-content:space-between;gap:6px;font-size:14px}
 button,select{font-size:13px;padding:8px 9px}
 section{scroll-margin-top:119px}
 th,td{padding:8px 7px}
 th:first-child{box-shadow:2px 0 4px #ffffff99}
}
@media(max-width:410px){
 .responsive tr{grid-template-columns:repeat(2,1fr)}
}
</style>
<main>
<header>
 <div class="line"><span class="kicker">F173 · TinyStories · Full causal attention</span>
 <small><a href="#learning">Training</a> &nbsp; <a href="#report">Final scores</a> &nbsp; <a href="#stories">Stories</a></small></div>
 <h1>What can each model learn in the same time?</h1>
 <p>Dense set the budget with 20,000 updates on an RTX 4090. Cycle and Butterfly start fresh
 on the same byte stream and use their faster updates to read more of it.</p>
</header>
<nav aria-label="Comparison settings">
 <div class="row"><strong>Budget</strong><div id="budget" class="options">
  <button value="clock" aria-pressed="true">Equal time</button>
  <button value="prior" aria-pressed="false">Original 20k</button></div></div>
 <div class="row"><strong>Seed</strong><div id="seed" class="options">
  <button aria-pressed="true" value="1461">1461</button><button aria-pressed="false" value="1462">1462</button></div></div>
</nav>
<section id="learning">
 <div class="line">
  <div><div class="kicker" id="chartLabel"></div><h2>Prediction error over training time</h2></div>
  <label class="row"><small>View</small><select id="view">
   <option value="detail">Detail</option><option value="full">Full range</option>
   <option id="late" value="late">From 500 s</option>
  </select></label>
 </div>
 <div class="line"><div id="legend" class="row"></div><small>Validation · 131,072 bytes · Lower is better</small></div>
 <div class="plots">
  <div><h3>Incorrect next-byte predictions</h3><svg class="plot" id="error" role="img"></svg></div>
  <div><h3>Loss in bits per byte</h3><svg class="plot" id="loss" role="img"></svg></div>
 </div>
 <div class="overflow"><table class="responsive">
  <thead><tr><th>Model</th><th>Updates</th><th>Bytes seen</th><th>First error ≤25%</th>
  <th>Train time</th><th>Final error</th><th>Final bits/byte</th></tr></thead>
  <tbody id="validation"></tbody>
 </table></div>
 <p class="note" id="explain"></p>
 <details><summary>All validation readings</summary>
  <div class="overflow"><table>
   <thead><tr><th>Model</th><th>Seconds</th><th>Updates</th><th>Error</th><th>Bits/byte</th></tr></thead>
   <tbody id="readings"></tbody>
  </table></div>
 </details>
</section>
<section id="report">
 <div class="kicker">Final report · 1,048,576 separate bytes</div>
 <h2>How much of the gap to Dense remains?</h2>
 <p>The test allows up to 0.05 extra bits per byte on <strong>each</strong> seed.
 Positive gaps mean higher loss than Dense. A split result is inconclusive.</p>
 <div class="overflow"><table class="responsive">
  <thead><tr><th>Equal time</th><th>Gap on 1461</th><th>Gap on 1462</th><th>Both seeds</th></tr></thead>
  <tbody id="decision"></tbody>
 </table></div>
 <h3 id="finalLabel"></h3>
 <div class="overflow"><table class="responsive">
  <thead><tr><th>Model</th><th>20k bits/byte</th><th>Equal time bits/byte</th><th>Change</th>
   <th>20k error</th><th>Equal time error</th></tr></thead>
  <tbody id="scores"></tbody>
 </table></div>
 <p class="note">The table compares final checkpoints on a different split from the training curves.
 A negative change means lower loss with the longer schedule. Dense uses the same archived run
 for both budgets. Two seeds give limited evidence about other starts.</p>
</section>
<section id="stories">
 <div class="kicker" id="sampleLabel"></div>
 <h2>One prompt, three continuations</h2>
 <label class="row"><strong>Prompt</strong><select id="prompt">
  <option>The frog</option><option>The red kite</option><option>The spoon</option><option>The foxes</option>
 </select></label>
 <p class="prompt" id="prefix"></p>
 <div class="stories" id="continuations"></div>
 <p class="note">Each model receives the same 64 bytes and samples 192 more at temperature 0.8.
 The random draws match across models for each prompt. These unedited continuations can end mid-word.
 Four short prompts cannot establish story quality.</p>
 <details>
  <summary>Method and source records</summary>
  <p>Four layers at width 2,048 use full causal attention over 512 bytes.
 Dense mixes all channels directly. Butterfly changes partners inside each projection.
 Cycle changes partners between projections. Each update predicts 2,048 bytes.</p>
  <p>F166 stopped every model at 20,000 updates. In F173 the new runs use the same
 first 20,000 batches and continue without replacement. The learning rate tapers
 over the final 30% of the time budget. Extra examples and a longer schedule both change.
 Historical GPU timing can drift.</p>
  <p>Training time excludes evaluation, setup and storage. The validation table reports
 the first measured error at or below 25%. Crossings can occur between measurements.
 The report uses exact paired losses before rounding. Source files below are identified by SHA-256.</p>
  <div id="hashes"></div>
 </details>
</section>
</main>
<script type="application/json" id="records">RECORDS_HERE</script>
<script>
'use strict';
const el=id=>document.getElementById(id);
const data=JSON.parse(el('records').textContent);
const arms=['Cycle','Butterfly','Dense'];
const fmt=x=>x.toLocaleString('en-US');
const pct=p=>p?((1-p.accuracy)*100).toFixed(2)+'%':'—';
const bits=p=>p?p.bpb.toFixed(5):'—';
const sec=t=>t==null?'—':t.toFixed(2)+' s';
const signed=x=>x==null?'—':(x>0?'+':'')+x.toFixed(5);
let seed='1461',budget='clock';
const fit=(arm,which=budget)=>data[which][arm+'-'+seed];
const measured=()=>arms.flatMap(arm=>(fit(arm)?.history||[]).map(p=>({arm,...p})));
function add(parent,tag,content,cls){
 const n=document.createElement(tag);
 if(cls)n.className=cls;
 if(content!==undefined)n.textContent=content;
 parent.append(n);
 return n;
}
function svg(parent,tag,attrs={},value){
 const n=document.createElementNS('http://www.w3.org/2000/svg',tag);
 for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
 if(value!=null)n.textContent=value;
 parent.append(n);
 return n;
}
function marker(parent,arm,x,y,r,fill){
 const color='var(--'+arm+')';
 const attrs={stroke:color,'stroke-width':1.6,fill:fill?color:'white'};
 if(arm==='Cycle')svg(parent,'circle',{...attrs,cx:x,cy:y,r});
 if(arm==='Dense')svg(parent,'rect',{...attrs,x:x-r,y:y-r,width:r*2,height:r*2});
 if(arm==='Butterfly'){
  const d=r*1.24;
  svg(parent,'path',{...attrs,d:'M'+x+','+(y-d)+'l'+d+','+d+'l-'+d+','+d+'l-'+d+',-'+d+'Z'});
 }
}
function key(parent,arm){
 const s=add(parent,'span',undefined,'key');
 s.style.setProperty('--arm','var(--'+arm+')');
 marker(svg(s,'svg',{viewBox:'0 0 14 14','aria-hidden':true}),arm,7,7,4,true);
 s.append(arm);
}
function row(id,arm,...cells){
 const tr=el(id).insertRow(), head=add(tr,'th');
 head.scope='row';
 key(head,arm);
 for(const v of cells)tr.insertCell().textContent=v;
 return tr;
}
function tables(){
 for(const id of ['validation','scores','decision','readings'])el(id).replaceChildren();
 for(const arm of arms){
  const f=fit(arm),old=fit(arm,'prior').report,now=fit(arm,'clock')?.report;
  const last=f?.status==='complete'?f.history.at(-1):null;
  const crossing=f?.history.find(p=>p.accuracy>=.75);
  row('validation',arm,f?fmt(f.step):'—',f?fmt(f.targets):'—',sec(crossing?.seconds),
      sec(f?.seconds),last?pct(last):f?.status||'missing',bits(last));
  row('scores',arm,bits(old),bits(now),now?signed(now.bpb-old.bpb):'—',pct(old),pct(now));
 }
 for(const arm of arms.slice(0,2)){
  const {gaps,verdict}=data.decisions[arm];
  const cell=row('decision',arm,...gaps.map(signed)).insertCell();
  add(cell,'span',verdict,'flag '+verdict);
 }
 for(const p of measured().sort((a,b)=>a.seconds-b.seconds)){
  row('readings',p.arm,sec(p.seconds),fmt(p.step),pct(p),bits(p));
 }
 for(const table of document.querySelectorAll('table.responsive')){
  const headers=table.tHead.rows[0].cells;
  for(const cell of table.querySelectorAll('td'))cell.dataset.label=headers[cell.cellIndex].textContent;
 }
 el('finalLabel').textContent='Final scores for seed '+seed;
}

function chart(id){
 const canvas=el(id),error=id==='error',view=el('view').value;
 const value=p=>error?100*(1-p.accuracy):p.bpb;
 const w=Math.floor(canvas.getBoundingClientRect().width),h=canvas.clientHeight;
 if(!w||!h)return;
 const points=measured(),full=view==='full',late=view==='late';
 const right=Math.max(750,...points.map(p=>Math.ceil(p.seconds/50)*50));
 const left=late?500:0;
 const x0=43,x1=w-15,y0=12,y1=h-47;
 const x=t=>x0+(t-left)*(x1-x0)/(right-left);
 let lo=0,hi=error?100:10;
 if(!full){lo=error?15:.65;hi=error?35:1.65}
 if(late){
  const values=points.filter(p=>p.seconds>=left).map(value);
  const unit=error ? .5 : .02;
  lo=Math.max(0,(Math.floor(Math.min(...values)/unit)-1)*unit);
  hi=lo+4*unit*Math.ceil(((Math.max(...values)-lo)/unit+1)/4);
 }
 if(full)hi=Math.max(hi,Math.ceil(Math.max(...points.map(value))/5)*5);
 const y=v=>y1-(v-lo)*(y1-y0)/(hi-lo);
 canvas.replaceChildren();
 canvas.setAttribute('viewBox','0 0 '+w+' '+h);
 canvas.setAttribute('aria-label',(error?'Incorrect next-byte predictions':'Bits per byte')+
  ' against elapsed training seconds. The table below lists each measurement.');
 const count=w<400?(late?2:3):5;
 for(let i=0;i<=count;i++){
  const tick=left+i*(right-left)/count;
  svg(canvas,'text',{x:x(tick),y:y1+18,'text-anchor':'middle'},String(Math.round(tick)));
 }
 svg(canvas,'text',{x:(x0+x1)/2,y:h-5,'text-anchor':'middle'},'Training time (seconds)');
 const intervals=late?4:full?5:error?4:5;
 for(let i=0;i<=intervals;i++){
  const v=lo+i*(hi-lo)/intervals;
  svg(canvas,'path',{d:'M'+x0+','+y(v)+'H'+x1,stroke:'var(--rule)'});
  const label=error?v.toFixed(late?1:0)+'%':v.toFixed(full?0:2);
  svg(canvas,'text',{x:x0-6,y:y(v)+4,'text-anchor':'end'},label);
 }
 const clip='draw-'+id;
 svg(svg(svg(canvas,'defs'),'clipPath',{id:clip}),'rect',
    {x:x0-4,y:y0-4,width:x1-x0+10,height:y1-y0+8});
 const paths=svg(canvas,'g',{'clip-path':'url(#'+clip+')'});
 for(const arm of arms){
  const fitPoints=fit(arm)?.history||[];
  const coords=fitPoints.map(p=>x(p.seconds)+','+y(value(p))).join(' ');
  svg(paths,'polyline',{points:coords,stroke:'var(--'+arm+')','stroke-width':2.3,
   fill:'none','stroke-linejoin':'round'});
 }
 const visible=points.filter(p=>p.seconds>=left&&value(p)>=lo&&value(p)<=hi);
 for(const p of visible){
  const f=fit(p.arm),last=p.step===f.step&&f.status==='complete';
  marker(paths,p.arm,x(p.seconds),y(value(p)),last?4:2.45,last);
 }
 const tip=svg(canvas,'g',{class:'hover','pointer-events':'none'});
 canvas.onpointermove=canvas.onpointerdown=e=>{
  const bounds=canvas.getBoundingClientRect(),px=e.clientX-bounds.left,py=e.clientY-bounds.top;
  const distance=p=>Math.hypot(x(p.seconds)-px,y(value(p))-py);
  tip.replaceChildren();
  if(!visible.length)return;
  const p=visible.reduce((a,b)=>distance(a)<=distance(b)?a:b);
  if(distance(p)>35)return;
  const cx=x(p.seconds),cy=y(value(p)),width=192;
  const tx=Math.max(1,Math.min(w-width-1,cx-width/2)),ty=cy>78?cy-70:cy+12;
  marker(tip,p.arm,cx,cy,5,true);
  svg(tip,'rect',{x:tx,y:ty,width,height:57,rx:6,fill:'white',stroke:'var(--'+p.arm+')'});
  svg(tip,'text',{x:tx+11,y:ty+21},p.arm+' · '+(error?pct(p):bits(p)+' bits/byte'));
  svg(tip,'text',{x:tx+11,y:ty+41},sec(p.seconds)+' · '+fmt(p.step)+' updates');
 };
 canvas.onpointerleave=()=>tip.replaceChildren();
}
function plots(){
 for(const id of ['error','loss'])chart(id);
}
function sample(){
 const index=el('prompt').selectedIndex;
 el('prefix').textContent=data.prompts[index];
 el('continuations').replaceChildren();
 for(const arm of arms){
  const card=add(el('continuations'),'article');
  card.style.setProperty('--arm','var(--'+arm+')');
  key(add(card,'h3'),arm);
  const f=fit(arm);
  add(card,'p',f?.samples?.[index]??'No completed checkpoint.', 'story');
 }
}
function refresh(){
 const clock=budget==='clock';
 el('late').disabled=!clock;
 if(!clock&&el('view').value==='late')el('view').value='detail';
 const title=(clock?'F173 · Equal time':'F166 · Original 20k')+' · Seed '+seed;
 el('chartLabel').textContent=title+' · Width 2,048 · RTX 4090';
 el('sampleLabel').textContent=title;
 el('explain').textContent=(clock?
    'The time limit is Dense’s '+sec(fit('Dense').seconds)+'. Cycle and Butterfly use a longer learning-rate schedule. ':
    'All three original models trained for 20,000 updates. Their finish times differ. ')+
    'Markers show actual validation readings. Connecting lines only guide the eye.';
 tables();
 plots();
 sample();
}
for(const arm of arms)key(el('legend'),arm);
for(const id of ['budget','seed']){
 const buttons=el(id).querySelectorAll('button');
 for(const b of buttons)b.onclick=()=>{
  if(id==='budget')budget=b.value;else seed=b.value;
  for(const peer of buttons)peer.setAttribute('aria-pressed',String(peer===b));
  refresh();
 };
}
for(const [file,hash] of Object.entries(data.hashes)){
 const p=add(el('hashes'),'p');
 add(p,'strong',file+' ');
 add(p,'code',hash);
}
el('view').onchange=plots;
el('prompt').onchange=sample;
refresh();
new ResizeObserver(plots).observe(el('error'));
</script></html>"""


# Optional desktop figures reuse the offline HTML, including the plotted observations.
CAPTURE = r"""
const {chromium}=require(require.resolve('playwright',{paths:[process.cwd(),process.env.HOME]}));
const {pathToFileURL}=require('node:url'), path=require('node:path');
(async()=>{
 const browser=await chromium.launch();
 const input=process.argv[1],errors=[];
 try{
  const page=await browser.newPage({offline:true,viewport:{width:1300,height:1100},deviceScaleFactor:2});
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await page.goto(pathToFileURL(input).href);
  await page.addStyleTag({content:
   '#learning label,#learning details{display:none} #learning{border:0;border-radius:0} .plot{height:345px}'});
  for(const seed of [1461,1462]){
   await page.locator('#seed button[value="'+seed+'"]').click();
   await page.waitForFunction(()=>document.querySelector('#error').viewBox.baseVal.height===345,
                              null,{timeout:4000});
   if(await page.locator('polyline').count()!==6||errors.length)throw Error('Bad curves '+errors);
   await page.locator('#learning').screenshot({path:path.join(path.dirname(input),'training-'+seed+'.png')});
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('--png', action='store_true', help='Also export each start via Node and Playwright')
    args = parser.parse_args()
    page = render(args.out, args.prior)
    if args.png:
        subprocess.run(['node', '-e', CAPTURE, str(page.resolve())], check=True, timeout=60)
