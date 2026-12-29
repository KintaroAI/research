"""Offline explorer for progressive attention reads on a saved causal row."""

import json


def render(data):
    """Embed JSON from the budget study. All text in the inspected row is untrusted."""
    payload = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':'))
    return _PAGE.replace('__REPLAY__', payload.replace('<', r'\u003c'))


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>How much history should we open? · TinyStories</title>
<style>
:root{--paper:#f5f6f3;--ink:#142e38;--muted:#53696f;--rule:#d6e1dd;--green:#00735d;--blue:#315fa3;--fire:#b5491e;--fog:#eaf5ef}
*{box-sizing:border-box}
body{color:var(--ink);margin:0;background:var(--paper);font:16px/1.44 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1210px,94%);margin:32px auto}
h1,h2,h3,p{margin:0}
h1{font:clamp(32px,4.1vw,53px)/1.1 Georgia,serif;letter-spacing:-.035em;margin:8px 0 12px}
h2{font-size:20px;letter-spacing:-.03em;font-weight:680}
h3{font-size:15px}
header p{max-width:880px}
p,small{color:var(--muted)}
.spread,.line{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.spread{justify-content:space-between}
.line{gap:6px 16px}
.kicker{letter-spacing:.1em;font-size:12px;font-weight:700;text-transform:uppercase;color:var(--green)}
section,aside{margin-top:18px;padding:21px 23px;border:1px solid var(--rule);border-radius:15px;background:white;min-width:0}
button,select{font:inherit;font-size:14px;color:var(--ink);background:white;border:1px solid #c5d5d1;cursor:pointer;border-radius:7px;padding:7px 10px}
button:disabled{opacity:.45;cursor:default}
button:enabled:hover,select:hover{background:#f3faf6;border-color:var(--green)}
:focus-visible{outline:3px solid #d97418;outline-offset:3px}
button[aria-pressed=true]{background:var(--green);color:white;border-color:var(--green);box-shadow:0 2px 0 #004d40}
#budgets{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:6px;margin:13px 0 17px}
#budgets button{font-weight:650;padding:8px 2px;font-size:16px}
.stats{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}
.stats b,.cell b{display:block;letter-spacing:-.03em;font-size:clamp(19px,2vw,25px);font-weight:620}
.stats>div{border-left:2px solid var(--rule);padding-left:13px;line-height:1.3}
.stats>div:first-child{border-color:var(--green)}
.stats>div:last-child{border-color:var(--fire)}
#work{margin-top:12px}
#open{font-size:13px;white-space:nowrap}
#tip{margin-top:10px}
small,.note,.legend,footer{font-size:13px}
.note,footer{color:var(--muted)}
.layout{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(375px,1fr);gap:16px}
#scope{font-size:13px;color:var(--muted);font-weight:500}
.legend{margin:10px 0;color:var(--muted)}
.legend b{display:inline-block;margin-right:5px;background:currentColor;border-radius:2px;width:11px;height:11px}
.summarized b{background:#d4dedb}
.exact b{background:var(--green)}
.local b{background:#273c48}
.full{color:var(--blue)}
.search{color:var(--green)}
.diff{color:var(--fire)}
canvas{display:block;width:100%;touch-action:pan-y;cursor:crosshair}
#window{height:254px}
#detail{height:111px}
#excerpt{background:#f4f6f5;white-space:pre-wrap;overflow-wrap:anywhere;padding:11px 13px;border-radius:8px;margin:10px 0;font:14px/1.44 ui-monospace,monospace}
mark{background:#cceadf;color:#123931}
#letter{background:#ffe28c;box-shadow:0 0 0 1px #bb7712}
#status{font-weight:600;font-size:13px;background:var(--fog);padding:4px 8px;border-radius:6px}
#leafLabel,#byteLabel{font-size:14px;color:var(--muted);font-weight:550;margin-top:5px}
.cell{display:flex;justify-content:space-between;gap:7px;text-align:left;margin-top:6px}
.cell b{font-size:17px}
#jump{display:flex;gap:7px;flex-wrap:wrap;margin:12px 0}
#jump button{font-size:13px;padding:6px 10px}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px;margin:16px 0 8px}
.charts canvas{height:213px}
.charts p{font-size:14px;margin:6px 0}
.charts p b{white-space:nowrap}
details{border-top:1px solid var(--rule);padding-top:11px;margin-top:16px}
summary{font-size:14px;cursor:pointer}
.scroll{overflow:auto}
table{border-collapse:collapse;text-align:right;font-size:13px;width:100%;margin:12px 0}
caption{text-align:left;margin-bottom:8px;font-weight:600}
th,td{padding:6px 9px;border-bottom:1px solid var(--rule)}
th{font-size:12px;color:var(--muted)}
th:first-child,td:first-child{text-align:left}
tr.active{background:var(--fog)}
footer{padding:16px 3px}
@media(max-width:955px){
 .layout{display:block}
 #detail{height:131px}
 .cell{justify-content:flex-start;gap:32px}
 .stats>div{padding-left:8px}
}
@media(max-width:740px){
 main{margin:18px auto}header p{font-size:15px}
 section,aside{padding:16px;margin-top:13px}
 .charts{grid-template-columns:1fr;gap:14px}
 .stats{grid-template-columns:repeat(3,1fr);gap:12px 6px}
 .stats>div{padding-left:6px}
 .stats small,.cell small{font-size:12px}
 #budgets{grid-template-columns:repeat(5,minmax(0,1fr))}
 .cell{justify-content:space-between;gap:4px}
 .cell b{font-size:15px}
 .legend{gap:5px 11px}
 #jump button{font-size:13px;padding:7px}
 h2{font-size:18px}
}
@media(max-width:365px){
 section,aside{padding:12px}
 .cell b{font-size:13px}
 .stats small{font-size:11px}
}
</style>
</head>
<body>
<main>
<header>
<div class="kicker">TinyStories &nbsp; / &nbsp; Attention replay</div>
<h1>How much history should we open?</h1>
<p>This query looks back over 8,192 bytes. Search opens selected 32-byte blocks, called leaves, and reads each byte inside. A summary represents many other bytes with one average key and value, weighted by the group size.</p>
</header>
<section aria-labelledby="budgetTitle">
<div class="spread"><h2 id="budgetTitle">Budget for exact leaves</h2><div id="scope"></div></div>
<div id="budgets" role="group" aria-label="Number of remote leaves to read exactly"></div>
<div class="stats" aria-live="polite">
<div><small>Exact old bytes</small><b id="exact"></b></div>
<div><small>Summaries</small><b id="cells"></b></div>
<div><small>Index probes</small><b id="probes"></b></div>
<div><small>Output error</small><b id="rms"></b></div>
<div><small>Row distance</small><b id="tv"></b></div>
</div>
<p class="note" id="work"></p>
</section>
<div class="layout">
<section aria-labelledby="mapsTitle">
<div class="spread"><h2 id="mapsTitle">One attention row</h2><small id="query"></small></div>
<div class="line legend">
<span class="exact"><b></b>Opened</span><span class="summarized"><b></b>Summarized</span><span class="local"><b></b>Always local</span>
</div>
<canvas id="window" role="slider" tabindex="0" aria-label="Inspect a 32-byte block" aria-valuemin="0"></canvas>
<div id="jump">
<button id="new">Next opening</button>
<button id="peak">Top old block</button>
<button id="gap">Largest gap</button>
<button id="last">Current byte</button>
</div>
<p class="note">Select a column to inspect its 32 bytes. The first two tracks show total attention per block. The gap shows each block’s contribution to row distance. Bar heights use one square-root scale to reveal small weights.</p>
</section>
<aside aria-labelledby="blockTitle">
<div class="spread"><h2 id="blockTitle">Selected block</h2><span id="status"></span></div>
<div class="spread" style="margin-top:8px"><div id="leafLabel"></div>
<div><button id="prev" aria-label="Previous block">←</button> <button id="next" aria-label="Next block">→</button></div></div>
<div id="excerpt"><span id="before"></span><mark><span id="left"></span><mark id="letter"></mark><span id="right"></span></mark><span id="after"></span></div>
<div class="line legend"><span class="full">● Full attention</span><span class="search"><b></b>Search</span></div>
<canvas id="detail" role="slider" tabindex="0" aria-label="Inspect one byte in the block" aria-valuemin="0" aria-valuemax="31"></canvas>
<div class="spread"><div id="byteLabel"></div><button id="open"></button></div>
<div class="cell">
<div><small>Full weight</small><b class="full" id="original"></b></div>
<div><small>Search weight</small><b class="search" id="estimate"></b></div>
<div><small>Absolute gap</small><b class="diff" id="delta"></b></div>
</div>
<p class="note" id="tip">An exact key can still get a different weight. Every weight depends on the total over all visible keys and summaries.</p>
</aside>
</div>
<section aria-labelledby="chartTitle">
<div class="spread"><h2 id="chartTitle">Across all layers and heads</h2>
<select id="metric" aria-label="Metric to show">
<option value="rrmse">Relative output error</option>
<option value="tv">Row distance</option>
<option value="reads">Remote entries read</option>
</select>
</div>
<p class="note" style="margin-top:7px">Each model contributes multiple queries from one 8,192-byte passage. Search follows the query. Recent opens the newest remote leaves. Select a point to change the budget above.</p>
<div id="charts" class="charts"></div>
<p class="note" id="meaning"></p>
<details><summary>Read the numbers for every budget</summary><div class="scroll" id="values"></div></details>
</section>
<footer>These are saved queries from full attention. Replaying them measures the fidelity of one read. It cannot establish the model’s reasoning accuracy, generation quality or speed.</footer>
</main>
<script id="data" type="application/json">__REPLAY__</script>
<script>
'use strict';
const by = id => document.getElementById(id);
const {budgets,series,example:e} = JSON.parse(by('data').textContent);
const leafSize=32, remote=e.cut/leafSize, count=e.full.length/leafSize;
const colors={ink:'#142e38',muted:'#53696f',green:'#00735d',blue:'#315fa3',orange:'#b5491e',
              dark:'#273c48',gray:'#d4dedb',line:'#dfe7e3'};
const sum = a => a.reduce((s,x)=>s+x,0);
const maxIndex = a => a.indexOf(Math.max(...a));
const commas = x => x.toLocaleString('en-US');
const pct = x => x===0?'0%':x<.000001?'<0.0001%':(x*100).toFixed(x<.01?4:2)+'%';
const char = c => c===' '?'·':c==='\n'?'↵':c==='\t'?'⇥':c==='\r'?'↲':c;
const blocks = a => Array.from({length:count},(_,i)=>sum(a.slice(i*leafSize,(i+1)*leafSize)));
const full=blocks(e.full);
const rows=e.steps.map(s=>({mass:blocks(s.p),gap:blocks(s.p.map((p,i)=>.5*Math.abs(e.full[i]-p))),exact:new Set(s.opened)}));
const ceiling=Math.max(...full,...rows.flatMap(r=>r.mass));
const peak=maxIndex(full.slice(0,remote));
let budget=Math.max(0,budgets.indexOf(4)), block=peak, which=0;
const choices=budgets.map((b,i)=>{
  const button=document.createElement('button');
  button.type='button';
  button.textContent=b;
  button.setAttribute('aria-label',b+(b===1?' exact remote leaf':' exact remote leaves'));
  button.onclick=()=>selectBudget(i);
  by('budgets').append(button);
  return button;
});
by('scope').textContent='Start '+e.seed+' · Layer '+e.layer+' · Head '+e.head;
by('query').textContent='Query at byte '+commas(e.full.length-1);
by('window').setAttribute('aria-valuemax',count-1);

function canvas(id) {
  const c=by(id), w=c.clientWidth, h=c.clientHeight, ctx=c.getContext('2d');
  const scale=Math.max(2,window.devicePixelRatio||1);
  c.width=Math.round(scale*w);
  c.height=Math.round(scale*h);
  ctx.scale(c.width/w,c.height/h);
  ctx.font='12px system-ui';
  return {ctx,w,h};
}
function slider(id,n,draw) {
  const el=by(id);
  const set=(i)=>draw(Math.max(0,Math.min(n-1,i)));
  el.onpointerdown=ev=>{
    const x=ev.clientX-el.getBoundingClientRect().left;
    set(Math.floor(x*n/el.clientWidth));
  };
  el.onkeydown=ev=>{
    const current=Number(el.getAttribute('aria-valuenow'));
    const move={ArrowRight:current+1,ArrowLeft:current-1,Home:0,End:n-1};
    if(ev.key in move) {ev.preventDefault();set(move[ev.key])}
  };
}
function profile(){
  const {ctx,w}=canvas('window'), dx=w/count, r=rows[budget];
  for(let i=0;i<count;i++){
    ctx.fillStyle=i>=remote?colors.dark:r.exact.has(i)?colors.green:colors.gray;
    ctx.fillRect(i*dx,0,dx+.1,13);
  }
  const tracks=[['Full attention',full,colors.blue],['Search',r.mass,colors.green],['Gap',r.gap,colors.orange]];
  tracks.forEach(([title,a,color],track)=>{
    const y=89+track*69;
    ctx.fillStyle=colors.line;
    ctx.fillRect(0,y,w,1);
    ctx.fillStyle=color;
    ctx.fillText(title,0,y-52);
    a.forEach((p,i)=>{
      const h=Math.sqrt(p/ceiling)*47;
      if(h>.00001)ctx.fillRect(i*dx,y-h,Math.max(.7,dx*.88),h);
    });
  });
  const x=(block+.5)*dx;
  ctx.fillStyle='rgba(237,155,19,.22)';
  ctx.fillRect(block*dx,0,dx,229);
  ctx.fillStyle='#aa5b0e';
  ctx.fillRect(x-.6,0,1.2,231);
  ctx.fillStyle=colors.muted;
  ctx.fillText('Byte 0',0,248);
  ctx.textAlign='center';
  ctx.fillText(commas(e.full.length/2),w/2,248);
  ctx.textAlign='right';
  ctx.fillText(commas(e.full.length-1),w,248);
  by('window').setAttribute('aria-valuenow',block);
  by('window').setAttribute('aria-valuetext','Block '+block+', '+by('status').textContent);
}

function detail(index) {
  which=index;
  const i=block*leafSize,j=i+leafSize,k=i+index,s=e.steps[budget],t=e.text;
  const {ctx,w,h}=canvas('detail'),dx=w/leafSize;
  const top=Math.max(...e.full.slice(i,j),...e.steps.flatMap(step=>step.p.slice(i,j)),1e-30);
  const y=p=>h-23-(h-32)*p/top;
  ctx.fillStyle='#fff1c9';
  ctx.fillRect(index*dx,0,dx,h);
  ctx.fillStyle=colors.line;
  ctx.fillRect(0,h-23,w,1);
  ctx.textAlign='center';
  ctx.font=(w<360?10:12)+'px monospace';
  for(let a=i;a<j;a++){
    const x=(a-i+.5)*dx;
    ctx.fillStyle=colors.green;
    ctx.fillRect(x-dx*.33,y(s.p[a]),dx*.66,h-23-y(s.p[a]));
    ctx.fillStyle=colors.blue;
    ctx.beginPath();ctx.arc(x,y(e.full[a]),Math.min(3,dx*.34),0,2*Math.PI);
    ctx.strokeStyle='white';ctx.lineWidth=1.6;ctx.stroke();ctx.fill();
    ctx.fillStyle=colors.ink;
    ctx.fillText(char(t[a]),x,h-6);
  }
  by('before').textContent=t.slice(Math.max(0,i-36),i);
  by('left').textContent=t.slice(i,k);
  by('letter').textContent=char(t[k]);
  by('right').textContent=t.slice(k+1,j);
  by('after').textContent=t.slice(j,j+36);
  by('original').textContent=pct(e.full[k]);
  by('estimate').textContent=pct(s.p[k]);
  by('delta').textContent=pct(Math.abs(s.p[k]-e.full[k]));
  by('byteLabel').textContent='Byte '+commas(k)+'  ·  '+JSON.stringify(t[k]);
  by('detail').setAttribute('aria-valuenow',index);
  by('detail').setAttribute('aria-valuetext',by('byteLabel').textContent);
}
function inspect(i,offset) {
  block=i;
  const a=i*leafSize;
  by('status').textContent=i>=remote?'Always local':rows[budget].exact.has(i)?'Opened':'Summarized';
  const unlock=rows.findIndex((row,k)=>k>budget&&row.exact.has(i));
  const control=by('open');
  control.disabled=unlock<0||rows[budget].exact.has(i);
  control.textContent=control.disabled?'Already exact':'Open at '+budgets[unlock]+(budgets[unlock]===1?' leaf':' leaves');
  control.onclick=()=>selectBudget(unlock);
  by('leafLabel').textContent='Bytes '+commas(a)+'–'+commas(a+leafSize-1);
  by('prev').disabled=i===0;
  by('next').disabled=i===count-1;
  profile();
  detail(offset??maxIndex(e.full.slice(a,a+leafSize)));
}
by('prev').onclick=()=>inspect(block-1);
by('next').onclick=()=>inspect(block+1);
by('last').onclick=()=>inspect(count-1,leafSize-1);
by('peak').onclick=()=>inspect(peak);
function newBlock(){
  if(budget+1===budgets.length)return -1;
  const incoming=e.steps[budget+1].opened.filter(i=>!rows[budget].exact.has(i));
  return incoming.length?incoming[maxIndex(incoming.map(i=>full[i]))]:-1;
}
by('new').onclick=()=>inspect(newBlock());
by('gap').onclick=()=>{
  const p=e.steps[budget].p, i=maxIndex(rows[budget].gap), a=i*leafSize;
  inspect(i,maxIndex(p.slice(a,a+leafSize).map((x,k)=>Math.abs(e.full[a+k]-x))));
};
slider('window',count,inspect);
slider('detail',leafSize,detail);

const models=[...new Set(series.map(x=>x.seed))];
const methods=['Search','Recent'];
const record=(seed,method)=>series.find(x=>x.seed===seed && x.method===method);
const help={
  rrmse:'Relative output error divides the norm of the difference in weighted value vectors by the full output norm. The curves combine all sampled reads by model before taking the ratio. Lower is better.',
  tv:'Row distance is total variation, half the sum of absolute differences between two sets of attention weights. Each model curve averages this distance over the sampled queries. Lower is better.',
  reads:'Each point counts the mean number of exact old bytes and summaries used in the output. Index probes and the 129–256 local bytes read automatically are separate costs.'
};
const format=(key,y)=>key==='reads'?commas(Math.round(y*10)/10):pct(y);
function child(parent,tag,text,cls) {
  const el=document.createElement(tag);
  if(text!==undefined)el.textContent=text;
  if(cls)el.className=cls;
  parent.append(el);
  return el;
}
function setupGraphs(){
  models.forEach((seed,j)=>{
    const box=child(by('charts'),'div');
    child(box,'h3','Model start '+seed);
    const c=child(box,'canvas');
    c.id='chart'+j;
    c.setAttribute('role','slider');
    c.tabIndex=0;
    c.setAttribute('aria-label','Budget for model start '+seed);
    c.setAttribute('aria-valuemin',0);
    c.setAttribute('aria-valuemax',budgets.length-1);
    child(box,'p').id='point'+j;
    slider(c.id,budgets.length,selectBudget);
    const table=child(by('values'),'table');
    child(table,'caption','Model start '+seed);
    const title=child(child(table,'thead'),'tr');
    ['Leaves','Method','Output error','Row distance','Mean remote entries'].forEach(t=>child(title,'th',t));
    const body=child(table,'tbody');
    budgets.forEach((b,i)=>methods.forEach(m=>{
      const r=record(seed,m), tr=child(body,'tr');
      tr.dataset.index=i;
      [b,m,pct(r.rrmse[i]),pct(r.tv[i]),format('reads',r.reads[i])].forEach(x=>child(tr,'td',x));
    }));
  });
}
function graphs(){
  const key=by('metric').value, max=Math.max(...series.flatMap(x=>x[key]));
  const top=key==='reads'?Math.ceil(max/400)*400:Math.max(.04,Math.ceil(max/.04)*.04);
  const axis=y=>key==='reads'?commas(y):Math.round(100*y)+'%';
  by('meaning').textContent=help[key];
  models.forEach((seed,j)=>{
    const c=by('chart'+j), {ctx,w,h}=canvas(c.id);
    const x=i=>44+i*(w-61)/(budgets.length-1), y=v=>h-29-(h-48)*v/top;
    const p=by('point'+j);
    p.replaceChildren();
    ctx.textAlign='right';
    for(let a=0;a<=4;a++) {
      const value=top*a/4, here=y(value);
      ctx.fillStyle=colors.line;
      ctx.fillRect(44,here,w-61,1);
      ctx.fillStyle=colors.muted;
      ctx.fillText(axis(value),37,here+4);
    }
    ctx.fillStyle='#eae1c1';
    ctx.fillRect(x(budget)-3,12,6,h-36);
    ctx.textAlign='center';
    budgets.forEach((b,i)=>{
      ctx.fillStyle=i===budget?colors.ink:colors.muted;
      ctx.fillText(String(b),x(i),h-7);
    });
    child(p,'span',budgets[budget]+(budgets[budget]===1?' leaf · ':' leaves · '));
    methods.forEach((m,k)=>{
      const color=k?colors.orange:colors.green, values=record(seed,m)[key];
      ctx.strokeStyle=color;
      ctx.lineWidth=2.25;
      ctx.setLineDash(k?[4,4]:[]);
      ctx.beginPath();
      values.forEach((v,i)=>ctx.lineTo(x(i),y(v)));
      ctx.stroke();
      ctx.setLineDash([]);
      values.forEach((v,i)=>{
        ctx.beginPath();ctx.arc(x(i),y(v),(budget===i?4.5:2.5)+k,0,2*Math.PI);
        if(!k){ctx.fillStyle=color;ctx.fill()}else{ctx.lineWidth=1.5;ctx.stroke()}
      });
      if(k)child(p,'span',' · ');
      child(p,'b',(k?'○ ':'● ')+m+' '+format(key,values[budget]),k?'diff':'search');
    });
    c.setAttribute('aria-valuenow',budget);
    c.setAttribute('aria-valuetext',p.textContent);
    c.onpointerdown=ev=>{
      const t=(ev.clientX-c.getBoundingClientRect().left-44)/(w-61);
      selectBudget(Math.min(budgets.length-1,Math.max(0,Math.round(t*(budgets.length-1)))));
    };
  });
}
function selectBudget(i){
  budget=i;
  const s=e.steps[i];
  choices.forEach((b,k)=>b.setAttribute('aria-pressed',String(k===i)));
  by('exact').textContent=commas(s.opened.length*leafSize);
  by('cells').textContent=commas(s.cells);
  by('probes').textContent=commas(s.probes);
  by('tv').textContent=pct(s.tv);
  by('rms').textContent=pct(s.rrmse);
  const local=e.full.length-e.cut, terms=s.opened.length*leafSize+s.cells+local;
  by('work').textContent='This read combines '+commas(terms)+' entries, including '+local+' local bytes that always stay exact. Index probes count the additional keys examined during search.';
  by('gap').disabled=s.tv<1e-11;
  by('new').disabled=newBlock()<0;
  document.querySelectorAll('#values tbody tr').forEach(tr=>tr.classList.toggle('active',+tr.dataset.index===i));
  inspect(block,which);
  graphs();
}
setupGraphs();
by('metric').onchange=graphs;
// Start on an unopened block so the first budget increase reveals its detail.
if(newBlock()>=0)block=newBlock();
which=maxIndex(e.full.slice(block*leafSize,(block+1)*leafSize));
selectBudget(budget);
window.addEventListener('resize',()=>selectBudget(budget));
</script>
</body>
</html>
"""
