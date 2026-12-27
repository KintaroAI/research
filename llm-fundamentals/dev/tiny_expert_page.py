"""Render a self-contained viewer for sequential language probes."""

import json


def write_page(out, summary):
    """Embed the measurements so a copied comparison.html also works offline."""
    payload = json.dumps(summary, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    (out / "comparison.html").write_text(PAGE.replace("__SUMMARY__", payload), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Language experts · KintaroAI</title>
<style>
:root {--ink:#14313b; --muted:#486066; --line:#d9e1de; --green:#006655; --pale:#eff6f2}
* {box-sizing:border-box}
body {margin:0; color:var(--ink); background:#f4f6f3; font:15px/1.52 system-ui,sans-serif; font-variant-numeric:tabular-nums}
main {max-width:1170px; padding:30px 24px 42px; margin:auto}
p {margin:7px 0; max-width:92ch}
h1,h2,h3 {line-height:1.15; letter-spacing:-.028em; margin:8px 0}
h1 {font-size:clamp(28px,4vw,42px); max-width:33ch}
h2 {font-size:clamp(21px,3vw,26px)}
h3 {font-size:18px}
small,.note {font-size:14px; color:var(--muted)}
.tag {font:600 12px/1.4 ui-monospace,monospace; color:var(--green); letter-spacing:.06em; text-transform:uppercase}
section {padding:21px 24px; border:1px solid var(--line); background:white; border-radius:16px; margin-top:18px}
.row,.legend {display:flex; align-items:center; flex-wrap:wrap; gap:10px}
.row {justify-content:space-between}
button,a,select {font:inherit; font-size:14px; font-weight:550; padding:7px 10px; min-height:36px; border:1px solid #bdceca; border-radius:8px; text-decoration:none; color:var(--ink); background:white; cursor:pointer}
button:hover,a:hover,select:hover {border-color:var(--green)}
button[aria-pressed=true] {border-color:var(--tone); background:var(--pale)}
:focus-visible {outline:3px solid #ae570d; outline-offset:3px}
table {width:100%; border-collapse:collapse; margin:13px 0}
th,td {text-align:right; padding:9px 8px; border-bottom:1px solid var(--line)}
th {color:var(--muted); font-size:13px; font-weight:600; background:#f5f8f6}
th:first-child,td:first-child {text-align:left; overflow-wrap:anywhere}
tr.active {background:var(--pale)}
.worse {color:#a34218}
.better {color:var(--green)}
.dot {display:inline-block; width:10px; height:10px; border-radius:100%; margin-right:7px; vertical-align:baseline; background:var(--tone)}
.legend {gap:6px; margin-top:12px}
.plots {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:26px; margin-top:18px}
svg {width:100%; display:block; font-size:13px; color:var(--muted)}
.metric {font:600 18px ui-monospace,monospace}
.slider {background:#f4f7f5; border-radius:9px; padding:9px 13px; margin:10px 0}
input {accent-color:var(--green)}
input[type=range] {display:block; width:100%; cursor:pointer; margin:8px 0}
#controls {display:flex; flex-wrap:wrap; gap:10px; align-items:center; font-size:14px}
#run {font-size:14px; overflow-wrap:anywhere; color:var(--muted)}
.explain {border-left:3px solid #bf650e; padding-left:12px; margin-top:10px}
footer {color:var(--muted); font-size:14px; margin-top:20px}
@media (max-width:825px) {
 .plots {grid-template-columns:1fr; gap:12px}
 svg {max-height:265px}
 section {padding:16px}
 main {padding:21px 14px}
 th,td {padding:8px 5px}
}
@media (max-width:645px) {
 main {padding:15px 10px}
 section {padding:14px 12px}
 .legend button {font-size:13px; padding:6px 8px}
 table,tbody {display:block}
 thead {position:absolute; width:1px; height:1px; clip-path:inset(50%); overflow:hidden}
 tr {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); padding:8px; border-top:1px solid var(--line); gap:4px 10px}
 td {text-align:left; border:none; padding:0; font-size:14px}
 td:first-child {grid-column:1/-1; font-weight:600}
 td:not(:first-child):before {content:attr(data-label); display:block; color:var(--muted); font-size:12px}
}
</style>
</head><body><main>
<header class="row"><span class="tag" id="tag"></span><a id="download" download="summary.json">Save data · JSON ↓</a></header>
<h1 id="title"></h1>
<p>Learn Shakespeare, then switch to TinyStories. Compare how well each model predicts the next byte in both collections. Smaller groups let the model choose a more specific combination of hidden units.</p>
<section>
<div class="tag">01 &nbsp; / &nbsp; Held-out text</div>
<h2>What did the models keep?</h2>
<p>Lower loss is better. Change is the increase in Shakespeare loss after training on stories. A positive number means the model got worse on Shakespeare.</p>
<div id="scores"></div>
<p class="note">All losses are in bits per byte. Groups × width describes the middle feedforward layer. A model trained only on stories has no Shakespeare retention score.</p>
<div id="warnings"></div>
</section>
<section>
<div class="row">
<h2>Follow the switch</h2>
<div id="controls"><label><input type="checkbox" id="full"> Full history</label>
<label id="newWrap"><input type="checkbox" id="new"> Include stories-only</label>
<select aria-label="Chart metric" id="metric"><option value="bpb">Bits per byte ↓</option><option value="acc">Byte accuracy ↑</option></select></div>
</div>
<p class="note">Pick a model to highlight its line. Move the slider to compare both tests at one checkpoint.</p>
<div class="legend" id="legend"></div>
<div class="plots">
<div><div class="row"><h3>Shakespeare</h3><span id="valueA" class="metric"></span></div><div id="plotA"></div></div>
<div><div class="row"><h3>TinyStories</h3><span id="valueB" class="metric"></span></div><div id="plotB"></div></div>
</div>
<div class="slider">
<label for="time" id="when"></label>
<input id="time" type="range" min="0" step="1" max="1">
<small>Checkpoints are spaced evenly. Numbers count updates within each phase. A gap means no measurement.</small>
</div>
<div id="run"></div>
</section>
<section id="routing">
<div class="tag">02 &nbsp; / &nbsp; Routing</div>
<h2>Which experts did the model use?</h2>
<p>Each pair shows Shakespeare first and TinyStories second at the last checkpoint of each run. High overlap means the two collections sent similar proportions of traffic to the same groups.</p>
<div id="shares"></div>
<p class="note">Used counts groups selected at least once. Effective gives the fraction that would carry the same traffic diversity if used equally. The busiest 1% rounds up to whole groups, so a bank of 20 groups counts its busiest one. Similar traffic alone cannot tell us what the experts learned.</p>
</section>
<section id="diagnostic">
<div class="tag">03 &nbsp; / &nbsp; Diagnostic</div>
<h2>Can earlier routes recover Shakespeare?</h2>
<p>Keep the final weights and replace the model’s choices with the group IDs it picked before the switch. Both losses below use the same subset of Shakespeare. This check requires saved choices.</p>
<div id="forced"></div>
<p class="note">A positive gain means forcing the old choices helped. Shared choices measures the fraction of earlier selections still present for the same bytes. The test changes selection alone and cannot restore earlier weights.</p>
</section>
<footer>One seed. These measurements describe next-byte prediction. They do not establish narrative quality or the speed of a sparse implementation. The full measurements are embedded in this page.</footer>
</main>
<script type="application/json" id="source">__SUMMARY__</script>
<script>
'use strict';
const el = id => document.getElementById(id);
const data = JSON.parse(el('source').textContent);
const colors = ['#345c96','#00765d','#bd5306','#7549a5','#73641b','#ad305a','#00819d','#535865'];
const fmt = (x,d=3) => Number.isFinite(x) ? x.toFixed(d) : '—';
const pct = x => Number.isFinite(x) ? fmt(100*x,1)+'%' : '—';
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const delta = (x, gain=false) => !Number.isFinite(x) ? '—' :
    '<b class="'+(Math.abs(x)<.0005?'':(x>0)===gain?'better':'worse')+'">'+(x>0?'+':'')+fmt(x)+'</b>';
const arms = data.arms.map((a,i) => {
    const before = a.records.filter(r=>r.phase==='A').at(-1);
    const final = a.records.at(-1);
    const fresh = a.records[0]?.phase==='B';
    const good = a.status==='complete' && final?.phase==='B';
    return {...a, i, before, final, fresh, good, tone:colors[i%colors.length]};
});
el('title').textContent = document.title = data.title;
el('tag').textContent = 'Language experts · '+data.suite+' · seed '+data.seed;
el('download').href = URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
function table(id,headers,items,values) {
    const body = items.map(a=>{
        const name = '<span class="dot" style="--tone:'+a.tone+'"></span>'+esc(a.name);
        const cells = [name,...values(a)].map((v,i)=>'<td data-label="'+headers[i]+'">'+v+'</td>');
        return '<tr data-arm="'+a.i+'">'+cells.join('')+'</tr>';
    });
    el(id).innerHTML = '<table><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+
        '</tr></thead><tbody>'+body.join('')+'</tbody></table>';
}
table('scores',['Model','Groups × width','Before · Shakespeare','After · Shakespeare','Change','After · Stories'],arms,a=>{
    const x = a.good && a.before && a.before.A.bpb<=3.5;
    return [
        a.group ? (a.bank/a.group).toLocaleString('en-US')+' × '+a.group : 'Dense · '+a.bank,
        fmt(a.before?.A.bpb),fmt(a.good && !a.fresh?a.final.A.bpb:null),
        x?delta(a.final.A.bpb-a.before.A.bpb):'—',fmt(a.good?a.final.B.bpb:null)
    ];
});
for(const a of arms) {
    if(!a.good || a.before?.A.bpb>3.5) {
        const p=document.createElement('p'); p.className='explain';
        p.textContent=a.name+' · '+(!a.good?a.status:'Initial Shakespeare loss exceeded 3.5 bits per byte. Retention is unscored.');
        el('warnings').appendChild(p);
    }
}
const routed = arms.filter(a=>a.final?.A.traffic && a.final?.B.traffic);
el('routing').hidden=!routed.length;
table('shares',['Model','Used','Effective','Busiest 1%','Overlap'],routed,a=>{
    const pair = key => pct(a.final.A.traffic[key])+' / '+pct(a.final.B.traffic[key]);
    return [pair('seen'),pair('effective'),pair('top_share'),pct(a.final.overlap)];
});
const checks = arms.filter(a=>a.forced);
el('diagnostic').hidden=!checks.length;
table('forced',['Model','Current loss','Old routes','Gain','Shared choices'],checks,a=>[
    fmt(a.forced.now_bpb),fmt(a.forced.old_routes_bpb),delta(a.forced.now_bpb-a.forced.old_routes_bpb,true),
    pct(a.forced.keep)
]);

// Anchor phase B at the last successful A checkpoint. The stories-only control begins here.
const phase = p => [...new Set(arms.flatMap(a=>a.records.filter(r=>r.phase===p).map(r=>r.step)))].sort((a,b)=>a-b);
const aSteps = phase('A'), bSteps = phase('B').filter(s=>s>0);
const time = el('time'), metric=el('metric'), full=el('full'), showFresh=el('new');
const axis = [...aSteps.map(s=>['A',s]),...bSteps.map(s=>['B',s])];
const sw = aSteps.length-1;
if(!aSteps.length) axis.unshift(['B',0]);
const pivot=Math.max(0,sw);
el('newWrap').hidden=!arms.some(a=>a.fresh) || sw<0;
showFresh.checked=sw<0;
for(const a of arms) {
    a.series=axis.map(([p,s],j)=>a.records.find(r=>a.fresh && j===pivot ?
        r.phase==='B' && r.step===0 : r.phase===p && r.step===s));
}
let focus=arms.find(a=>a.good && a.group) || arms.find(a=>a.good) || arms[0];
if(focus?.fresh) showFresh.checked=true;
if(!arms.some(a=>a.good)) full.checked=true;
time.max=axis.length-1; time.value=time.max;
function draw(domain,models) {
    const key=metric.value, isAcc=key==='acc', offset=+time.min;
    const values=models.flatMap(a=>a.series.slice(offset).map(r=>r?.[domain][key])).filter(Number.isFinite);
    const plot=el('plot'+domain), val=el('value'+domain);
    const selected=focus.series[+time.value]?.[domain][key];
    val.style.color=focus.tone; val.textContent=isAcc?pct(selected):fmt(selected);
    if(!values.length){ plot.textContent='No measurements in this range.'; return; }
    const lo=Math.min(...values), hi=Math.max(...values);
    const pad=Math.max(isAcc ? .003 : .01,(hi-lo)*.09);
    const low=Math.max(0,lo-pad), high=isAcc?Math.min(1,hi+pad):hi+pad;
    const x=j=>58+(j-offset)*388/Math.max(1,axis.length-1-offset);
    const y=v=>185-161*(v-low)/(high-low);
    const start=axis[offset][0]==='A' && offset<pivot;
    const label = domain==='A'?'Shakespeare':'TinyStories';
    let svg='<svg viewBox="0 0 468 223" role="img" aria-label="'+label+' by checkpoint">';
    for(let i=0;i<=4;i++){
        const n=low+(high-low)*i/4;
        svg+='<path d="M58 '+y(n)+' H446" stroke="#dbe4df"/><text fill="currentColor" text-anchor="end" x="50" y="'+(y(n)+4)+'">'+
           (isAcc?pct(n):fmt(n,2))+'</text>';
    }
    if(start) svg+='<rect x="58" y="24" width="'+(x(pivot)-58)+'" height="161" fill="#436484" opacity=".055"/>';
    svg+='<text x="58" y="14" fill="#486066">'+(start?'Shakespeare':'Switch')+'</text>';
    if(axis.length-1>pivot)svg+='<text x="446" y="14" text-anchor="end" fill="#486066">TinyStories</text>';
    svg+='<path d="M'+x(pivot)+' 24 V185" stroke="#839894" stroke-dasharray="3 3"/>';
    for(let j=offset;j<axis.length;j++){
        const text=j===pivot?'0':axis[j][1].toLocaleString('en-US');
        if(j===pivot || j===offset || j===axis.length-1 || axis.length-offset<=12 || j%2===0)
            svg+='<text x="'+x(j)+'" y="207" fill="currentColor" text-anchor="middle">'+text+'</text>';
    }
    svg+='<path d="M'+x(+time.value)+' 24 V185" stroke="'+focus.tone+'" opacity=".55"/>';
    for(const a of [...models].sort((a,b)=>(a===focus)-(b===focus))){
        let points='',path='',previous=false;
        for(let j=offset;j<axis.length;j++){
            const n=a.series[j]?.[domain][key];
            if(!Number.isFinite(n)){previous=false; continue;}
            path+=(previous?' L':' M')+x(j)+' '+y(n); previous=true;
            const r=j===+time.value ? (a===focus?5:3.5) : (a===focus?3:2);
            points+='<circle cx="'+x(j)+'" cy="'+y(n)+'" r="'+r+'" fill="'+a.tone+'" stroke="white" stroke-width=".9"><title>'+
                esc(a.name)+' · '+(isAcc?pct(n):fmt(n))+'</title></circle>';
        }
        svg+='<g opacity="'+(a===focus?'1':'.67')+'"><path d="'+path+'" fill="none" stroke="'+a.tone+'" stroke-width="'+
            (a===focus?3:1.75)+'" '+(a.fresh?'stroke-dasharray="5 4"':'')+'/>'+points+'</g>';
    }
    plot.innerHTML=svg+'</svg>';
}
function render(){
    const models=arms.filter(a=>showFresh.checked || !a.fresh);
    if(!models.includes(focus)) focus=models[0];
    if(!focus || !axis.length) return;
    time.min=full.checked?0:pivot;
    const j=+time.value, [p,s]=axis[j];
    const phaseLabel=(p==='A'?'Shakespeare':'TinyStories')+' · update '+s.toLocaleString('en-US');
    const aligned=focus.fresh ? 'TinyStories · update 0' :
        'Switch after '+s.toLocaleString('en-US')+' Shakespeare updates';
    el('when').textContent=focus.name+' · '+(j===pivot && sw>=0 ? aligned : phaseLabel);
    const steps=['A','B'].reduce((sum,p)=>sum+(focus.records.filter(r=>r.phase===p).at(-1)?.step || 0),0);
    const speed=focus.train_seconds>0?' · '+fmt(steps/focus.train_seconds,1)+' training updates/s':'';
    el('run').textContent=focus.params.toLocaleString('en-US')+' parameters · '+fmt(focus.seconds,1)+
        ' seconds'+speed+' · '+fmt(focus.peak_mb,0)+' MiB peak';
    for(const b of el('legend').children){
        b.hidden=!models.includes(arms[+b.dataset.arm]);
        b.setAttribute('aria-pressed',String(+b.dataset.arm===focus.i));
    }
    for(const row of document.querySelectorAll('tr[data-arm]'))row.classList.toggle('active',+row.dataset.arm===focus.i);
    draw('A',models);draw('B',models);
}
for(const a of arms){
    const b=document.createElement('button');
    b.dataset.arm=a.i; b.style.setProperty('--tone',a.tone);
    b.innerHTML='<span class="dot"></span>'+esc(a.name);
    b.onclick=()=>{focus=a;render()};el('legend').appendChild(b);
}
for(const control of [time,full,metric,showFresh])control.oninput=render;
render();
</script></body></html>
"""
