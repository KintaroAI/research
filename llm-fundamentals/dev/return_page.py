"""F139. Offline first-return explorer. Embed numeric outcomes only."""
import json
from pathlib import Path
import sys

import numpy as np


def returns(folder):
    """Collect each returning passage and its matched control."""
    with np.load(folder / 'schedule.npz') as schedule, np.load(folder / 'scores.npz') as scores:
        sparse = 1 - schedule['play_A'].astype(int)
        episodes, times = np.nonzero(schedule['changed'])
        assert sparse.shape == (96,)
        np.testing.assert_array_equal(episodes, np.repeat(np.arange(96), 8))
        np.testing.assert_array_equal((times - 64) // 32, np.tile(np.arange(8), 96))
        where = (episodes, sparse[episodes], times)
        plain = (episodes, 1 - sparse[episodes], times)
        bpc = scores['bpc']
        assert bpc.shape == (96, 2, 320, 5)
        rows = []
        for t, calls, shared, play, control in zip(
                times, scores['calls'][where], scores['shared'][where],
                bpc[where], bpc[plain], strict=True):
            assert calls in (1, 2) and 0 <= shared <= 96 and (calls == 1) == (shared == 0)
            rows.append(dict(t=int(t) + 1, both=int(shared), play=play.tolist(), control=control.tolist()))
        return [rows[i:i+8] for i in range(0, len(rows), 8)]


def render(folder):
    report = json.loads((folder / 'summary.json').read_text())
    data = {k: report[k] for k in ('groups', 'timing', 'decision')}
    data['train_ms'] = report.get('train_ms')
    data['episodes'] = returns(folder)
    curve = np.array([[entry['play'] for entry in e] for e in data['episodes']]).mean(0)
    np.testing.assert_allclose(curve, data['groups']['all']['curve'], rtol=0, atol=1e-10)
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return PAGE.replace('@@DATA@@', payload)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F139 · The first passage back</title>
<style>
*{box-sizing:border-box}
:root{--ink:#162f37;--paper:#f8f6ee;--card:#fffefa;--line:#d5ddd6;--muted:#486266;
 --green:#006b5a;--purple:#604296;--orange:#a34114;--tint:#e6f2eb}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1000px;margin:auto;padding:clamp(13px,4vw,48px)}
h1,h2,h3,p,figure{margin:0}h1,h2{font:normal clamp(1.9rem,4vw,2.55rem)/1.07 Georgia,serif;letter-spacing:-.024em}
h1{font-size:clamp(2.9rem,7vw,5rem);margin:.24em 0}h3{font-size:1.02rem;margin-bottom:.4rem}
section{margin:3rem 0 0}p{max-width:76ch;margin:.75em 0}
nav,.row,.keys,.controls{display:flex;align-items:center;flex-wrap:wrap;gap:.55rem 1rem}
nav,.row{justify-content:space-between}
nav{border-bottom:1px solid var(--ink);padding-bottom:.65rem}a{color:inherit}
.kicker,nav{font:650 .78rem/1.45 ui-monospace,monospace;letter-spacing:.07em;color:var(--green);text-transform:uppercase}
.lead{font-size:clamp(1.02rem,2vw,1.2rem);max-width:65ch}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:clamp(12px,2.6vw,26px);margin:1rem 0}
.twocol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.5rem}
small,.note,figcaption,.keys{font-size:.88rem;line-height:1.45;color:var(--muted)}
.note:last-child{margin-bottom:0}.kicker{margin-bottom:.55em}
label,button,select{color:var(--ink);font:600 .9rem/1.3 system-ui,sans-serif}
select,button{border:1px solid #94a7a5;background:var(--card);border-radius:.5rem;padding:.55em .78em;cursor:pointer;max-width:100%}
select:hover,button:hover{border-color:var(--ink);background:#e5efee}
button[aria-pressed=true]{box-shadow:0 0 0 2px var(--card),0 0 0 4px var(--ink)}
:focus-visible{outline:3px dashed var(--orange);outline-offset:4px}
table{border-collapse:collapse;width:100%;text-align:right;font-size:.92rem}
td,th{padding:.6em .35em;border-bottom:1px solid var(--line);line-height:1.28}
th:first-child{text-align:left;padding-left:0}th:last-child,td:last-child{padding-right:0}td{white-space:nowrap}
th{font-weight:600}thead th{color:var(--muted);font-size:.89em}
.purple{color:var(--purple)}.green{color:var(--green)}.warn{color:var(--orange);font-weight:680}
td.warn{background:#ffeddb}.pill{background:var(--tint);color:var(--green);font-size:.86rem;font-weight:650;border-radius:.4rem;padding:.3em .5em}
.chart{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:clamp(3px,1vw,12px);margin:.8rem 0}
.event{display:flex;align-items:center;min-height:2.4rem;justify-content:center;font-size:.85rem}
.plot{position:relative;height:142px;width:100%;background:#f4f5ef;border-radius:5px;overflow:hidden;display:block}
.plot i{position:absolute;display:block;width:31%;left:15%;background:var(--purple)}
.plot i+i{left:54%;background:var(--green)}.zero,.limit{position:absolute;left:0;right:0;border-top:1px solid var(--ink)}
.limit{border-top:1px dashed var(--orange)}
.key:before{display:inline-block;content:"";background:var(--swatch,currentColor);width:.7em;height:.7em;border-radius:2px;margin-right:.38rem}
#curve button{padding:0;background:none;border:0;border-radius:.35rem;font-weight:650}
#curve button[aria-pressed=true]{background:var(--ink);color:white}
#curveRead,#route{padding:1em;background:var(--tint);border-left:4px solid var(--green);margin:.8rem 0;border-radius:0 .35rem .35rem 0}
#curveRead p,#route p{margin:.2rem 0}
#grid{display:grid;grid-template-columns:auto repeat(8,minmax(0,1fr));gap:6px;margin:1rem 0}
#grid button,.eventButton{padding:0;min-height:31px;font-size:.79rem;border:1px solid transparent;border-radius:4px}
#grid span{align-self:center;color:var(--muted);font:.78rem ui-monospace,monospace}
#grid button:hover{border-color:var(--ink);color:var(--ink)}
.cool{background:#b4dfce}.mild{background:#e6ede7}.warm{background:#ffd296}.hot{background:#a34114;color:white}
#grid .skipped{border:1.5px dashed currentColor}.keys{gap:.3rem .9rem}
#episode{margin:.3em 0 .1em;font:normal 1.55rem Georgia,serif}
#comparison th{font-size:.88rem}
.bar{height:.52rem;background:#e7ebe5;border-radius:.35rem;overflow:hidden;margin:.28rem 0 .6rem}
.bar span{display:block;height:100%;background:currentColor}
footer{padding-top:.4rem;border-top:1px solid var(--ink);margin-top:2rem}
@media(max-width:850px){.twocol{grid-template-columns:1fr}.keys{font-size:.8rem}#grid{max-width:470px}}
@media(max-width:500px){
 .card{padding:12px 10px}table{font-size:clamp(.73rem,3.5vw,.92rem)}
 #comparison th{font-size:.75rem}td,th{padding:.6em .15em}
 .chart{gap:5px}#grid{gap:5px}#grid button{font-size:.72rem}
 #grid span{font-size:.65rem}nav{letter-spacing:.03em}#curveRead,#route{font-size:.93rem;padding:.64rem}
}
</style></head>
<body><main>
<nav><span>F139 &nbsp; / &nbsp; Language</span><div class="controls"><a href="#test">Results</a><a href="#episodes">Episodes</a><a href="#cost">Cost</a></div></nav>
<h1>The first passage back</h1>
<p class="lead">One reader had earned just 5 to 15 of the last 4,124 updates on stories. Could it help on the very next Shakespeare passage, before learning a single character from it?</p>
<p>We continued training on two matching streams without telling the readers which source they were seeing. Both began with 64 stories. One stayed with stories. In the other, a Shakespeare excerpt replaced one random story in every subsequent block of 32.</p>
<p class="note">96 paired episodes · 12 trained pairs · Two starting models · Eight new passages of Shakespeare per episode</p>
<section id="test">
<div class="kicker">01 / Prediction before learning</div>
<div class="row"><h2>How much did each rule lose?</h2>
<div class="controls"><label for="group">Show</label><select id="group"></select></div></div>
<p><b>Always</b> combines both readers. <b class="purple">Prefix</b> tries both for 32 characters and keeps the better one.
<b class="green">Invite</b> calls the quiet reader only when the busy reader struggles on the first 32 characters. It keeps both until the prefix winner also leads by eight bits on the continuation.</p>
<div class="card">
<div class="row"><h3>Mean loss in bits per character</h3><span id="count" class="pill"></span></div>
<table><thead><tr><th>Passages</th><th>Always</th><th class="purple">Prefix</th><th class="green">Invite</th></tr></thead><tbody id="averages"></tbody></table>
<p class="note">Lower is better. We scored the last 96 characters before each update. Orange cells exceed Always by more than 0.03. The formal test applies this margin to each starting model separately.</p>
<div id="alone"></div>
</div>
<figure class="card">
<h3>Extra loss on each Shakespeare return</h3>
<div class="keys"><span class="key purple">Prefix</span><span class="key green">Invite</span>
<span>Solid line · Always</span><span class="warn">Dashed · +0.03</span></div>
<div id="curve" class="chart" role="group" aria-label="Select a Shakespeare return"></div>
<div id="curveRead" aria-live="polite"></div>
<figcaption>The scale fits the selected group. Choose a return to see the difference to five decimal places. Each point represents different passages, so a drop alone cannot establish that practice helped.</figcaption>
</figure>
</section>
<section id="episodes">
<div class="kicker">02 / All 96 episodes</div>
<h2>Where did a shortcut hurt?</h2>
<p>Each tile is the first Shakespeare return in one episode. Choose a tile, then inspect any of that episode’s eight returns. Each row shares one trained pair from F135.</p>
<div class="card twocol">
<div>
<div class="controls"><label for="method">Extra loss for</label><select id="method"><option value="2">Invite</option><option value="1">Prefix</option></select>
<button id="worst">Worst first return</button></div>
<div id="grid" role="group" aria-label="First return by trial and episode"></div>
<div class="keys"><span class="key" style="--swatch:#75bea4">≤ 0</span><span class="key" style="--swatch:#d6e2d7">0 to +0.03</span>
<span class="key" style="--swatch:#ffd296">+0.03 to +0.3</span><span class="key" style="--swatch:#a34114">Over +0.3</span></div>
<p class="note" id="omissions"></p>
</div>
<div>
<div id="episode"></div><small id="source"></small>
<div class="chart" id="events" role="group" aria-label="Return within this episode"></div>
<div id="route" aria-live="polite"></div>
<table id="comparison"><thead><tr><th>Reader</th><th>Play</th><th>Story</th><th>Play vs<br>Always</th></tr></thead><tbody id="losses"></tbody></table>
<p class="note">Story shows the parallel stream at the same position. Both histories are identical up to the first replacement. Later histories can differ.</p>
</div></div>
</section>
<section id="cost">
<div class="kicker">03 / Whole run</div>
<h2>What did a cheaper forecast buy?</h2>
<p>Running both readers for a whole passage costs 256 character predictions. Prefix costs 160. Invite costs 128 alone or 160 plus the number of characters predicted together after the prefix.</p>
<div class="card twocol">
<div><h3>Fewer predictions than Always</h3><div id="savings"></div>
<p class="note">All 256 passages after the common opening count in each stream. The target is at least 35% fewer predictions in both streams for each starting model.</p></div>
<div><h3>CPU time per passage in milliseconds</h3>
<table><thead><tr><th>Sample</th><th>Always</th><th class="purple">Prefix</th><th class="green">Invite</th></tr></thead><tbody id="times"></tbody></table>
<p class="note" id="timeSaved"></p>
<p class="note">One random passage per block, three rounds. Timings include reading the prefix again when invited. The extra first return and matching story samples are separate from the overall averages.</p></div>
</div>
<div class="card"><h3>Did the rules clear this run’s checks?</h3>
<table><thead><tr><th>Requirement</th><th class="purple">Prefix</th><th class="green">Invite</th></tr></thead><tbody id="checks"></tbody></table>
<p class="note">For a meaningful challenge the busy reader alone must lose over 0.03 extra on first returns for each starting model. The CPU target is at least 10% less time in both streams. A speed claim needs a repeat. This page shows one run.</p>
</div>
</section>
<footer>
<p><b>Both readers remain available for training.</b> The rules share exactly the same changing weights. For training, both forecast all 128 targets and only the better reader gets the update. Prediction times exclude this separate training step.<span id="train"></span></p>
<p class="note">The pair still stores 1,124,352 weights. With two optimizer moments per weight these take 13,492,224 bytes in 32-bit precision, plus counters and other state. Eight histories per pair share those initial weights. The 96 episodes come from only two original training seeds.</p>
</footer></main>
<script>
'use strict';
const data=@@DATA@@;
const el=id=>document.getElementById(id), groups=data.groups, episodes=data.episodes;
const fmt=x=>x.toFixed(4), pct=x=>(100*x).toFixed(2)+'%', signed=x=>(x>0?'+':'')+x.toFixed(5);
const pad=i=>String(i).padStart(2,'0'), names=['Always','Prefix','Invite','Busy alone','Quiet alone'];
const categories={First:'First return',Later:'Returns 2–8',Story:'Other stories',Plain:'Stories only'};
const gap=(a,i)=>a[i]-a[0], row=(label,cells)=>'<tr><th scope="row">'+label+'</th>'+cells.join('')+'</tr>';
const cell=(x,alert=false)=>'<td'+(alert?' class="warn"':'')+'>'+x+'</td>';
const group=el('group'), method=el('method');
group.add(new Option('All pairs','all'));
for(const seed of [2702,2703]) group.add(new Option('Seed '+seed,seed));
for(let k=0;k<12;k++) group.add(new Option('Trial '+pad(k)+' · '+(2702+k%2),'trial'+pad(k)));
function button(parent,txt,label,action){
 const b=document.createElement('button');
 b.textContent=txt;b.title=label;b.setAttribute('aria-label',label);
 b.onclick=action;el(parent).appendChild(b);return b;
}
function choose(parent,i){
 el(parent).querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
}
let point=0;
function readCurve(i){
 point=i;choose('curve',i);
 const g=groups[group.value],a=g.curve[i];
 el('curveRead').innerHTML='<strong>Return '+(i+1)+' · </strong>Prefix '+signed(gap(a,1))+' &nbsp; Invite '+signed(gap(a,2))+
 '<p>The quiet reader earned '+g.wins[i]+' of '+g.n+' training updates on this return.</p>';
}
function overview(){
 const g=groups[group.value],a=g.First;
 el('count').textContent=g.n+' episodes';
 el('averages').innerHTML=Object.entries(categories).map(([k,title])=>
 row(title,g[k].slice(0,3).map((x,j)=>cell(fmt(x),gap(g[k],j)>.03)))).join('');
 el('alone').innerHTML='On the first return, the busy reader alone scored <b>'+fmt(a[3])+'</b> and the quiet reader alone scored <b>'+fmt(a[4])+'</b>. Invite called the quiet reader on <b>'+g.calls.First+' of '+g.n+'</b> first returns and '+g.calls.Story.toLocaleString('en-US')+' of '+(g.n*248).toLocaleString('en-US')+' other stories in the mixed stream.';
 const changes=g.curve.map(v=>[gap(v,1),gap(v,2)]), flat=changes.flat();
 const lo=Math.min(-.008,...flat)*1.08, hi=Math.max(.04,...flat)*1.08;
 const y=v=>100*(hi-v)/(hi-lo), zero=y(0);
 el('curve').replaceChildren();
 changes.forEach(([p,r],i)=>{
  const b=button('curve','', 'Return '+(i+1)+', Prefix '+signed(p)+', Invite '+signed(r),()=>readCurve(i));
  const bar=v=>'<i style="top:'+Math.min(y(v),zero)+'%;height:'+Math.abs(y(v)-zero)+'%"></i>';
  b.innerHTML='<span class="plot">'+bar(p)+bar(r)+'<span class="zero" style="top:'+zero+'%"></span><span class="limit" style="top:'+y(.03)+'%"></span></span><span class="event">'+(i+1)+'</span>';
 });
 readCurve(point);
}
let episode=0, eventId=0;
function show(e,j){
 episode=e;eventId=j;
 choose('grid',e);choose('events',j);
 const trial=Math.floor(e/8), r=episodes[e][j];
 el('episode').textContent='Episode '+pad(e)+' · Return '+(j+1);
 el('source').textContent='Trial '+pad(trial)+' · Seed '+(2702+trial%2)+' · Passage '+r.t+' of 320';
 el('route').innerHTML='<strong>Invite · '+(r.both?160+r.both:128)+' forecasts</strong><p>'+
 (r.both===0?'The busy reader finished alone.':r.both===96?'Both readers finished together.':
 'Both readers predicted '+r.both+' more character'+(r.both===1?'':'s')+' together. The prefix winner finished alone.')+'</p>';
 el('losses').innerHTML=names.map((name,i)=>row(name,[cell(fmt(r.play[i])),cell(fmt(r.control[i])),
 cell(i?signed(gap(r.play,i)):'—', i>0&&i<3&&gap(r.play,i)>.03)])).join('');
}
function color(v){return v<=0?'cool':v<=.03?'mild':v<=.3?'warm':'hot'}
function grid(){
 const m=Number(method.value);
 el('grid').replaceChildren();
 episodes.forEach((events,e)=>{
  const a=events[0], delta=gap(a.play,m),skip=m===2&&!a.both;
  if(e%8===0){
   const k=document.createElement('span');k.textContent='T'+pad(e/8);el('grid').appendChild(k);
  }
  const b=button('grid',pad(e),'Episode '+pad(e)+', '+names[m]+' '+signed(delta)+(skip?', no invitation':''),()=>show(e,0));
  b.className=color(delta)+(skip?' skipped':'');
 });
 el('omissions').textContent=(m===2?'Dashed borders mark the '+episodes.filter(r=>!r[0].both).length+' first returns without an invitation. ':'')+
 'Colors show the difference from Always in bits per character. The 0.03 test applies to means.';
 show(episode,eventId);
}
function worst(){
 const losses=episodes.map(r=>gap(r[0].play,Number(method.value)));
 show(losses.indexOf(Math.max(...losses)),0);
}
function costs(){
 const t=data.timing, labels={Sparse:'Mixed',Plain:'Stories only',First:'First return',Matched:'Paired story'};
 el('times').innerHTML=Object.entries(labels).map(([k,label])=>row(label,t[k].ms.map(v=>cell(v.toFixed(2))))).join('');
 el('timeSaved').textContent=['Sparse','Plain'].map(k=>labels[k]+' time saved vs Always · Prefix '+pct(t[k].saved[1])+', Invite '+pct(t[k].saved[2])+'.').join(' ');
 el('savings').innerHTML=['Sparse','Plain'].map(k=>'<p>'+labels[k]+'</p>'+[1,2].map(i=>{
  const s=groups.all.saved[k][i];
  return '<div class="'+(i===1?'purple':'green')+'"><div class="row"><b>'+names[i]+'</b>'+pct(s)+'</div><div class="bar"><span style="width:'+(200*s)+'%"></span></div></div>';
 }).join('')).join('')+'<small>Scale · 0 to 50% fewer forecasts</small>';
 const gates={challenge:'Busy alone struggles',quality:'Loss within margin',work:'Forecast savings',time:'Time savings'};
 el('checks').innerHTML=Object.entries(gates).map(([k,label])=>row(label,['Prefix','Invite'].map(m=>cell(data.decision[m][k]?'Yes':'No',!data.decision[m][k])))).join('');
 if(data.train_ms!=null) el('train').textContent=' A training step averaged '+data.train_ms.toFixed(2)+' milliseconds.';
}
group.onchange=overview;method.onchange=grid;el('worst').onclick=worst;
for(let j=0;j<8;j++) button('events',j+1,'Inspect return '+(j+1),()=>show(episode,j)).className='eventButton';
overview();grid();worst();costs();
</script></body></html>"""


if __name__ == '__main__':
    out = Path(sys.argv[1])
    page = render(out)
    with (out / 'comparison.html').open('x', encoding='utf-8') as target:
        target.write(page)
