"""F170. Offline comparison of complete names with matched story prefixes."""
import json
import math
from pathlib import Path
from statistics import median
import sys


MODELS = {'Cycle2048': 'Cycle', 'Dense2048': 'Dense', 'Butterfly2048': 'Butterfly',
          'Fixed2048': 'Fixed', 'Cycle256x2048': 'Cycle256', 'Layer256x2048': 'Layer256',
          'Dense512': 'Dense 512'}
SEEDS = (1461, 1462)
COUNTS = (64, 89, 72)


def credit(x):
    return (x > 0)+.5*(x == 0)


def scores(condition, rows):
    """Keep signed preference in pair order for the two possible earlier spellings."""
    margins = [[a-b, d-c] for ((a, b), (c, d)) in condition['raw']]
    if len(margins) != len(rows):
        raise ValueError('Wrong number of score pairs')
    for i, stats in enumerate(condition['stats']):
        subset = [m for m, row in zip(margins, rows) if i == 0 or row['group'] == i-1]
        expected = dict(n=len(subset), both=sum(min(m) > 0 for m in subset),
                        median=median((a+b)/2 for a, b in subset),
                        accuracy=sum(credit(x) for m in subset for x in m)/(2*len(subset)))
        if any(not math.isclose(v, stats[k], abs_tol=1e-8, rel_tol=0.) for k, v in expected.items()):
            raise ValueError('Display margins disagree with the verified scores')
    if len(condition['stats']) != 4:
        raise ValueError('Expected aggregate and three gap groups')
    return dict(stats=condition['stats'], margins=margins)


def pack(report):
    rows, stories, clusters = report['rows'], [], {}
    if tuple(sum(r['group'] == g for r in rows) for g in range(3)) != COUNTS or len(rows) != sum(COUNTS):
        raise ValueError('Unexpected distance groups')
    for row, group, prefix in zip(rows, report['pair_ids'], report['prefixes'], strict=True):
        pair = row['pair']
        if not all(len(s) == 4 and s.isascii() and s.isalpha() for s in pair) or len(pair) != 2:
            raise ValueError('Invalid invented pair')
        if clusters.setdefault(group, pair) != pair:
            raise ValueError('Inconsistent pair identifier')
        raw, i = prefix.encode(), row['first']
        if (raw[i:i+4] not in (b'Lily', b'Lucy') or len(raw) != row['target']
                or len(raw)-i-4 != row['gap']):
            raise ValueError('Misaligned familiar prefix')
        stories.append(dict(before=raw[:i].decode(), after=raw[i+4:].decode(), gap=row['gap'], source=row['source'],
                            group=row['group'], cluster=group, original=int(raw[i:i+4] == b'Lucy')))
    if set(clusters) != set(range(16)):
        raise ValueError('Expected 16 pairs')
    fits = {}
    for seed in SEEDS:
        fits[seed] = []
        for key, name in MODELS.items():
            fit = report['fits'][f'{key}-{seed}']
            f, u = [scores(fit[k], rows) for k in ('familiar', 'invented')]
            gap = (u['stats'][0]['both']-f['stats'][0]['both'])/len(rows)
            if not math.isclose(gap, fit['gap'], abs_tol=1e-8):
                raise ValueError('Sign or scale of the paired difference changed')
            fits[seed].append(dict(name=name, f=f, u=u, gap=gap, ci=fit['ci']))
    return dict(stories=stories, clusters=[clusters[i] for i in range(16)],
                fits=fits, verdict=report['verdict'])


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F170 · Following an unfamiliar spelling</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f40;--sub:#4b6273;--edge:#d5e2e1;--teal:#087564;--rust:#a84426;--pale:#e8f5ef}
body{font:16px/1.5 system-ui,sans-serif;color:var(--ink);background:#f2f6f5;margin:0}
main{max-width:1090px;margin:auto;padding:26px 20px 42px}
h1,h2{letter-spacing:-.035em;line-height:1.15;margin:8px 0 12px}
h1{font-size:clamp(32px,4.2vw,46px)}h2{font-size:clamp(21px,3vw,27px)}
p{max-width:94ch;margin:8px 0}
.tag{font:bold 12px/1.6 ui-monospace,monospace;color:var(--teal);text-transform:uppercase;letter-spacing:.08em}
small,.note{color:var(--sub);font-size:14px}
section,nav{background:white;border:1px solid var(--edge);padding:21px 24px;border-radius:14px;margin:16px 0}
nav,.line,.row{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
nav,.line{justify-content:space-between}
nav{padding:11px 16px;position:sticky;top:5px;z-index:4;box-shadow:0 5px 15px #10291c0d}
button,select{border-radius:7px;padding:8px 11px;cursor:pointer;font:600 14px system-ui;max-width:100%;
 color:var(--ink);background:white;border:1px solid #bfd2d4}
button:hover{background:#ecf4f3}button:disabled{opacity:.5;cursor:default}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
:focus-visible{outline:3px solid #ed982c;outline-offset:2px}
#verdict{font-weight:650;background:#ecf3f7;padding:5px 10px;border-radius:6px}
.scroll{overflow:auto;margin:10px 0}
table{width:100%;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;white-space:nowrap}
td,th{padding:9px 8px;border-bottom:1px solid var(--edge)}
tr>*:first-child{position:sticky;left:0;text-align:left;background:white;z-index:1;padding-left:4px}
thead th{font-size:13px;color:var(--sub)}
tr.active th,tr.active td{background:var(--pale)}
.good{color:var(--teal)}.bad{color:var(--rust)}b,th,strong{font-weight:650}
.axis{position:relative;min-width:175px;margin:0 8px;height:18px;background:linear-gradient(90deg,#f5ede6 var(--cut),#e2edf2 var(--cut))}
.axis:before,.axis:after{position:absolute;top:0;bottom:0;content:"";border-left:1px solid #78909d;left:50%}
.axis:after{left:var(--cut);border-left:2px dashed var(--rust)}
.axis i{position:absolute;top:7px;height:4px;background:var(--ink)}
.axis b{position:absolute;top:3px;width:12px;height:12px;background:var(--teal);border-radius:50%;transform:translateX(-50%);z-index:1}
#counts button{border:none;background:transparent;padding:2px;text-decoration:underline;text-underline-offset:3px}
#pairs{display:grid;grid-template-columns:repeat(auto-fit,minmax(108px,1fr));gap:7px;margin:15px 0}
#pairs button{font-size:14px;padding:7px 3px;line-height:1.5}
#pairs small{display:block;font-weight:400;font-size:13px}
#pairs button[aria-pressed=true] small{color:#f0f9fa}
#story{flex:1;min-width:0}.copies{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:14px 0}
article{padding:17px;border-radius:10px;background:#eff4f6}article+article{background:#f0eff9}
article p{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.65}
article h3{font-size:17px;margin:0 0 8px}
article strong{display:block;margin:12px 0 4px}
mark{background:#fce4a6;box-shadow:0 0 0 2px #fce4a6;border-radius:2px;color:#243941}
article .end{background:white;border-radius:4px;box-shadow:0 0 0 2px white;font-weight:700}
.mobile{display:none}details{margin-top:12px}summary{cursor:pointer;font-weight:600}
@media(max-width:700px){main{padding:14px 9px}section{padding:13px}nav{padding:9px}
 button,select{font-size:13px;padding:7px 8px}td,th{padding:8px 6px}table{font-size:13px}
 #story{flex:0 0 100%;order:-1}nav strong{font-size:14px}.mobile{display:inline}
 .copies{grid-template-columns:1fr}article{padding:12px}#pairs{grid-template-columns:repeat(3,1fr)}}
</style>
<main>
<div class="tag">F170 · TinyStories · Frozen readers</div>
<h1>Can a reader follow an invented name?</h1>
<p>In each of 225 passages we replaced Lily and Lucy with one of 16 pairs of four-letter names
absent from both training streams. A reader succeeds only when it prefers the matching
name at the second mention <b>for both choices of the first name</b>.</p>
<nav aria-label="Select training start and reader">
<div class="row"><label for="reader"><strong>Reader</strong></label><select id="reader"></select></div>
<div class="row"><strong>Paired start</strong><button id="s1461">1461</button><button id="s1462">1462</button></div>
</nav>
<section>
<div class="line"><span class="tag">Primary test · Cycle · All 225 stories</span><span id="verdict"></span></div>
<h2>How much did the spelling change matter?</h2>
<div class="scroll"><table id="intervals"></table></div>
<p class="note"><span class="mobile">Scroll sideways for the plot. </span>The dot shows the share solved with invented names
minus the share solved with familiar names, in percentage points. The 95% interval comes from 5,000 resamples
of 16 name pairs, keeping each pair’s stories together. The dashed line marks −10 points. The center line marks zero.</p>
<details><summary>How to read the result</summary>
<p id="baseline"></p>
<p>Cycle and Dense must each solve at least 113 familiar stories on both starts. For useful transfer, Cycle must
also solve at least 113 invented stories on each start, with both intervals at or above −10 points.
Both upper bounds below −10 indicate a deficit. The remaining outcomes are uncertain.</p>
<p>Only one familiar pair and 16 invented pairs are represented. Letter patterns and sounds also vary.
This test measures a choice between supplied names. Free generation remains open.</p></details>
</section>
<section>
<div class="tag" id="countStart"></div>
<h2>Compare the same stories across readers</h2>
<div class="row" id="ranges"><strong>Gap in bytes</strong></div>
<div class="scroll"><table id="counts"></table></div>
<p class="note"><span class="mobile">Scroll sideways for more measures. </span>Counts require strict success in both versions.
The final columns show familiar → invented. Balanced accuracy averages the two versions with half credit for ties.
Influence is the median across stories of the average signed margin in bits. Select a reader to inspect its choices below.</p>
<p class="note">All readers use full causal attention over up to 512 bytes. Width is 2,048 except for Dense 512.
Cycle256 and Layer256 use groups of 256 channels and change partners after each map and each layer respectively.</p>
</section>
<section id="stories">
<div class="line"><span class="tag" id="storyLabel"></span><button id="clear">All pairs</button></div>
<h2>What did the reader choose?</h2>
<p class="note">Select a name pair to filter the stories. Each tile shows the number solved with familiar → invented names
and the number of stories using this pair in the selected distance range.</p>
<div id="pairs"></div>
<p id="movement"></p>
<div class="row">
<button id="prev" aria-label="Previous story">←</button>
<select id="story" aria-label="Choose a matched story"></select>
<button id="next" aria-label="Next story">→</button>
<button id="changed">Next changed result</button>
</div>
<div class="line" style="margin-top:14px"><div class="row"><strong>First mention</strong>
<button id="v0"></button><button id="v1"></button></div><small id="distance"></small></div>
<div class="copies" aria-live="polite"><article id="familiar"></article><article id="invented"></article></div>
<div class="scroll"><table id="choices"></table></div>
<p class="note">The highlight shows the earlier spelling. Each margin compares the matching name with its alternative
at the next mention. A +1 bit margin means the matching name is twice as probable. A tie fails the strict test.
“Next changed result” skips to a story where the two conditions differ in strict success.</p>
</section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict'
const el=id=>document.getElementById(id), {stories,clusters,fits,verdict}=JSON.parse(el('data').textContent)
const ranges=['All','0–127','128–255','256–511'], seeds=[1461,1462], familiar=['Lily','Lucy']
let seed=1461, reader=0, group=0, cluster=-1, story=0, first=0, visible=[]
const active=()=>fits[seed][reader]
const both=m=>Math.min(...m)>0
const signed=(x,n=1)=>(x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(n)
const bits=x=>x!==0 && Math.abs(x)<.005 ? (x>0?'+':'−')+Math.abs(x).toExponential(1) : signed(x,2)
const pp=x=>signed(100*x)
const pct=x=>(100*x).toFixed(1)+'%'
const hit=(fit,id)=>Number(both(fit.margins[id]))
const changed=id=>hit(active().f,id)!==hit(active().u,id)
function table(id,heads,rows){
 el(id).innerHTML='<thead><tr>'+heads.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>'
}
function primary(){
 const labels={'weak-control':'Weak familiar control',retained:'Useful transfer',deficit:'Clear deficit',uncertain:'Uncertain'}
 el('verdict').textContent=labels[verdict]
 el('baseline').textContent='On familiar names Dense solved '+seeds.map(s=>fits[s][1].f.stats[0].both).join(' and ')+' of 225 stories.'
 const cycles=seeds.map(s=>fits[s][0])
 const edge=Math.max(.15,...cycles.flatMap(c=>c.ci.map(Math.abs)))*1.08
 const pos=v=>50+50*v/edge
 table('intervals',['Start','Familiar','Invented','Gap (pp)','95% interval (pp)','Invented − familiar'],cycles.map((c,i)=>
   '<tr'+(seeds[i]===seed?' class="active"':'')+'><th scope="row">'+seeds[i]+'</th><td>'+c.f.stats[0].both+'/225</td><td>'+
   c.u.stats[0].both+'/225</td><td><b>'+pp(c.gap)+'</b></td><td>['+pp(c.ci[0])+', '+pp(c.ci[1])+']</td><td>'+
   '<div class="axis" aria-hidden="true" style="--cut:'+pos(-.1)+'%"><i style="left:'+pos(c.ci[0])+'%;width:'+
   (pos(c.ci[1])-pos(c.ci[0]))+'%"></i><b style="left:'+pos(c.gap)+'%"></b></div></td></tr>'))
}
function counts(){
 el('countStart').textContent='All readers · start '+seed
 ranges.forEach((_,i)=>el('r'+i).setAttribute('aria-pressed',i===group))
 table('counts',['Reader','Familiar','Invented','Gap (pp)','Balanced accuracy','Influence (bits)'],fits[seed].map((fit,i)=>{
  const f=fit.f.stats[group],u=fit.u.stats[group],gap=(u.both-f.both)/f.n
  return '<tr'+(i===reader?' class="active"':'')+'><th scope="row"><button data-id="'+i+'">'+fit.name+'</button></th>'+
   '<td>'+f.both+'/'+f.n+'</td><td>'+u.both+'/'+u.n+'</td><td><b>'+pp(gap)+'</b></td>'+
   '<td>'+pct(f.accuracy)+' → '+pct(u.accuracy)+'</td><td>'+bits(f.median)+' → '+bits(u.median)+'</td></tr>'
 }))
}
function selectStories(){
 const cases=stories.map((_,i)=>i).filter(i=>!group || stories[i].group===group-1)
 const fit=active()
 el('storyLabel').textContent=fit.name+' · start '+seed+' · '+(group?ranges[group]+' bytes':'all gaps')
 el('clear').setAttribute('aria-pressed',cluster===-1)
 clusters.forEach((names,i)=>{
  const ids=cases.filter(j=>stories[j].cluster===i), b=el('pair'+i)
  const n=side=>ids.filter(j=>hit(side,j)).length
  b.innerHTML=names.join(' / ')+'<small>'+n(fit.f)+' → '+n(fit.u)+' of '+ids.length+'</small>'
  b.setAttribute('aria-pressed',cluster===i)
 })
 visible=cases.filter(i=>cluster===-1 || stories[i].cluster===cluster)
 const matched=[0,0,0,0]
 visible.forEach(i=>matched[hit(fit.f,i)+2*hit(fit.u,i)]++)
 el('movement').textContent=fit.name+' passed both conditions on '+matched[3]+' of '+visible.length+
    ' stories, familiar names alone on '+matched[1]+', invented names alone on '+matched[2]+', and neither on '+matched[0]+'.'
 if(!visible.includes(story))story=visible[0]
 el('story').replaceChildren(...visible.map(i=>{
  const r=stories[i], names=clusters[r.cluster]
  return new Option('Story '+(i+1)+' · '+names.join(' / ')+' · '+r.gap+' bytes',i)
 }))
 showStory(story)
}
function choice(m,names,j){
 const x=m[j]
 return x===0?'Tie':names[x>0?j:1-j]
}
function passage(id,names,condition){
 const box=el(id), r=stories[story], margin=condition.margins[story], match=choice(margin,names,first)
 const heading=document.createElement('h3'), para=document.createElement('p'), mark=document.createElement('mark')
 const end=document.createElement('span'), detail=document.createElement('strong'), outcome=document.createElement('small')
 heading.textContent=(id==='familiar'?'Familiar':'Invented')+' · '+names.join(' / ')
 mark.textContent=names[first];end.textContent=match==='Tie'?'?':match;end.className='end'
 para.append(r.before,mark,r.after,end)
 detail.className=margin[first]>0?'good':margin[first]<0?'bad':''
 detail.textContent=match+' · '+bits(margin[first])+' bits'
 outcome.textContent=both(margin)?'Both versions correct':'At least one version missed'
 box.replaceChildren(heading,para,detail,outcome)
}
function showStory(i){
 story=i;el('story').value=String(i)
 const r=stories[i], names=clusters[r.cluster], fit=active()
 el('distance').textContent='F168 story '+(r.source+1)+' · '+r.gap+' intervening bytes · '+(r.original===first?'original first name':'swapped first name')
 el('changed').disabled=!visible.some(k=>k!==story && changed(k))
 for(const k of [0,1]){
  el('v'+k).textContent=familiar[k]+' / '+names[k]
  el('v'+k).setAttribute('aria-pressed',k===first)
 }
 passage('familiar',familiar,fit.f)
 passage('invented',names,fit.u)
 function cells(m,pair){
  return m.map((x,j)=>'<td><b class="'+(x===0?'':x>0?'good':'bad')+'">'+choice(m,pair,j)+'</b> '+bits(x)+'</td>').join('')+
   '<td>'+(both(m)?'<b class="good">Yes</b>':'No')+'</td>'
 }
 table('choices',['Reader',...familiar.map(n=>n+' first'),'Both',...names.map(n=>n+' first'),'Both'],fits[seed].map((m,j)=>
  '<tr'+(j===reader?' class="active"':'')+'><th scope="row">'+m.name+'</th>'+cells(m.f.margins[i],familiar)+cells(m.u.margins[i],names)+'</tr>'))
}
function refresh(){
 el('reader').value=String(reader)
 for(const s of seeds) el('s'+s).setAttribute('aria-pressed',s===seed)
 primary();counts();selectStories()
}
el('counts').onclick=e=>{if(e.target.tagName==='BUTTON'){reader=Number(e.target.dataset.id);refresh()}}
for(const s of seeds)el('s'+s).onclick=()=>{seed=s;refresh()}
fits[seed].forEach((fit,i)=>el('reader').add(new Option(fit.name,i)))
el('reader').onchange=()=>{reader=Number(el('reader').value);refresh()}
ranges.forEach((text,i)=>{
 const b=document.createElement('button');b.id='r'+i;b.textContent=text
 b.onclick=()=>{group=i;refresh()}
 el('ranges').append(b)
})
clusters.forEach((_,i)=>{
 const b=document.createElement('button');b.id='pair'+i
 b.onclick=()=>{cluster=i===cluster?-1:i;selectStories()}
 el('pairs').append(b)
})
el('clear').onclick=()=>{cluster=-1;selectStories()}
el('story').onchange=()=>showStory(Number(el('story').value))
for(const k of [0,1]) el('v'+k).onclick=()=>{first=k;showStory(story)}
function step(delta=1,skip=false){
 const current=visible.indexOf(story), n=visible.length
 for(let offset=1;offset<=n;offset++){
  const i=visible[(current+offset*delta+n)%n]
  if(!skip || changed(i)){showStory(i);break}
 }
}
el('next').onclick=()=>step()
el('prev').onclick=()=>step(-1)
el('changed').onclick=()=>step(1,true)
refresh()
</script></html>
"""


def main(out):
    data = pack(json.loads((out/'verified.json').read_text()))
    encoded = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    target = out/'comparison.html'
    target.write_text(PAGE.replace('__DATA__', encoded), encoding='utf-8')
    print(target, len(data['stories']), 'matched stories')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
