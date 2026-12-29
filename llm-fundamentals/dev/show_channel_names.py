"""F168. Inspect paired preferences in the verified score file, entirely offline."""
import json
import math
from pathlib import Path
from statistics import median
import sys


COUNTS = (127, 127, 116)
SEEDS = (1461, 1462)


def credit(x):
    return (x > 0)+.5*(x == 0)


def pack(report):
    """Preserve original-first signed margins and verify their orientation against the audit."""
    rows, groups = report['rows'], {}
    if [r['group'] for r in rows] != [i for i, n in enumerate(COUNTS) for _ in range(n)]:
        raise ValueError('Unexpected distance groups')
    stories = []
    for r in rows:
        i = r['original']
        a, b = r['pair'][i], r['pair'][1-i]
        if not all(s.isascii() and s.isalpha() for s in (a, b)) or a == b:
            raise ValueError('Invalid name pair')
        stories.append(dict(names=[a, b], gap=r['gap'], group=r['group'], index=r['index']))

    for width, smaller in ((2048, (512, 768, 1024)), (1024, (384, 512))):
        data = report['widths'][str(width)]
        models = [(arm, width) for arm in ('Dense', 'Cycle', 'Butterfly', 'Fixed')]
        models.extend(('Dense', d) for d in smaller)
        series = {}
        for seed, pair in zip(SEEDS, data['comparison']['pairs'], strict=True):
            fits = []
            for arm, d in models:
                item = data['fits'][f'{arm}{d}-{seed}']
                margins = []
                for row, scores in zip(rows, item['raw'], strict=True):
                    a = row['original']
                    margins.append([scores[j][j]-scores[j][1-j] for j in (a, 1-a)])
                start = 0
                for n, stats in zip(COUNTS, item['stats'], strict=True):
                    block = margins[start:start+n]
                    metrics = dict(both=sum(min(m) > 0 for m in block),
                                   original=sum(credit(a) for a, _ in block)/n,
                                   accuracy=sum(credit(x) for m in block for x in m)/(2*n),
                                   median=median((a+b)/2 for a, b in block))
                    if stats['n'] != n or any(not math.isclose(x, stats[k], abs_tol=1e-8, rel_tol=0.)
                                              for k, x in metrics.items()):
                        raise ValueError(f'Inconsistent scores for {arm} {d} start {seed}')
                    start += n
                fits.append(dict(arm=arm, width=d, margins=margins, stats=item['stats']))
            dense, cycle = [f['stats'][2]['both'] for f in fits[:2]]
            if ((pair['seed'], pair['dense'], pair['cycle']) != (seed, dense, cycle)
                    or not math.isclose(pair['gap'], (cycle-dense)/COUNTS[2])):
                raise ValueError('Inconsistent paired comparison')
            series[seed] = fits
        groups[width] = dict(series=series, device=data['device']['name'],
                             comparison=data['comparison'])
    if groups[2048]['comparison']['decision'] != report['verdict']:
        raise ValueError('Primary verdict changed')
    return dict(stories=stories, groups=groups)


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F168 · Name memory in TinyStories</title>
<style>
*{box-sizing:border-box}
:root{--ink:#172f40;--sub:#46616f;--edge:#d5e2e1;--teal:#087564;--tint:#e6f5ef;--rust:#a84426}
body{font:16px/1.48 system-ui,sans-serif;color:var(--ink);background:#f2f6f5;margin:0}
main{max-width:1080px;margin:auto;padding:26px 20px 40px}
h1,h2{letter-spacing:-.035em;line-height:1.15;margin:8px 0 12px}
h1{font-size:clamp(32px,4vw,46px)}h2{font-size:clamp(21px,3vw,27px)}
p{max-width:96ch;margin:8px 0}
.tag{font:bold 12px/1.6 ui-monospace,monospace;color:var(--teal);text-transform:uppercase;letter-spacing:.08em}
small,.note{color:var(--sub);font-size:14px}
section,nav{background:white;border:1px solid var(--edge);padding:21px 24px;border-radius:14px;margin:16px 0}
nav,.line,.row{display:flex;gap:7px;flex-wrap:wrap;align-items:center}
nav,.line{justify-content:space-between}
nav{padding:11px 16px;position:sticky;top:5px;z-index:4;box-shadow:0 5px 15px #10291c0d}
button,select{border-radius:7px;padding:8px 11px;cursor:pointer;font:600 14px system-ui;max-width:100%;
 color:var(--ink);background:white;border:1px solid #bfd2d4}
button:hover{background:#ecf4f3}button:disabled{opacity:.4;cursor:default}
button[aria-pressed=true]{background:var(--ink);color:white;border-color:var(--ink)}
:focus-visible{outline:3px solid #ed982c;outline-offset:2px}
#decision{font-weight:650;background:#ecf3f7;padding:5px 10px;border-radius:6px}
.scroll{overflow:auto;margin:10px 0}
table{width:100%;font-size:14px;font-variant-numeric:tabular-nums;border-collapse:collapse;text-align:right;white-space:nowrap}
td,th{padding:9px 8px;border-bottom:1px solid var(--edge)}
th:first-child{position:sticky;left:0;text-align:left;background:white;z-index:1;padding-left:4px}
thead th{font-size:13px;color:var(--sub)}th span{font-weight:450}
td.active,th.active,tr.active th,tr.active td{background:var(--tint)}
tr.divider th,tr.divider td{border-top:2px solid #a9bdbf}
strong.good,.good{color:var(--teal)}.bad{color:var(--rust)}
.axis{position:relative;min-width:200px;margin:0 8px;height:18px;background:linear-gradient(90deg,#f3ece6 var(--cut),#e3edf1 var(--cut))}
.axis:before,.axis:after{position:absolute;top:0;bottom:0;content:"";border-left:1px solid #78909d;left:50%}
.axis:after{left:var(--cut);border-left:2px dashed var(--rust)}
.axis i{position:absolute;top:7px;height:4px;background:var(--ink)}
.axis b{position:absolute;top:3px;width:12px;height:12px;background:var(--teal);border-radius:50%;transform:translateX(-50%);z-index:1}
#story{flex:1;min-width:0}#route{background:#f0f6f6;padding:10px;border-radius:8px;font-size:14px}
#route span{color:var(--sub)}#route b{font-size:17px}
#choices td span{display:inline-block;min-width:87px;font-size:13px}
details{margin-top:13px}summary{font-weight:650;cursor:pointer}
#tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(19px,1fr));gap:3px;margin:14px 2px}
#tiles button,.swatch{background:var(--chip);padding:0;border:none;border-radius:3px}
#tiles button{min-height:19px}#tiles button[aria-current=true]{outline:2px solid var(--ink);outline-offset:1px}
#tiles button:hover{box-shadow:inset 0 0 0 2px var(--ink)}
.swatch{display:inline-block;height:12px;width:12px;margin:0 3px 0 10px}
.mobile{display:none}
@media(max-width:700px){main{padding:14px 9px}section{padding:13px}nav{padding:9px}
 button,select{font-size:13px;padding:7px 8px}td,th{padding:8px 6px}table{font-size:13px}
 #story{flex:0 0 100%;order:-1}nav strong{font-size:14px}.mobile{display:inline}
 #choices{table-layout:fixed;white-space:normal}#choices th:last-child{width:19%}
 #choices td span{display:block;min-width:0;font-size:12px}#choices th span{display:block}}
</style>
<main>
<div class="tag">F168 · TinyStories · Frozen readers</div>
<h1>Does the reader follow a changed name?</h1>
<p>In 370 passages, we change only the first appearance of a name and score two choices at its next mention.
A story counts only if the matching name wins in <b>both versions</b>. Each reader has full
causal attention and up to 512 bytes of context.</p>
<nav aria-label="Choose a model group and start">
<div class="row"><strong>Width</strong><button id="w2048"></button><button id="w1024"></button></div>
<div class="row"><strong>Paired start</strong><button id="s1461">1461</button><button id="s1462">1462</button></div>
</nav>
<section>
<div class="line"><span id="role" class="tag"></span><span id="decision"></span></div>
<h2>Cycle versus Dense at 256–511 bytes</h2>
<div class="scroll"><table id="intervals"></table></div>
<p class="note"><span class="mobile">Scroll the table sideways to see the plot. </span>The dot shows the difference in the share of stories solved in both versions.
The line shows the 95% interval from 5,000 paired resamples of the same 116 stories.
The dashed mark is −10 percentage points. The center line is zero.</p>
<p id="verdict"></p>
<details><summary>How to read the result</summary><p>Dense must solve at least 58 stories on each start.
Cycle meets the retention criterion if it also solves at least 58 on each start and both intervals
stay at or above −10 points. Both intervals entirely below −10 indicate a deficit.
These intervals describe variation among stories. Two starts give limited evidence about training variability.</p></details>
</section>
<section>
<div class="tag" id="summaryLabel"></div>
<h2>How many stories passed both checks?</h2>
<div class="row" id="ranges"><strong>Gap in bytes</strong></div>
<div class="scroll"><table id="counts"></table></div>
<p class="note"><span class="mobile">Scroll sideways to compare accuracy. </span>Counts show both versions correct at each distance. The three right columns use the selected gap.
Original accuracy uses the unedited passage. Balanced accuracy averages the two versions, giving ties half credit.
The last column shows the median of each story’s average signed margin.</p>
</section>
<section>
<div class="line"><div class="tag" id="storyLabel"></div><span id="storyNumber" class="note"></span></div>
<h2>Compare the two versions</h2>
<div class="row">
<button id="prev" aria-label="Previous story">←</button>
<select id="story" aria-label="Choose any of the 370 stories"></select>
<button id="next" aria-label="Next story">→</button>
</div>
<p id="route" aria-live="polite"></p>
<div class="scroll"><table id="choices"></table></div>
<p class="note">Each cell shows the preferred next name. The margin is the log probability of the matching name
minus that of the alternative, in bits. A margin of +1 means the matching name is twice as probable.
A tie fails the strict two-version test.</p>
<details id="map"><summary>Browse all 370 stories by outcome</summary>
<p class="note">Each square is a story in gap-group order. Its color shows which readers solved both versions.
Select any square to compare all readers.</p>
<div id="legend" class="note"></div><div id="tiles"></div></details>
</section>
<p class="note">The smaller Dense controls appear below the divider. All checkpoints are frozen after 20,000 updates.
This test compares two supplied names. Free generation is a separate task.</p>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict'
const el=id=>document.getElementById(id), {groups,stories}=JSON.parse(el('data').textContent)
const ranges=['0–127','128–255','256–511'], seeds=[1461,1462]
let width=2048, seed=1461, group=2, index=stories.findIndex(r=>r.group===2)
const fmt=n=>n.toLocaleString('en-US')
const sign=x=>x>0?'+':x<0?'−':''
const signed=(x,places=1)=>sign(x)+Math.abs(x).toFixed(places)
const pp=x=>signed(100*x)
const bits=x=>x!==0 && Math.abs(x)<.005 ? sign(x)+Math.abs(x).toExponential(1) : signed(x,2)
const both=m=>Math.min(...m)>0
const series=()=>groups[width].series[seed]
const model=(fit,i)=>'<tr'+(i===4?' class="divider"':'')+'><th scope="row">'+fit.arm+' <span>'+fmt(fit.width)+'</span></th>'
function table(id,heads,rows){
 el(id).innerHTML='<thead><tr>'+heads.map(x=>'<th scope="col">'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.join('')+'</tbody>'
}
function comparison(){
 const {decision,pairs}=groups[width].comparison
 const labels={'weak-control':['Weak control','Dense fell short of 58 stories on at least one start. The retention question stays open.'],
  retained:['Retention criterion met','Cycle solved at least half the stories on both starts. Both intervals cleared the permitted lower bound.'],
  deficit:['Clear deficit','On both starts the entire interval falls below the allowed margin.'],
  uncertain:['Uncertain','These two starts establish neither useful retention nor a clear deficit.']}
 el('role').textContent=(width===2048?'Primary test':'Secondary test')+' · width '+fmt(width)
 el('decision').textContent=labels[decision][0]
 el('verdict').textContent=labels[decision][1]
 const edge=Math.max(.15,...pairs.flatMap(p=>p.ci.map(Math.abs)))*1.08
 const pos=v=>50+50*v/edge
 table('intervals',['Start','Cycle','Dense','Gap (pp)','95% interval (pp)','Cycle − Dense'],pairs.map(p=>
   '<tr'+(p.seed===seed?' class="active"':'')+'><th scope="row">'+p.seed+'</th><td>'+p.cycle+'/116</td><td>'+p.dense+
   '/116</td><td><b>'+pp(p.gap)+'</b></td><td>['+pp(p.ci[0])+', '+pp(p.ci[1])+']</td><td>'+
   '<div class="axis" aria-hidden="true" style="--cut:'+pos(-.1)+'%"><i style="left:'+pos(p.ci[0])+'%;width:'+
   (pos(p.ci[1])-pos(p.ci[0]))+'%"></i><b style="left:'+pos(p.gap)+'%"></b></div></td></tr>'))
}
function summary(){
 el('summaryLabel').textContent='All readers · start '+seed
 ranges.forEach((_,i)=>el('r'+i).setAttribute('aria-pressed',i===group))
 const pct=x=>(100*x).toFixed(1)+'%'
 table('counts',['Reader',...ranges,'Original','Balanced','Median (bits)'],series().map((f,i)=>{
  const s=f.stats[group]
  return model(f,i)+f.stats.map((r,j)=>'<td'+(j===group?' class="active"':'')+'>'+r.both+'/'+r.n+'</td>').join('')+
    '<td>'+pct(s.original)+'</td><td>'+pct(s.accuracy)+'</td><td>'+bits(s.median)+'</td></tr>'
 }))
 el('counts').tHead.rows[0].cells[group+1].className='active'
}
const chips=['#c8d5dd','#c66031','#514ca2','#087564'], outcomes=['Neither','Only Dense','Only Cycle','Both readers']
function tiles(){
 const [dense,cycle]=series()
 stories.forEach((r,i)=>{
  const code=Number(both(dense.margins[i]))+2*Number(both(cycle.margins[i]))
  const b=el('t'+i)
  b.style.setProperty('--chip',chips[code])
  b.title=(i+1)+' · '+r.names.join(' / ')+' · '+r.gap+' bytes · '+outcomes[code]
  b.setAttribute('aria-label',b.title)
 })
}
function showStory(i){
 el('t'+index).removeAttribute('aria-current')
 index=i
 const r=stories[i], [a,b]=r.names
 if(group!==r.group){group=r.group;summary()}
 el('t'+index).setAttribute('aria-current','true')
 el('story').value=String(i)
 el('storyLabel').textContent='Width '+fmt(width)+' · start '+seed+' · '+ranges[group]+' bytes'
 el('storyNumber').textContent='Story '+(i+1)+' of 370 · source index '+r.index
 el('route').innerHTML='<b>'+a+'</b> or <b>'+b+'</b> <span>→ '+r.gap+' intervening bytes →</span> Which name comes next?'
 function choice(x,j){
  const winner=x===0?'Tie':r.names[x>0?j:1-j]
  return '<td><strong class="'+(x>0?'good':x<0?'bad':'')+'">'+winner+'</strong> <span>'+bits(x)+' bits</span></td>'
 }
 table('choices',['Reader','Original · '+a+' first','Changed · '+b+' first','Both correct'],series().map((f,j)=>{
  const m=f.margins[i]
  return model(f,j)+choice(m[0],0)+choice(m[1],1)+'<td>'+(both(m)?'<strong class="good">Yes</strong>':'No')+'</td></tr>'
 }))
}
function refresh(){
 for(const w of [1024,2048]) el('w'+w).setAttribute('aria-pressed',w===width)
 for(const s of seeds) el('s'+s).setAttribute('aria-pressed',s===seed)
 comparison();summary();tiles();showStory(index)
}
for(const w of [1024,2048]){
 el('w'+w).textContent=fmt(w)+' · '+groups[w].device.replace('NVIDIA GeForce ','')
 el('w'+w).onclick=()=>{width=w;refresh()}
}
for(const s of seeds) el('s'+s).onclick=()=>{seed=s;refresh()}
ranges.forEach((text,i)=>{
 const b=document.createElement('button');b.id='r'+i;b.textContent=text
 b.onclick=()=>showStory(stories.findIndex(r=>r.group===i))
 el('ranges').append(b)
})
el('legend').innerHTML=outcomes.map((label,j)=>'<span class="swatch" style="--chip:'+chips[j]+'"></span>'+label).join(' ')
stories.forEach((r,i)=>{
 el('story').add(new Option((i+1)+' · '+r.names.join(' / ')+' · '+r.gap+' bytes',i))
 const b=document.createElement('button');b.id='t'+i;b.onclick=()=>showStory(i)
 el('tiles').append(b)
})
el('story').onchange=()=>showStory(Number(el('story').value))
el('next').onclick=()=>showStory((index+1)%stories.length)
el('prev').onclick=()=>showStory((index+stories.length-1)%stories.length)
refresh()
</script></html>
"""


def main(out):
    data = pack(json.loads((out/'verified.json').read_text()))
    encoded = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    target = out/'comparison.html'
    target.write_text(PAGE.replace('__DATA__', encoded), encoding='utf-8')
    print(target, len(data['stories']), 'paired stories')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
