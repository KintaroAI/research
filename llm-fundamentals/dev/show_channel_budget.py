"""F167. Build a standalone, same-device comparison from the verified report."""
import json
from pathlib import Path
import sys


MATCHES = ((2048, 'Cycle', 512), (2048, 'Fixed', 512), (2048, 'Butterfly', 768),
           (2048, 'Cycle', 1024), (1024, 'Cycle', 384), (1024, 'Fixed', 384),
           (1024, 'Butterfly', 512))


def model(records, arm, width, seed, *, compact=False):
    key = f'{arm}{width}-{seed}' if compact else f'{arm}-{seed}'
    row = records.get(key)
    if not row:
        return dict(status='missing')
    valid = ('complete', 'timeout', 'regression', 'nonfinite', 'bigram')
    if (row['arm'], row['width'], row['seed']) != (arm, width, seed) or row['status'] not in valid:
        raise ValueError(f'Mislabeled model {key}')
    r = row['report']
    return dict(status=row['status'], parameters=row['parameters'], seconds=row['seconds'],
                bpb=r['bpb'] if r else None, accuracy=r['accuracy'] if r else None,
                crossings=row['crossings'])


def cases(report):
    """Resolve both Dense references inside the same GPU group, including stopped fits."""
    result = []
    for wide, arm, compact in MATCHES:
        key = f'{arm}{wide}-Dense{compact}'
        group, match = report['widths'][str(wide)], report['comparisons'][key]
        if (group['device'] != match['device'] or
                (match['wide'], match['arm'], match['dense']) != (wide, arm, compact)):
            raise ValueError(f'Unmatched device or model for {key}')
        starts = []
        for seed, pair in zip((1461, 1462), match['pairs'], strict=True):
            a = model(group['wide_fits'], arm, wide, seed)
            b = model(group['fits'], 'Dense', compact, seed, compact=True)
            c = model(group['wide_fits'], 'Dense', wide, seed)
            if (pair['seed'], pair['wide_status'], pair['dense_status']) != (seed, a['status'], b['status']):
                raise ValueError(f'Unmatched start for {key}')
            starts.append(dict(models=[a, b, c], loss=pair['gap'], time=pair['wide_over_dense_seconds']))
        result.append(dict(name=arm, wide=wide, compact=compact, starts=starts, primary=key==report['primary'],
                           device=group['device']['name'], kind=match['kind'], verdict=match['verdict'],
                           params=match['wide_over_dense_parameters'], budget=group['budget_ok'],
                           dense_ok=match['dense_ok'], complete=match['complete']))
    return result


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>F167 · Wide channels or a smaller Dense Transformer?</title>
<style>
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;color:#172f40;background:#f2f6f5;margin:0}
main{max-width:1060px;margin:auto;padding:28px 20px}section{padding:23px;margin:16px 0;background:white;
 border:1px solid #d8e2e3;border-radius:14px}h1,h2{line-height:1.1;letter-spacing:-.035em;margin:8px 0 13px}
h1{font-size:clamp(30px,4vw,44px)}h2{font-size:clamp(21px,3vw,27px)}p{max-width:91ch;margin:8px 0}
.tag{font:bold 12px/1.6 ui-monospace,monospace;color:#087564;letter-spacing:.08em;text-transform:uppercase}
.note,small{font-size:14px;color:#4c6371}.line{display:flex;flex-wrap:wrap;align-items:center;gap:8px;justify-content:space-between}
button,select{border-radius:7px;border:1px solid #cddbdc;background:white;padding:8px;color:#173447;
 font:600 14px system-ui;cursor:pointer;max-width:100%}button:hover{background:#ecf4f3}
:focus-visible{outline:3px solid #ed982c}button[aria-pressed=true]{background:#173447;color:white}
svg{display:block;width:100%;height:288px;font:12px system-ui;overflow:visible}
svg text{fill:#4c6371}svg g{cursor:pointer}svg .name{fill:var(--c);font-weight:650}
#detail{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(280px,100%),1fr));gap:8px;font-size:14px}
#detail div{background:#edf4f5;padding:9px 12px;border-radius:9px}
.scroll{overflow:auto;margin:10px 0}table{width:100%;font-size:14px;border-collapse:collapse;text-align:right;
 white-space:nowrap;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #dbe3e4;padding:9px 7px}
th:first-child{text-align:left;padding-left:0;position:sticky;left:0;background:white}
thead th{font-size:13px;color:#516775}tr.active,tr.active th{background:#e5f4f0}
#all button{border:none;padding:4px;background:transparent;text-decoration:underline;text-underline-offset:3px}
summary{cursor:pointer;font-weight:600}details{margin-top:12px}
@media(max-width:680px){main{padding:15px 9px}section{padding:13px}svg{height:254px}
 table,#all button,select{font-size:13px}th,td{padding:8px 5px}#match{width:100%}}
</style>
<main>
<div class="tag">F167 · TinyStories · Two paired starts</div>
<h1>Wide channels or a smaller Dense Transformer?</h1>
<p>Each completed run learns from the same 40,960,000 targets for its start. Compare a wide
grouped model with two Dense controls on the same GPU. All three use full causal attention over 512 bytes.</p>
<section id="top">
<div class="line"><select id="match" aria-label="Choose a comparison"></select>
<div>Start <button id="s0">1461</button> <button id="s1">1462</button></div></div>
<h2 id="title"></h2><p id="decision"></p>
<div class="line"><b>Report loss · bits per byte ↓</b><div>
<button id="seconds">Training time</button> <button id="parameters">Parameters</button></div></div>
<svg id="plot" role="group" aria-label="Cost and loss of the three selected models"></svg>
<div id="detail" aria-live="polite"></div>
<p class="note">Lower left is better. Select any point or label to compare it with the other two.
The axes rescale with the selection. Only completed fits appear on the plot.</p>
<div class="scroll"><table><thead><tr><th>Model · width</th><th>Parameters</th><th>Train (s)</th>
<th>Bits/byte ↓</th><th>Accuracy ↑</th><th>Status</th></tr></thead><tbody id="models"></tbody></table></div>
<p class="note">Loss and exact next-byte accuracy use 1,048,576 separate report targets.
Times exclude evaluation, setup and saves. Small timing differences under 10% are descriptive.</p>
<details><summary>First validation crossings for this start</summary>
<div class="scroll"><table><thead><tr><th>Model · width</th><th>≤ 1.5 bits/byte</th><th>≤ 1.2 bits/byte</th></tr></thead>
<tbody id="marks"></tbody></table></div>
<p class="note">First measured update and training time below or at each threshold. A dash means no measurement.</p></details>
</section>
<section><div class="tag">Both starts · Wide model versus narrower Dense</div>
<h2>All seven matches</h2>
<p>Select a row to inspect it. Loss gaps subtract narrower Dense from the wide model.
Parameter and time ratios divide wide by narrower Dense. Negative gaps and ratios below 1 favor the wide model.</p>
<div class="scroll"><table><thead><tr><th>Wide / Dense width</th><th>GPU</th><th>Params</th>
<th>Gap 1461</th><th>Gap 1462</th><th>Time 1461</th><th>Time 1462</th><th>Verdict</th></tr></thead>
<tbody id="all"></tbody></table></div>
<p class="note">The primary comparison is Cycle 2,048 against Dense 512. Six matches use the nearest
parameter count on a 128-channel grid. The † pair tests similar expected step time instead.
The two devices ran separate jobs. All ratios stay within one GPU.</p>
<h2>What counts as a win?</h2>
<p>On each start the winner must use at least 10% less training time at a loss penalty of at most
0.05 bits per byte, or gain at least 0.05 bits per byte using up to 10% more time. We apply the rule
in both directions. A tradeoff means neither model cleared the rule twice.</p>
<p class="note">A decision requires both paired runs to finish on budget and narrower Dense to score
below 1.5 on both starts. Same-width Dense is shown for context. F166 supplied the wide models.
Narrowing changes the number of heads and the residual width. All models keep quadratic attention
in sequence length. Longer contexts and other learning rates could change the result.</p>
</section></main>
<script type="application/json" id="data">__CASES__</script>
<script>
'use strict';
const $=id=>document.getElementById(id), data=JSON.parse($('data').textContent);
const colors=['#007562','#a34b16','#3b5d9e'], fmt=n=>n.toLocaleString('en-US');
const ratio=x=>x==null?'—':x.toFixed(4)+'×', signed=x=>x==null?'—':(x>0?'+':'')+x.toFixed(5);
const result=c=>({wide:c.name+' wins',compact:'Narrow Dense wins',descriptive:'Descriptive',tradeoff:'Tradeoff'})[c.verdict];
const gpu=c=>c.device.replace('NVIDIA GeForce RTX ','').replace(/[^a-z0-9 .-]/gi,'');
const label=c=>c.name+' '+fmt(c.wide)+' / '+fmt(c.compact)+(c.kind==='time'?' †':'');
const row=(name,values)=>'<tr><th scope="row">'+name+'</th>'+values.map(v=>'<td>'+v+'</td>').join('')+'</tr>';
let current=0,seed=0,axis='seconds',selected=0,names,models;
function focusPoint(i) {
 selected=i;
 const a=models[i];
 const parts=models.flatMap((b,j)=>i===j||b.bpb==null||a.bpb==null?[]:[
   '<div><b>'+names[i]+' vs '+names[j]+'</b><br>'+signed(a.bpb-b.bpb)+' bits/byte · '+
   ratio(a[axis]/b[axis])+(axis==='seconds'?' the time':' the parameters')+'</div>']);
 $('detail').innerHTML=parts.join('')||'Fewer than two complete scores.';
 Array.from($('models').rows).forEach((r,j)=>r.classList.toggle('active',j===i));
 $('plot').querySelectorAll('g').forEach(g=>g.querySelector('circle').setAttribute('r',Number(g.dataset.i)===i?7:5));
}

function plot(){
 const svg=$('plot'), w=svg.clientWidth,h=svg.clientHeight;
 svg.replaceChildren();
 function add(tag,attrs,text='',parent=svg){
   const node=document.createElementNS(svg.namespaceURI,tag);
   Object.entries(attrs).forEach(([k,v])=>node.setAttribute(k,v));
   node.textContent=text;parent.append(node);return node;
 }
 const points=models.map((m,i)=>({i,x:m[axis],y:m.bpb})).filter(p=>p.y!=null);
 if(!points.length){add('text',{x:4,y:h/2},'No completed models for this start');focusPoint(0);return}
 const right=w-114, left=45, bottom=h-55, top=16;
 function range(values,minimum){
   const lo=Math.min(...values), hi=Math.max(...values), pad=Math.max((hi-lo)*.12,minimum);
   return [Math.max(0,lo-pad),hi+pad];
 }
 const [x0,x1]=range(points.map(p=>p.x),axis==='seconds'?1:100000);
 const [y0,y1]=range(points.map(p=>p.y),.002);
 const ticks=w<480?2:4;
 for(let i=0;i<=ticks;i++){
   const x=left+(right-left)*i/ticks,v=x0+(x1-x0)*i/ticks;
   add('line',{x1:x,x2:x,y1:top,y2:bottom,stroke:'#e6eded'});
   add('text',{x,y:bottom+24,'text-anchor':'middle'},axis==='seconds'?v.toFixed(1):(v/1e6).toFixed(2));
 }
 for(let i=0;i<=4;i++){
   const y=bottom-(bottom-top)*i/4;
   add('line',{x1:left,x2:right,y1:y,y2:y,stroke:'#d8e4e5'});
   add('text',{x:left-5,y:y+4,'text-anchor':'end'},(y0+(y1-y0)*i/4).toFixed(3));
 }
 add('text',{x:(left+right)/2,y:h-5,'text-anchor':'middle'},
    axis==='seconds'?'Training seconds':'Parameters (M)');
 // Separate callouts in a reserved column even when the scores coincide.
 points.sort((a,b)=>b.y-a.y);
 let previous=-Infinity;
 points.forEach((p,k)=>{
   const x=left+(right-left)*(p.x-x0)/(x1-x0), y=bottom-(bottom-top)*(p.y-y0)/(y1-y0);
   const line=Math.min(bottom-29*(points.length-k-1),Math.max(y,previous+29));
   previous=line;
   const c=colors[p.i];
   const g=add('g',{'data-i':p.i,role:'button',tabindex:0,'aria-label':names[p.i],style:'--c:'+c});
   add('polyline',{points:x+','+y+' '+right+','+y+' '+(right+10)+','+line,
       fill:'none',stroke:c,'stroke-dasharray':'3 3'},'',g);
   add('circle',{cx:x,cy:y,r:6,fill:c,stroke:'white','stroke-width':1.5},'',g);
   add('text',{x:right+14,y:line+4,class:'name'},names[p.i],g);
   g.onclick=g.onfocus=()=>focusPoint(p.i);
   g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();focusPoint(p.i)}};
 });
 focusPoint(models[selected].bpb==null?points[0].i:selected);
}

function render(){
 const c=data[current];
 models=c.starts[seed].models;
 names=[c.name+' '+fmt(c.wide),'Dense '+fmt(c.compact),'Dense '+fmt(c.wide)];
 $('match').selectedIndex=current;
 $('title').textContent=names[0]+' vs '+names[1]+' · '+result(c);
 const kind=c.kind==='time'?'Expected time match':'Parameter match';
 const issue=!c.complete?'Incomplete pair':!c.dense_ok?'Dense missed the control threshold':!c.budget?'Budget exceeded':'Two starts';
 $('decision').textContent=[c.primary?'Primary':'Secondary',kind,c.device,issue].join(' · ');
 for(const id of ['s0','s1','seconds','parameters'])
   $(id).setAttribute('aria-pressed',String(id==='s'+seed||id===axis));
 const name=i=>'<span style="color:'+colors[i]+'">'+names[i]+'</span>';
 $('models').innerHTML=models.map((m,i)=>row(name(i),[
   m.parameters?fmt(m.parameters):'—',m.seconds?m.seconds.toFixed(2):'—',
   m.bpb?.toFixed(5)??'—',m.accuracy==null?'—':(m.accuracy*100).toFixed(3)+'%',m.status])).join('');
 $('marks').innerHTML=models.map((m,i)=>row(name(i),['1.5','1.2'].map(k=>{
    const p=m.crossings?.[k];return p?fmt(p.step)+' updates · '+p.seconds.toFixed(2)+' s':'—';
 }))).join('');
 Array.from($('all').rows).forEach((r,j)=>r.classList.toggle('active',j===current));
 plot();
}
$('all').innerHTML=data.map((c,i)=>{
 const title=label(c)+(c.primary?' ★':'');
 $('match').add(new Option(gpu(c)+' · '+title,i));
 return row('<button>'+title+'</button>',[gpu(c),ratio(c.params),
   ...c.starts.map(s=>signed(s.loss)),...c.starts.map(s=>ratio(s.time)),result(c)]);
}).join('');
function choose(i){current=i;selected=0;render()}
Array.from($('all').rows).forEach((r,i)=>{
 r.onclick=()=>{choose(i);$('top').scrollIntoView()};
});
$('match').onchange=e=>choose(e.target.selectedIndex);
for(const i of [0,1]) $('s'+i).onclick=()=>{seed=i;render()};
for(const x of ['seconds','parameters']) $(x).onclick=()=>{axis=x;render()};
window.addEventListener('resize',plot);
render();
</script></html>
"""


def render(out):
    payload = cases(json.loads((out/'verified.json').read_bytes()))
    page = out/'comparison.html'
    data = json.dumps(payload, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    page.write_text(PAGE.replace('__CASES__', data), encoding='utf-8')
    return page


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python -B show_channel_budget.py OUT')
    print(render(Path(sys.argv[1])))
