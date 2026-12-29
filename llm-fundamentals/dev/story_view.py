"""Self-contained learning curves and paired TinyStories sample reader."""
import argparse
from pathlib import Path
import json
import html


def read(path):
    return json.loads(path.read_text())


def collect(out,preview):
    audit=None if preview else read(out/'verified.json')
    entries={}
    for seed in (1461,1462):
        for arm in ('Dense','Cross','Tree','Exact','Local','Small'):
            key=f'{arm}-{seed}'
            path=out/f'{key}.json'
            if preview and not path.exists():
                path=out/f'{key}-progress.json'
            if not path.exists():
                continue
            rec=read(path)
            logs=[]
            for item in rec['validation']:
                n=item['step']
                logs.append([n,item['bpb'],item['accuracy'],rec['elapsed'][n//100-1] if n else 0])
            trace=[[100*(i+1),loss,norm,rec['elapsed'][i]] for i,(loss,norm) in enumerate(rec['trace'])]
            metrics=rec if preview else audit['fits'][key]
            clock=metrics.get('clock')
            if clock and preview:
                clock=clock[max(clock,key=int)]
            entries[key]=dict(arm=arm,seed=seed,params=rec['params'],logs=logs,trace=trace,
                              elapsed=rec['elapsed'][-1],final=metrics.get('final'),clock=clock,
                              erased=metrics.get('erased_delta'))
    sample=None
    if not preview:
        sample=read(out/'samples.json')
        for key,fit in sample['fits'].items():
            assert fit['sha']==audit['fits'][key]['final']['checkpoint_sha']
            for row in fit['rows']:
                del row['hex']
    return dict(data=entries,verified=not preview,samples=sample,pairs=audit and audit['pairs'])


PAGE='''<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>TinyStories · __TITLE__</title>
<style>
:root{--ink:#162f3a;--dim:#47616b;--rule:#d1dcd9}
*{box-sizing:border-box}body{margin:0;background:#faf9f5;color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:3.6em 1.25em}section{margin:2.4em 0}
h1,h2{font-family:Georgia,serif;line-height:1.1}h1{font-size:clamp(2.6em,6vw,4em);letter-spacing:-.04em;margin:.24em 0}h2{font-size:1.7em;margin:0 0 .6em}
p{max-width:79ch;margin:.55em 0}.dim,small{color:var(--dim)}
.kicker{font-size:12px;font-weight:750;letter-spacing:.13em;text-transform:uppercase}
.controls{display:flex;gap:.9em;align-items:center;flex-wrap:wrap;margin:.9em 0}
label,select,button{font:inherit;font-size:.94rem;color:var(--ink)}select,button{background:white;padding:.4em .72em;border:1px solid #8fa5a4;border-radius:5px;max-width:100%}
label{max-width:100%}button{cursor:pointer}button:hover,select:hover{background:#eef5ee}
.box{border-block:1px solid var(--rule);padding:1em 0}svg{width:100%;display:block}svg text{font:14px system-ui;fill:var(--dim)}
#legend{display:flex;gap:1em;flex-wrap:wrap;font-weight:650}.scroll{overflow:auto}table{font-size:.95rem;width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:.56em .72em;border-bottom:1px solid var(--rule);white-space:nowrap}th:first-child,td:first-child{text-align:left}
.pair{display:grid;gap:1.1rem;grid-template-columns:repeat(2,minmax(0,1fr))}article{background:white;border:1px solid var(--rule);border-radius:6px;padding:1.45em}
.prose{white-space:pre-wrap;overflow-wrap:anywhere;font:1.14rem/1.65 Georgia,serif}.lead{background:#f5ebba}
#warning{border-left:4px solid #b77813;padding-left:.85rem}
@media(max-width:670px){.pair{grid-template-columns:1fr}main{padding:1.4em .92em}article{padding:.9em}svg text{font-size:17px}}
</style>
<main>
<div class=kicker>__TITLE__ · next byte prediction</div>
<h1>TinyStories</h1>
<p id=warning>__NOTE__</p>
<p>Full attention reads all earlier bytes. Cross reads nearby blocks in detail and compresses the older ones into successively wider averages. Both learn from the same stories in the same order for each seed.</p>
<div class="controls box">
<label>Start <select id=seed><option>1461</option><option>1462</option></select></label>
<label>Display <select id=metric><option value=bpb>Validation bits per byte</option><option value=acc>Validation byte accuracy</option><option value=loss>Training loss in nats</option><option value=norm>Gradient norm, log scale</option></select></label>
<label>Axis <select id=axis><option value=step>Updates</option><option value=time>Training seconds</option></select></label>
<label><input type=checkbox id=more> Include controls</label>
</div>
<section>
<h2>Learning over time</h2>
<div id=legend></div><svg id=graph viewBox="0 0 870 320" role=img aria-label="Learning curves"></svg>
<p id=hint class=dim></p>
<div class=scroll><table><thead><tr><th>Reader</th><th>Parameters</th><th>Updates</th><th>Seconds</th><th>Last validation</th><th>Correct byte</th></tr></thead><tbody id=training></tbody></table></div>
</section>
<section>
<h2>Held stories</h2>
<div class=controls><label>Budget <select id=budget><option value=final>100,000 updates</option><option value=clock>Training time</option></select></label></div>
<div class=scroll><table><thead><tr><th>Reader</th><th>Updates</th><th>Seconds</th><th>Bits / byte ↓</th><th>Block edge ↓</th><th>Correct ↑</th><th>Erasure cost</th></tr></thead><tbody id=test></tbody></table></div>
<p id=gap></p><p class=dim>Lower bits per byte means the model assigned more probability to the actual story. The edge score covers positions 1–16 in each block of 128. Erasure removes older summaries without retraining.</p>
</section>
<section id=stories hidden><h2>Read the stories</h2>
<p>Both models start with the highlighted text and use the same random draws. Temperature is 0.8. The first blank line or 720 new bytes ends the sample. No retries.</p>
<div class=controls><label>Prompt <select id=prompt></select></label>
<button type=button id=next>Next pair →</button><label><input type=checkbox id=blind checked> Hide model names</label></div>
<div class=pair id=texts></div>
</section>
<section class=dim>
<h2>How to read the comparison</h2>
<p>Validation uses 524,288 target bytes. Final scores use a separate 8,388,608 bytes. We excluded repeated stories by comparing the entire normalized text. Similar stories can still occur. The uncertainty intervals describe variation across passages from the same split.</p>
<p>Training time includes input staging on the device, prediction, loss, backward pass and weight updates. It excludes checkpointing and evaluation. A 2,048-byte context can span multiple short stories. Good next-byte scores alone cannot establish long-range recall or coherent writing.</p>
</section></main>
<script>
const S=__DATA__, el=s=>document.getElementById(s)
const col={Dense:'#206a9a',Cross:'#ae4726',Tree:'#037458',Exact:'#7157a1',Local:'#886801',Small:'#31414b'}
const fmt=n=>n.toLocaleString('en-US'), pct=n=>(n*100).toFixed(2)+'%'
const key=a=>a+'-'+el('seed').value
const title=a=>'<span style="color:'+col[a]+'">'+a+'</span>'
function chart(fits){
 const mode=el('metric').value,time=el('axis').value==='time',v=mode==='acc'||mode==='bpb'
 const paths=fits.map(r=>(v?r.logs:r.trace).map(a=>[a[time?3:0],mode==='acc'?a[2]*100:mode==='norm'?Math.log10(Math.max(1e-7,a[2])):a[1]]))
 const points=paths.flat(),top=Math.ceil(Math.max(1,...points.map(p=>p[1]))),bottom=Math.floor(Math.min(0,...points.map(p=>p[1])))
 const end=Math.ceil(Math.max(1,...points.map(p=>p[0]))/(time?5:500))* (time?5:500)
 const X=x=>68+x*755/end,Y=y=>280-(y-bottom)*255/(top-bottom)
 let svg=''
 for(let i=0;i<=5;i++){
  const y=Y(bottom+(top-bottom)*i/5),x=X(end*i/5)
  const tick=bottom+(top-bottom)*i/5
  svg+='<path d="M68 '+y+'H823" stroke="#d1dcd9"/><text x="60" y="'+(y+5)+'" text-anchor="end">'+(mode==='norm'?'10^':'')+Number(tick.toFixed(2))+(mode==='acc'?'%':'')+'</text>'
  svg+='<text x="'+x+'" y="308" text-anchor="middle">'+fmt(Math.round(i*end/5))+(time?'s':'')+'</text>'
 }
 paths.forEach((path,i)=>{
  const ink=col[fits[i].arm]
  svg+='<polyline points="'+path.map(([x,y])=>X(x)+','+Y(y)).join(' ')+'" fill="none" stroke="'+ink+'" stroke-width="2.4"/>'
  if(v) for(const [x,y] of path)svg+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="4" fill="'+ink+'"><title>'+fmt(x)+' · '+y.toFixed(4)+'</title></circle>'
 })
 el('graph').innerHTML=svg
 el('legend').innerHTML=fits.map(f=>title(f.arm)).join('')||'Waiting for this start'
 el('hint').textContent=v?'Each dot represents a validation checkpoint. The lines connect measurements.':'Each point averages 100 training updates. The norm is measured before clipping.'
}
function render(){
 const seed=el('seed').value, budget=el('budget').value
 const fits=Object.values(S.data).filter(r=>r.seed==seed&&(el('more').checked||['Dense','Cross'].includes(r.arm)))
 chart(fits)
 const row=a=>'<tr>'+a.map(x=>'<td>'+x+'</td>').join('')+'</tr>'
 el('training').innerHTML=fits.map(f=>row([title(f.arm),fmt(f.params),fmt(f.trace.at(-1)[0]),f.elapsed.toFixed(1),f.logs.at(-1)[1].toFixed(4)+' at '+fmt(f.logs.at(-1)[0]),pct(f.logs.at(-1)[2])])).join('')
 el('test').innerHTML=fits.map(f=>{
  const z=f[budget]
  return z?.step?row([title(f.arm),fmt(z.step),z.seconds.toFixed(2),z.bpb.toFixed(5),z.edge.toFixed(5),pct(z.accuracy),budget==='final'&&typeof f.erased==='number'?f.erased.toFixed(5):'—']):row([title(f.arm),'Pending','—','—','—','—','—','—'])
 }).join('')
 const g=S.pairs?.[seed]?.[budget]
 el('gap').textContent=g?'Cross minus Dense = '+g.bpb.toFixed(5)+' bits per byte. Paired 95% interval ['+g.ci95.map(x=>x.toFixed(5)).join(', ')+'].':S.verified?'No eligible comparison.':'Provisional. Time shows the latest saved minute for each reader. Compare only matching times.'
 if(!S.samples)return
 const i=el('prompt').selectedIndex, order=['Dense','Cross'], hidden=el('blind').checked
 if((seed*17+i*31)%7>2)order.reverse()
 el('texts').replaceChildren()
 order.forEach((a,k)=>{
  const s=S.samples.fits[key(a)].rows[i]
  const article=document.createElement('article')
  article.innerHTML='<div class=kicker></div><p class=prose><span class=lead></span></p><small></small>'
  article.firstChild.textContent=hidden?'Story '+(k?'B':'A'):a
  article.querySelector('span').textContent=s.prompt
  article.querySelector('p').append(s.continuation)
  article.lastChild.textContent=s.n+' bytes · '+(s.stopped?'blank line':'length cap')
  el('texts').append(article)
 })
}
if(S.samples){
 el('stories').hidden=false
 S.samples.fits['Dense-1461'].rows.forEach((r,i)=>el('prompt').add(new Option((i+1)+' · '+r.prompt,i)))
 el('next').onclick=()=>{el('prompt').selectedIndex=(el('prompt').selectedIndex+1)%8;render()}
}
if(!S.verified)el('budget').value='clock'
document.querySelectorAll('input,select').forEach(i=>i.onchange=render)
render()
</script></html>'''


def page(out,dest,preview,title,note):
    data=collect(out,preview)
    raw=json.dumps(data,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    result=PAGE.replace('__TITLE__',html.escape(title)).replace('__NOTE__',html.escape(note))
    tmp=dest.with_suffix('.partial')
    tmp.write_text(result.replace('__DATA__',raw))
    tmp.replace(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--preview',type=Path)
    p.add_argument('--title',default='F146 · Peak rate 0.0015')
    p.add_argument('--note',default='The first full model became unstable. Interpret its early learning and later loss separately.')
    a=p.parse_args()
    page(a.out,a.preview or a.out/'comparison.html',bool(a.preview),a.title,a.note)
