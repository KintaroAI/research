"""Build the standalone F631 explorer from the scored summary."""
import json
from pathlib import Path
import sys


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F631 · Search work and old evidence</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f3;color:#172f39;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1120px,93%);margin:auto;padding:2.2rem 0 3rem}
header{border-left:5px solid #007466;padding-left:1.2rem}
header strong{color:#00695c;text-transform:uppercase;letter-spacing:.1em;font-size:.8rem}
h1,h2,h3{margin:.35em 0;line-height:1.17;letter-spacing:-.03em}
h1{font-size:clamp(1.85rem,4.1vw,2.9rem)}
h2{margin-top:1.36em;font-size:1.5rem}
h3{font-size:1.05rem;letter-spacing:0}
p{max-width:94ch;margin:.5rem 0}
small,.note,footer{font-size:.92rem;color:#4d6269}
#decision{font-size:1.1rem;font-weight:650}
.controls,#methods{display:flex;align-items:center;flex-wrap:wrap;gap:.5rem}
.controls{margin:1.1rem 0 .8rem}
button,select{background:white;border:1px solid #abbfbe;color:inherit;font:inherit;cursor:pointer;
 padding:.47rem .72rem;border-radius:.5rem;min-height:2.6rem;max-width:100%}
select,label,button{font-size:.92rem;font-weight:670}
button:hover:enabled,select:hover{border-color:#174b4f}
button:disabled{opacity:.45;cursor:default}
:focus-visible{outline:3px solid #a04c21;outline-offset:3px}
#methods button{border-bottom:4px solid var(--ink);min-width:5rem}
#methods [aria-pressed=true]{background:var(--ink);color:white}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.88rem}
article,.box{background:white;border:1px solid #d9e2df;border-radius:.8rem}
article{padding:.88rem}
svg{width:100%;display:block;overflow:visible;font:12px system-ui,sans-serif;fill:#4a616a}
svg .dot{cursor:pointer}
svg .dash{stroke:#dbe5e4;stroke-dasharray:3 3}
#reading{margin:.94rem 0;background:#d9ebe6;border-radius:.65rem;padding:.78rem 1rem;max-width:none}
.box{overflow:auto;margin:.85rem 0}
table{border-collapse:collapse;white-space:nowrap;text-align:right;width:100%;font-size:.9rem}
th,td{border-bottom:1px solid #d9e2df;padding:.59em .72em}
tr:last-child td,tr:last-child th{border-bottom:0}
th:first-child{position:sticky;left:0;background:white;text-align:left}
thead th,thead th:first-child{background:#e4ecea}
.active>*,.active th:first-child{background:#d9ebe6;color:#084d40}
summary{cursor:pointer;color:#006958;font-weight:650;padding:.58rem 0}
footer{border-top:1px solid #ccd7d5;margin-top:1.8rem;padding-top:1rem}
@media(max-width:820px){
 .charts{grid-template-columns:1fr}
 main{padding-top:1.2rem}
 header{padding-left:.85rem}
 #methods button{min-width:3.6rem;flex:1 0 auto}
 article{padding:.55rem}
 td,th,button,select{padding:.48rem}
}
</style>
<main>
<header>
<strong>F631 · Similarity search</strong>
<h1>Can a graph find old evidence with less work?</h1>
<p id="decision"></p>
<p id="target" class="note"></p>
</header>
<h2>Follow the same 638 questions as the archive grows</h2>
<p>Flat scores every stored window. Time pairs neighbors by age and Near pairs them by similarity.
H16 through H128 search one HNSW graph at different widths. The width limits the queue, while the counter records every distance call.</p>
<div class="controls">
<label for="size">Windows</label><select id="size"></select>
<button id="prev" aria-label="Previous size">←</button><button id="next" aria-label="Next size">→</button>
</div>
<div id="methods" role="group" aria-label="Highlight a method"></div>
<p id="reading" aria-live="polite"></p>
<section class="charts">
<article><h3 id="heading"></h3>
<small>Higher retains more Flat hits. Left uses less work.</small>
<div id="trade"></div>
<small>Mean comparisons per search · logarithmic scale</small></article>
<article><h3>Share of Flat hits kept as memory grows</h3>
<small>Each point uses the Flat successes at that size.</small>
<div id="growth"></div>
<small>Windows · each step doubles the archive</small></article>
</section>
<p class="note">Select a method above or a plotted point. The 90% line marks the final retention target.
Search means cover all visible requests at that size. The question set for retention stays fixed.</p>
<div class="box" id="scores"></div>
<p class="note">A hit retrieves the target in the first four results.
Kept and lost divide the Flat hits. Adding gains to kept gives total hits.
Native is a separate full scan with the graph’s arithmetic at the final size, included as a precision check.</p>
<p id="detail" class="note"></p>
<details>
<summary id="historyTitle"></summary>
<div class="box" id="history"></div>
</details>
<h2 id="subheading"></h2>
<div class="box" id="groups"></div>
<p class="note">All requires every supporting window in the top four. Any requires at least one.
Overlap counts returned positions also in the Flat top four, regardless of rank or relevance.
The newer set is tested only at the last size.</p>
<h2 id="buildheading"></h2>
<p>Each HNSW width shares the same index. The projection adds one search for each insertion,
using the mean search cost at the selected size for every lookup.</p>
<div class="box" id="build"></div>
<p class="note">The counts cover vector comparisons. Zero build comparisons still allow storage,
summation and other work. The projection is a scenario, separate from the observed build.</p>
<h3>Where the graph spends comparisons</h3>
<div class="box" id="spread"></div>
<p class="note" id="writes"></p>
<footer>Frozen E5 · Four returned windows · One insertion order · No embedding or answer generation costs.
These measurements describe the sampled sizes and queries.</footer>
</main>
<script>
const {scales,decision}=DATA
const sizes=Object.keys(scales).map(Number).sort((a,b)=>a-b)
const last=sizes.at(-1), end=scales[last]
const colors={Flat:'#475660',Time:'#a44914',Near:'#803873',H16:'#805d06',H32:'#006958',H64:'#2356a3',H128:'#57469b'}
const methods=Object.keys(colors)
const groups={old:'Old',two:'Two supports',three:'Three supports',four:'Four supports',newer:'Newer'}
const $=id=>document.getElementById(id)
const fmt=(x,d=0)=>x.toLocaleString('en-US',{maximumFractionDigits:d})
const mean=x=>fmt(x,1)
const pct=(x,y)=>y?(100*x/y).toFixed(1)+'%':'—'
const fraction=(x,y)=>fmt(x)+' / '+fmt(y)
const join=(a,f)=>a.map(f).join('')
const keep=(s,m)=>100*s.old[m].kept/s.old.Flat.all
let size=last,method='H32'
$('decision').textContent='At '+fmt(last)+' windows, H32 kept '+fmt(end.old.H32.kept)+' of '+fmt(end.old.Flat.all)+
 ' old Flat hits, averaging '+mean(end.cost.H32.mean)+' comparisons per query. It '+(decision.primary?'met':'missed')+' the primary target.'
$('target').textContent='The test required at least 522 retained hits and fewer than '+fmt(last/2)+
 ' comparisons on average. H32 '+(decision.within_tree?'stayed within':'exceeded')+' the separate tree budget of 1,010.'
function table(id,label,headers,rows,highlight=method){
 $(id).innerHTML='<table aria-label="'+label+'"><thead><tr>'+join(headers,h=>'<th scope="col">'+h+'</th>')+
 '</tr></thead><tbody>'+join(rows,([k,...v])=>'<tr class="'+(k===highlight?'active':'')+'"><th scope="row">'+k+'</th>'+
 join(v,x=>'<td>'+x+'</td>')+'</tr>')+'</tbody></table>'
}
function plot(trade){
 const el=$(trade?'trade':'growth'),s=scales[size]
 const w=el.clientWidth,h=266,x0=45,x1=w-30,y0=19,y1=h-36
 const lo=Math.floor(Math.log2(Math.min(...methods.map(m=>s.cost[m].mean))))
 const hi=Math.ceil(Math.log2(Math.max(...methods.map(m=>s.cost[m].mean))))
 const x=t=>x0+(x1-x0)*t
 const y=t=>y1-(y1-y0)*t/100
 const axis=trade?Array.from({length:hi-lo+1},(_,i)=>2**(lo+i)):sizes
 const pos=(n,m)=>x(trade?(Math.log2(s.cost[m].mean)-lo)/(hi-lo):sizes.indexOf(n)/(sizes.length-1))
 const stride=Math.max(1,Math.ceil((axis.length-1)*57/(x1-x0)))
 let svg='<svg height="'+h+'" role="img" aria-label="'+(trade?'Search work against retained share':'Retention across archive sizes')+'">'
 for(const t of [0,25,50,75,90,100]){
   svg+='<path d="M'+x0+' '+y(t)+' H'+x1+'" '+(t===90?'stroke="#b2814c" stroke-dasharray="5 4"':'class="dash"')+
    '/><text text-anchor="end" x="'+(x0-6)+'" y="'+(y(t)+4)+'">'+t+'%</text>'
 }
 axis.forEach((v,i)=>{
  const px=x(i/(axis.length-1))
  svg+='<path d="M'+px+' '+y1+' v5" stroke="#788e92"/>'
  if((i%stride===0&&i<=axis.length-1-stride)||i===axis.length-1)
   svg+='<text text-anchor="middle" x="'+px+'" y="'+(y1+21)+'">'+fmt(v)+'</text>'
 })
 if(!trade)svg+='<path d="M'+pos(size)+' '+y0+' V'+y1+'" stroke="#70958d" stroke-width="2"/>'
 for(const m of [...methods.filter(a=>a!==method),method]){
  const selected=m===method
  if(!trade)svg+='<polyline points="'+sizes.map(n=>pos(n)+','+y(keep(scales[n],m))).join(' ')+
    '" fill="none" stroke="'+colors[m]+'" stroke-width="'+(selected?3:1.6)+'" opacity="'+(selected?1:.55)+'"/>'
  for(const n of trade?[size]:sizes){
   const q=scales[n],active=n===size&&selected,px=pos(n,m),py=y(keep(q,m))
   const title=m+' · '+fmt(n)+' windows · '+fraction(q.old[m].kept,q.old.Flat.all)+' kept · '+mean(q.cost[m].mean)+' comparisons'
   svg+='<circle class="dot" data-name="'+m+'" data-size="'+n+'" cx="'+px+'" cy="'+py+'" r="'+(active?7:trade?5:3)+
      '" fill="'+colors[m]+'" stroke="white" stroke-width="1.2"><title>'+title+'</title></circle>'
   if(active)svg+='<text x="'+(px+(px>w/2?-10:10))+'" y="'+(py+(py<y0+40?37:-12))+'" text-anchor="'+(px>w/2?'end':'start')+
    '" fill="'+colors[m]+'" font-weight="bold" stroke="white" stroke-width="4" paint-order="stroke">'+m+' · '+pct(q.old[m].kept,q.old.Flat.all)+'</text>'
  }
 }
 el.innerHTML=svg+'</svg>'
}
function render(){
 const s=scales[size],c=s.cost,r=s.old[method]
 const build=(m,cost=c)=>cost.build[m.startsWith('H')?'HNSW':m]
 $('size').value=size
 $('prev').disabled=size===sizes[0]
 $('next').disabled=size===last
 for(const button of $('methods').children)button.setAttribute('aria-pressed',button.textContent===method)
 $('heading').textContent='Retention vs. search work at '+fmt(size)+' windows'
 $('reading').innerHTML='<b>'+method+' kept '+fraction(r.kept,s.old.Flat.all)+' ('+pct(r.kept,s.old.Flat.all)+
   ')</b> · '+mean(c[method].mean)+' comparisons per search ('+pct(c[method].mean,c.Flat.mean)+
   ' of Flat). It lost '+r.lost+' old hits and gained '+r.gained+' for '+r.all+' total. Building the index averaged '+
   mean(build(method)/size)+' comparisons per write.'
 const interval=r.retention?.ci95
 $('detail').textContent=(interval?method+' retention has a 95% interval of '+interval.map(x=>pct(x,1)).join(' to ')+
   ' across 20,000 article resamples. ':'')+(r.comparisons?'For the 638 old requests alone, '+method+' averaged '+
    mean(r.comparisons.mean)+' comparisons per lookup.':'')
 plot(true)
 plot(false)
 table('scores','Old questions',['Method','Mean work','% of Flat work','Kept','Lost','Gained','Total / '+s.old.queries,'Kept %'],
  [...methods,...(s.old.Native?['Native']:[])].map(m=>{
   const v=s.old[m],work=c[m]?.mean
   return [m,work?mean(work):'—',work?pct(work,c.Flat.mean):'—',v.kept,v.lost,v.gained,v.all,pct(v.kept,s.old.Flat.all)]
  }))
 $('historyTitle').textContent='Compare '+method+' across all eight sizes'
 table('history','All sizes',['Windows','Mean search work','% of Flat work','Kept / Flat hits','Kept %','Total hits','Build so far'],
   sizes.map(n=>{
    const v=scales[n],t=v.old[method],cost=v.cost,work=cost[method].mean
    return [fmt(n),mean(work),pct(work,cost.Flat.mean),fraction(t.kept,v.old.Flat.all),pct(t.kept,v.old.Flat.all),
     t.all,fmt(build(method,cost))]
   }),fmt(size))
 $('subheading').textContent=method+' evidence at '+fmt(size)+' windows'
 table('groups','Evidence by group',['Group','Questions','Flat all','Kept','Lost','Gained','All','Any','Overlap'],
  Object.keys(groups).filter(k=>s[k]).map(k=>{
   const g=s[k],v=g[method]
   return [groups[k],g.queries,g.Flat.all,v.kept,v.lost,v.gained,v.all,v.any,fraction(v.overlap,4*g.queries)]
  }))
 $('buildheading').textContent='Building and querying '+fmt(size)+' windows'
 table('build','Work projection',['Method','Build so far','Build / write','Projected search work','Projected total'],
  methods.map(m=>{
   const b=build(m),q=size*c[m].mean
   return [m,fmt(b),mean(b/size),fmt(q),fmt(q+b)]
  }))
 table('spread','Graph work distributions',['Operation','Mean','Median','95th percentile','Maximum','Total'],
  ['writes',...methods.filter(m=>m.startsWith('H'))].map(m=>[m==='writes'?'Writes':m,...['mean','p50','p95','max','total'].map(k=>mean(c[m][k]))]))
 $('writes').textContent='Search distributions include all '+fmt(Object.keys(groups).reduce((n,k)=>n+(s[k]?.queries||0),0))+
   ' visible requests at this size. Writes include all '+fmt(size)+' insertions to date, including link updates and neighbor selection.'
}
for(const n of sizes)$('size').add(new Option(fmt(n),n))
for(const m of methods){
 const b=document.createElement('button')
 b.textContent=m
 b.style.setProperty('--ink',colors[m])
 b.onclick=()=>{method=m;render()}
 $('methods').appendChild(b)
}
$('size').onchange=()=>{size=Number($('size').value);render()}
for(const id of ['prev','next'])$(id).onclick=()=>{size=sizes[sizes.indexOf(size)+(id==='prev'?-1:1)];render()}
for(const id of ['growth','trade'])$(id).onclick=e=>{
 if(!e.target.dataset.name)return
 method=e.target.dataset.name
 size=Number(e.target.dataset.size)
 render()
}
window.addEventListener('resize',()=>{plot(true);plot(false)})
render()
</script>
</html>"""


def main(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    data = {k: summary[k] for k in ("scales", "decision")}
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (directory / "index.html").write_text(HTML.replace("DATA", encoded), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    main(Path(sys.argv[1]))
