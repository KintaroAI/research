"""F619. Offline training and depth comparison built from independently checked test counts."""
import json
from pathlib import Path
import sys

from e5_memory.audit import load, require
from e5_memory.model import digest


def payload(out):
    train, result, diagnostics, audit = [load(out/(key+'.json')) for key in
            ('training','transfer','depth','transfer_check')]
    require(digest(out/'transfer.npz')==audit['transfer_sha256'] and
            result['questions']==audit['questions']==8439, 'unverified transfer')
    for arm, row in train['arms'].items():
        hist = load(out/(arm+'_curve.json'))
        best = min(hist[1:],key=lambda r:r['mean'])
        require(row['sha256']==audit['checkpoints'][arm]==digest(out/(arm+'.pt')) and
                row['step']==best['step'] and row['best']==best['mean'] and
                row['initial']==hist[0]['mean'] and hist[-1]['step']==train['steps'],
                ('curve',arm))
        row['curve'] = hist
        stats = result['arms'][arm]
        require(sum(diagnostics[arm]['lost'])==stats['vs']['lost'] and
                sum(diagnostics[arm]['gained'])==stats['vs']['gained'],'losses')
    return dict(fits=train['arms'],test=result,paired=diagnostics)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F619 · Training and transfer to a third merge</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.52 system-ui,sans-serif}
main{max-width:1140px;margin:0 auto;padding:2.6rem 3vw 5rem}
h1,h2{letter-spacing:-.04em;line-height:1.1}h1{font-size:clamp(2rem,4.5vw,3.38rem);max-width:19em;margin:.5em 0}
h2{font-size:clamp(1.35rem,3vw,1.9rem);margin:1.5em 0 .5em}a{color:#006954}
.tag{font-size:.8rem;text-transform:uppercase;letter-spacing:.13em;color:#26766a;font-weight:750}
p{max-width:86ch;margin:.6rem 0 1rem}.note{font-size:.92rem;color:#476166}
select{font:inherit;color:inherit;margin:.3em .5em .3em 0;border:1px solid #9bbdb0;border-radius:.45rem;padding:.5rem;background:white;max-width:100%}
.cardset{display:grid;grid-template-columns:repeat(auto-fit,minmax(214px,1fr));gap:12px;margin:1rem 0}
article{padding:1rem;background:#133f45;color:white;border-radius:.8rem}
article.new{background:#604b32}article strong{font-size:1.9rem;display:block;color:#bff2d8}
article.new strong{color:#ffe3ab}.panel{background:white;overflow:auto;border-radius:.8rem}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:.94rem}
td,th{text-align:right;padding:.66em .8em;border-bottom:1px solid #d9e7e0}
th{background:#e0ede8}th:first-child{position:sticky;left:0;text-align:left}tbody th{background:white}
tr.pick>*{background:#ffedc9}.controls{display:flex;flex-wrap:wrap;gap:.75rem}label{font-size:.95rem;font-weight:bold}
svg{display:block;width:100%;min-width:560px;color:#284a4b}
#chart{padding:1rem .8rem}.legend{display:flex;gap:1.6em;flex-wrap:wrap;font-weight:650;font-size:.87em}
.legend span{border-left:10px solid;padding-left:.5em}
</style>
<main>
<div class="tag">F619 · Transfer test</div>
<h1>What happens one level beyond training?</h1>
<p>We trained one operation for two rounds of compression. Here it has to work a third time.
The question is whether the answer passage survives. Each search starts with 1,024 possible windows.
These are held-out articles from the SQuAD 1.1 training file.
<a href="index.html">View the separate public memory tests</a>.</p>
<div class="controls">
<label>Compare a learned model with its control<br><select id="arm">
<option value="C">C · Transformer vs mean</option><option value="B">B · Weighted vs mean</option>
<option value="D">D · Two vectors vs fixed pair</option></select></label>
<label>Follow this passage<br><select id="cue"><option value="">Annotated answer window</option>
<option value="_best">Highest flat E5 score</option></select></label>
</div>
<h2>Each merge measured on its own</h2>
<p>Search all groups at just one level. Keep enough groups to reach 16 original windows at any depth.
The cards show the change in the number of questions that keep the selected passage, out of 8,439.</p>
<div class="cardset" id="cards" aria-live="polite"></div>
<p id="detail" class="note"></p>
<h2>Searching through the tree</h2>
<p>A search starts at the third merge and narrows its choices on the way down. Each method scores
128, 64, 32 and then 16 vectors. The final four are the highest-scoring surviving leaves.</p>
<div class="panel"><table><thead><tr><th>Search</th><th>256 left</th><th>64 left</th><th>16 left</th>
<th>Final four</th><th>Kept</th><th>Gained</th><th>Lost</th></tr></thead><tbody id="path"></tbody></table></div>
<p class="note" id="base"></p>
<p id="lost"></p>
<p class="note">Counts are paired on identical questions. The 95% intervals use 20,000 resamples of
the 44 held-out articles. Shared distractors and a single training seed limit the interpretation.
The two-vector searches open half as many groups. Compare D with D0 to isolate training.</p>
<h2>What did the model learn?</h2>
<p>Development loss has two equally weighted parts at each trained merge. One rewards the annotated
answer group. The other rewards matching how a full E5 scan scores groups by their best window.
Lower is better. Each curve shows change from that model's initial value.</p>
<div class="panel" id="chart"></div>
<p class="note" id="fit"></p>
<div class="panel"><table><thead><tr><th>Model</th><th>Weights</th><th>Selected step</th>
<th>Initial loss</th><th>Best loss</th><th>Fit seconds</th></tr></thead><tbody id="models"></tbody></table></div>
<p class="note">All three saw the same training draws for 4,096 updates. Selection used the lowest
average development loss after training began. The third merge had no role in this choice.
D compares fewer candidate groups, so its absolute loss has a different scale.</p>
</main>
<script>
const {fits,test,paired}=PAYLOAD, $=s=>document.getElementById(s)
const names={A:'A · Mean',B:'B · Weighted',C:'C · Transformer',D0:'D0 · Fixed pair',D:'D · Two vectors'}
const sign=n=>(n>0?'+':'')+n, fmt=n=>n.toLocaleString('en-US')
const interval=o=>o.ci95_pp.map(v=>sign(+v.toFixed(2))).join(' to ')+' pp'
function plot(a){
 const f=fits[a],hist=f.curve, pick=hist.find(r=>r.step==f.step)
 const line=(r,i)=>i===0?r.mean:(r.dev[0][i-1]+r.dev[1][i-1])/2
 const series=[0,1,2].map(i=>hist.map(r=>line(r,i)-line(hist[0],i)))
 const low=Math.floor(Math.min(...series.flat())*10)/10, high=Math.max(.1,Math.ceil(Math.max(...series.flat())*10)/10)
 const x=v=>68+v/4096*830,y=v=>22+(high-v)/(high-low)*235
 let s='<svg viewBox="0 0 935 310" role="img" aria-label="Development loss relative to initialization by update">'
 for(let i=0;i<=4;i++){
 const v=low+(high-low)*i/4
 s+='<path stroke="#c9ddd6" d="M68 '+y(v)+'H898"/><text fill="currentColor" text-anchor="end" x="58" y="'+(y(v)+5)+'">'+v.toFixed(2)+'</text>'
 s+='<text fill="currentColor" text-anchor="middle" x="'+x(i*1024)+'" y="287">'+fmt(i*1024)+'</text>'
 }
 s+='<path stroke-dasharray="4 4" stroke="#617271" d="M'+x(f.step)+' 15V260"/>'
 let legend='',colors=['#145d53','#a04d2c','#5561ac']
 series.forEach((values,i)=>{
 let points=values.map((v,j)=>x(hist[j].step)+','+y(v)).join(' ')
 s+='<polyline fill="none" stroke-width="3" stroke="'+colors[i]+'" points="'+points+'"/>'
 legend+='<span style="border-color:'+colors[i]+'">'+['Combined','Annotated group','Flat scores'][i]+'</span>'
 })
 $('chart').innerHTML=s+'</svg><div class="legend">'+legend+'<span style="border-color:#617271">Selected step '+fmt(f.step)+'</span></div>'
 $('fit').textContent='At the selected step, the second merge changed from '+hist[0].dev[1][0].toFixed(3)+' to '+pick.dev[1][0].toFixed(3)+' on the annotation and from '+hist[0].dev[1][1].toFixed(3)+' to '+pick.dev[1][1].toFixed(3)+' on the flat reference.'
}
function update(){
 const a=$('arm').value, c=test.arms[a].reference, suffix=$('cue').value, p=paired[a]
 const f='direct16'+suffix
 $('cards').innerHTML=p[f].map((r,j)=>'<article class="'+(j===2?'new':'')+'">Merge '+(j+1)+(j===2?' · new depth':' · trained')+'<strong>'+sign(r.net)+'</strong>'+fmt(test.arms[a][f][j])+' vs '+fmt(test.arms[c][f][j])+'<br>95% · '+interval(r)+'</article>').join('')
 $('detail').textContent='Changes compare '+names[a]+' with '+names[c]+'. Intervals are in percentage points. These isolated scans do extra work outside the live search.'

 $('path').innerHTML=Object.entries(test.arms).map(([k,r])=>{
 const u=r['route'+suffix],hits=suffix?r.peak:r.complete, pair=suffix?paired[k]?.route_best[2]:r.vs
 let tail=paired[k]?[pair.kept,pair.gained,pair.lost]:['—','—','—']
 return '<tr class="'+(k===a?'pick':'')+'"><th>'+names[k]+'</th>'+[...u,hits,...tail].map(n=>'<td>'+fmt(n)+'</td>').join('')+'</tr>'
 }).join('')
 $('base').textContent='Gains and losses use A for B and C, and D0 for D. '+(suffix?'A flat winner always ranks first when reached.':'A full scan found the annotated passage in '+fmt(test.flat_all)+' of 8,439 top-four lists.')
 const r=suffix?p.route_best[2]:test.arms[a].vs
 const losses=p.lost[0]
 if(!suffix)$('lost').textContent='Of '+r.lost+' final losses against its control, '+losses+' occurred at the first cut. The net change was '+sign(r.net)+' questions. The paired 95% interval was '+interval(r)+'.'
 if(suffix)$('lost').textContent='The net change in full-scan winners that survived was '+sign(r.net)+' questions. The paired 95% interval was '+interval(r)+'.'
 $('models').innerHTML=Object.entries(fits).map(([k,v])=>'<tr class="'+(a===k?'pick':'')+'"><th>'+names[k]+'</th><td>'+fmt(v.parameters)+'</td><td>'+fmt(v.step)+'</td><td>'+v.initial.toFixed(4)+'</td><td>'+v.best.toFixed(4)+'</td><td>'+v.seconds.toFixed(1)+'</td></tr>').join('')
 plot(a)
}
$('arm').onchange=$('cue').onchange=update
update()
</script></html>"""


if __name__ == "__main__":
    out = Path(sys.argv[1])
    (out/'training.html').write_text(HTML.replace('PAYLOAD',json.dumps(payload(out),allow_nan=False)))
