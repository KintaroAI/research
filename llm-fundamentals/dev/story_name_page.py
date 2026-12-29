"""Offline inspection of all 512 two-name interventions in F152."""
import json
from pathlib import Path
import sys

from story_corpus import BASE,canonical,fingerprint

PAGE="""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F152 · Does the name follow the story?</title>
<style>
*{box-sizing:border-box}body{background:#f3f4ee;color:#18332f;margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:30px 18px 64px}
h1,h2,h3,p{margin:0 0 12px}h1{font:600 clamp(30px,5vw,50px)/1.1 Georgia,serif}
h2{font-size:22px}h3{font-size:17px}header p{max-width:74ch;color:#47615b}
section,article{border:1px solid #ced9d2;border-radius:14px;background:#fff;padding:18px;min-width:0}
section{margin-top:18px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}
article{background:#f5f8f5;margin:5px 0 14px}small,.light{font-size:14px;color:#47615b}
button,select{font:inherit;padding:7px 10px;border-radius:6px;border:1px solid #708981;color:inherit;background:#fff}
button{cursor:pointer;background:#155e55;color:white}select{max-width:100%}
button:hover{background:#073f3a}.flex{display:flex;align-items:center;gap:9px;flex-wrap:wrap;margin:14px 0}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:8px;font-size:15px;border-bottom:1px solid #e2ebe7}th{text-align:right;font-weight:600}
td:first-child,th:first-child{text-align:left}tr.active{background:#e9f6ee}
.scroll{overflow:auto}#context{font:20px/1.55 Georgia,serif;white-space:pre-wrap;overflow-wrap:anywhere;
max-height:18em;overflow-y:auto;padding:14px;border-left:4px solid #337b6b;background:#faf9f3}
mark{background:#f7dd8b;padding:.1em}progress{width:100%;accent-color:#307060;display:block;height:20px}
#verdict{font-weight:bold}#grid{display:grid;gap:3px;grid-template-columns:repeat(32,1fr);margin:9px 0}
#grid button{padding:0;border:0;border-radius:3px;min-height:20px;background:#dae2e0;color:#425d54;font-weight:bold}
#grid .yes{background:#126653;color:white}#grid .reverse{background:#972d27;color:white}
#grid .here{outline:2px solid #172823;outline-offset:1px}#grid button:hover{outline:2px solid #508677}
@media(max-width:660px){.pair{display:block}main{padding:22px 10px}section,article{padding:12px}
#grid{grid-template-columns:repeat(16,1fr)}#context{font-size:18px}td,th{font-size:14px}}
</style>
<main><header><p>F152 · TinyStories &nbsp; / &nbsp; Paired name changes</p>
<h1>Does the name follow the story?</h1>
<p>Change one name early in a story. At its next mention, which of two names does the reader expect?
One test case passes only if the preference follows <strong>both</strong> versions.</p></header>
<section><h2>What survives the gap?</h2>
<div class="flex"><label>Training start <select id="seed"><option>1461</option><option>1462</option></select></label>
<label>Distance in bytes <select id="distance"></select></label>
<label>Reader <select id="model"></select></label></div>
<p id="verdict"></p><div class="scroll"><table><thead><tr><th>Reader</th><th>Passed / 128</th><th>95% interval</th><th>Accuracy</th><th>Median change</th><th>Reversed</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="contrast" class="light"></p>
<p class="light">Accuracy counts the two contexts separately, with half credit for ties. Always preferring the same name gets 50% accuracy and zero paired passes. Each interval resamples whole stories 5,000 times. Distance groups come from different stories.</p></section>
<section><h2>Inspect a pair</h2>
<p>Choose any case in file order. A check means both names won in the right places. A cross means both lost. A dot marks the remaining cases.</p>
<div id="grid" aria-label="Story cases"></div>
<div class="flex"><button id="prev">Previous</button><strong id="position"></strong><button id="next">Next</button>
<button id="swap">Switch the early name</button></div>
<p id="about" class="light"></p><p id="context"></p>
<div class="pair" id="pair"></div>
<p id="effect"></p>
<p class="light">The percentages compare only the two candidate names. Each score multiplies the probabilities of all the bytes in that name. Other possible continuations are excluded. The highlighted gap is where the source story repeated the first name. The reader sees no later text.</p></section>
<section><h2>How to read the controls</h2>
<p>Dense uses full attention. Cross has smaller, alternating channel groups and reads distant blocks through averages. Erasing Cross removes older averages without changing any learned weights. With four layers, local detail alone cannot reach across the 640-byte gap.</p>
<p>Exact gives the smaller groups full attention. Tree keeps all channels and pools older blocks. Local learns with the older slots blank. Small uses full attention at a reduced width. Only completed, stable pairs are included.</p>
<p class="light">The median change is half the shift in the log probability ratio between the names, in bits. Positive change means the earlier name helped. A small change need not change the winner. This probe tests name reuse in selected prefixes. It cannot establish general reading comprehension.</p></section>
</main>
<script>
const S=__DATA__, el=id=>document.getElementById(id), pct=v=>(100*v).toFixed(1)+'%', bits=v=>v.toFixed(3)+' bits'
const active=()=>el('model').value+'-'+el('seed').value
const label=name=>name.replace('Erased',' erased')
let index=0,early=0
S.groups.forEach((g,i)=>el('distance').add(new Option(g,i)))
el('distance').value='3'
const names=['Dense','Cross','CrossErased','Exact','Tree','TreeErased','Local','Small'].filter(k=>S.fits[k+'-1461'])
names.forEach(k=>el('model').add(new Option(label(k),k)))
el('model').value='Cross'
function update(){
 const seed=el('seed').value, g=+el('distance').value, at=g*128+index
 const fit=S.fits[active()], row=S.rows[at], log=fit.scores[at]
 const n=row.pair, v=S.verdict
 el('verdict').textContent='640+ bytes, both starts combined by the decision rule. Cross copying — '+v.copy.status+'. Restricted attention deficit — '+v.deficit.status+'.'
 el('results').replaceChildren()
 for(const name of names){
  const s=S.fits[name+'-'+seed].stats[g], tr=document.createElement('tr')
  if(name===el('model').value)tr.className='active'
  for(const item of [label(name),s.both+' / '+s.n,s.ci95.both.map(pct).join(' to '),pct(s.accuracy),bits(s.median),s.reversed]){
   const td=document.createElement('td');td.textContent=item;tr.append(td)
  }
  el('results').append(tr)
 }
 const p=S.pairs[seed]['Cross-Erased'][g]
 el('contrast').textContent='Cross paired pass rate minus erased Cross = '+(100*p.both).toFixed(1)+' percentage points. Paired 95% interval '+p.ci95.both.map(v=>(100*v).toFixed(1)).join(' to ')+'.'
 el('grid').replaceChildren()
 for(let i=0;i<128;i++){
  const [[a,b],[c,d]]=fit.scores[g*128+i],cell=document.createElement('button')
  const both=a>b && d>c,bad=a<b && d<c
  cell.textContent=both?'✓':bad?'×':'·'
  cell.className=(both?'yes':bad?'reverse':'')+(index===i?' here':'')
  cell.title='Case '+(i+1)+' · '+(both?'both correct':bad?'both wrong':'same preference or tie')
  cell.setAttribute('aria-label',cell.title)
  cell.onclick=()=>{index=i;update()};el('grid').append(cell)
 }
 el('position').textContent=(index+1)+' / 128'
 el('about').textContent='Source name '+n[row.original]+' · '+row.gap+' intervening bytes · data01 row '+row.index+' (zero-based)'
 const marker=document.createElement('mark'),blank=document.createElement('mark')
 marker.textContent=n[early];blank.textContent='…?'
 el('context').replaceChildren(row.before,marker,row.between,blank)
 el('pair').replaceChildren()
 for(const [j,score] of log.entries()){
  const card=document.createElement('article'),h=document.createElement('h3')
  h.textContent='Earlier name '+n[j]+(j===early?' · shown':'')
  card.append(h)
  const prob=1/(1+2**(score[1]-score[0]))
  for(const [k,p] of [prob,1-prob].entries()){
   const bar=document.createElement('progress')
   bar.max=1;bar.value=p;bar.setAttribute('aria-label',n[k])
   card.append(n[k]+' '+pct(p),bar)
  }
  const detail=document.createElement('small')
  detail.textContent=score[0]===score[1]?'Tie':'Preferred '+n[Number(score[1]>score[0])]+' by '+bits(Math.abs(score[1]-score[0]))
  card.append(detail);el('pair').append(card)
 }
 el('effect').textContent='Influence of the first name for this story = '+bits((log[0][0]-log[0][1]+log[1][1]-log[1][0])/2)+'.'
}
for(const id of ['seed','model','distance']) el(id).onchange=update
el('swap').onclick=()=>{early=1-early; update()}
el('next').onclick=()=>{index=(index+1)%128;update()}
el('prev').onclick=()=>{index=(index+127)%128;update()}
update()
</script></html>"""


def build(out):
    summary=json.loads((out/'verified.json').read_text())
    data=(BASE/'data01.json').read_bytes()
    assert fingerprint(data)==summary['selection']['data01']
    items=json.loads(data)
    for row in summary['rows']:
        s=items[row['index']]['story'].strip()
        assert canonical(s).hex()==row['doc']
        a=row['first']
        n=len(row['pair'][0])
        row['before']=s.encode()[:a].decode()
        row['between']=s.encode()[a+n:row['target']].decode()
    raw=json.dumps(summary,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (out/'comparison.html').write_text(PAGE.replace('__DATA__',raw))


if __name__=='__main__':
    build(Path(sys.argv[1]))
