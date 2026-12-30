"""Small, offline comparison of the same 256 IDs at every access budget."""
import json


def page(trace,ids,pieces,result):
    def words(row):
        return [pieces[i].decode('utf-8',errors='replace') for i in row]
    blocks = []
    for i in range(0,512,64):
        root = trace['256'][i]
        src = ids[i]
        fine = trace['64'][i]
        blocks.append(dict(index=i+1,src=words(src),root=words(root),fine=words(fine),
                           rootHit=(root==src).tolist(),fineHit=(fine==src).tolist(),
                           expected=trace['RootScores'][0,i].tolist(),order=trace['RootOrder'][0,i].tolist()))
    stats = []
    for k in range(5):
        row = result['starts']['Root']['budgets'][str(k)]
        fixed = max(v['token'] for v in result['static'].values() if v['packets']==k+1)
        stats.append([row['policies'][s]['token'] for s in ('Probability','Uniform','Oracle')]+[fixed])
    payload = json.dumps(dict(blocks=blocks,stats=stats),allow_nan=False).replace('<','\\u003c')
    return HTML.replace('DATA_GOES_HERE',payload)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reopening a tree of text · F294</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f8f6ef;color:#172f32;font:16px/1.5 system-ui,sans-serif}
main{margin:0 auto;max-width:1200px;padding:30px 4% 48px}h1,h2,p{margin:0 0 .7rem}
h1{font:500 clamp(2rem,5vw,3.8rem)/1.1 Georgia,serif;letter-spacing:-.035em}h2{font-size:1.12rem}
small,.meta,th{font-size:.84rem;color:#486465}.meta{font-weight:700;text-transform:uppercase;letter-spacing:.12em}
header{max-width:860px}nav,.head,.results{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
nav{margin:22px 0 8px;padding:12px 0;border-block:1px solid #a0b3ad}
select,button{background:white;color:inherit;font:inherit;border:1px solid #9ab0a9;border-radius:6px;padding:7px 11px}
button{cursor:pointer;min-width:38px}button[aria-pressed=true]{color:white;background:#0d655b;border-color:#0d655b}
button:hover,select:hover{outline:2px solid #d29a2c}#buttons{display:flex;gap:4px}
.results{justify-content:space-between;margin:16px 0}.results strong{font-size:1.3rem}
section{background:white;border:1px solid #d7ded9;border-radius:10px;padding:16px 20px;margin:10px 0}
section.open{border-color:#478878;box-shadow:inset 4px 0 #0f7967}
.head{justify-content:space-between}article{display:grid;grid-template-columns:1fr 1fr;gap:24px}
article p{white-space:pre-wrap;overflow-wrap:anywhere;font:18px/1.5 Georgia,serif}
.miss{color:#8a2321;background:#ffdad4;text-decoration:underline}.fixed{background:#bce7d2;color:#004c36}
.lost{background:#ffbc81;color:#6e2500;text-decoration:underline double}
aside{margin-top:32px;overflow:auto}table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid #c4d0cd}th:first-child,td:first-child{text-align:left}
tr.active{background:#d9ece4}footer{margin-top:20px}
@media(max-width:680px){article{grid-template-columns:1fr;gap:4px}section{padding:12px}nav{gap:8px}}
</style>
<main>
<header><p class="meta">F294 · Frozen text tree</p><h1>Which quarter should we reopen?</h1>
<p>One packet predicts 256 subwords. The reader ranks four quarters by expected mistakes before seeing any more detail. Each extra packet replaces 64 predictions with text decoded from the original subtree.</p></header>
<nav aria-label="Example controls"><label>Report block <select id="sample"></select></label>
<strong>Extra packets</strong><div id="buttons"></div></nav>
<div class="results" aria-live="polite"><strong id="hits"></strong><span id="bytes"></span><span id="delta"></span></div>
<p><span class="miss">Mismatch</span> · <span class="fixed">Corrected by opening</span> ·
<span class="lost">Lost after opening</span></p><div id="quarters"></div>
<aside><h2>Token accuracy across all 512 blocks</h2>
<table><thead><tr><th>Bytes read</th><th>Uncertainty</th><th>Random</th><th>Oracle</th><th>Best fixed coverage</th></tr></thead><tbody id="rows"></tbody></table>
<small>Random is the exact average over all same-size choices. Only the oracle sees the answers. The last column compares alternative ways to cover the same text with equal packet counts.</small></aside>
<footer><small>The adaptive archive keeps 5,120 bytes per block. The original IDs need 448 bytes packed at 14 bits each.
These eight examples are spaced 64 report blocks apart. Full passages can cross story boundaries. A subword ending inside a UTF-8 character can display a replacement glyph. Scores compare IDs. Examples break score ties by earlier position. Aggregate results average tied options.</small></footer>
</main>
<script>
const data=DATA_GOES_HERE, el=id=>document.getElementById(id)
let k=1
function add(parent,tag,text,style=''){
 const node=document.createElement(tag)
 node.className=style
 if(text!==undefined)node.textContent=text
 parent.appendChild(node)
 return node
}
data.blocks.forEach((block,i)=>el('sample').add(new Option(String(block.index),String(i))))
el('sample').onchange=render
data.stats.forEach((row,i)=>{
 const b=add(el('buttons'),'button',i)
 b.onclick=()=>{k=i;render()}
 const tr=add(el('rows'),'tr')
 add(tr,'td',(i+1)*1024)
 row.forEach(x=>add(tr,'td',(100*x).toFixed(2)+'%'))
})
function render(){
 const row=data.blocks[Number(el('sample').value)]
 const list=el('quarters')
 list.replaceChildren()
 let hits=0,fixed=0,lost=0
 for(let q=0;q<4;q++){
   const rank=row.order.indexOf(q)+1, open=rank<=k
   const card=add(list,'section',undefined,open?'open':'')
   const head=add(card,'div')
   head.className='head'
   const label=add(head,'strong','Quarter '+(q+1)+' · '+(open?'Opened':'From root'))
   const status=add(head,'small')
   const cols=add(card,'article')
   const left=add(cols,'div'),right=add(cols,'div')
   add(left,'small','Source')
   add(right,'small','Reader')
   const source=add(left,'p'),pred=add(right,'p')
   let misses=0
   for(let j=q*64;j<(q+1)*64;j++){
     const before=row.rootHit[j], ok=open?row.fineHit[j]:before
     const style=ok?(before?'':'fixed'):(before?'lost':'miss')
     hits+=Number(ok)
     misses+=Number(!ok)
     fixed+=Number(!before&&ok)
     lost+=Number(before&&!ok)
     add(source,'span',row.src[j],style)
     add(pred,'span',open?row.fine[j]:row.root[j],style)
   }
   status.textContent='Priority '+rank+' · '+row.expected[q].toFixed(1)+' expected errors in root · '+misses+' current errors'
 }
 el('hits').textContent=hits+' / 256 correct'
 el('delta').textContent=fixed+' corrected · '+lost+' lost'
 el('bytes').textContent=((k+1)*1024).toLocaleString('en-US')+' bytes read'
 Array.from(el('buttons').children).forEach((b,i)=>b.setAttribute('aria-pressed',k===i))
 Array.from(el('rows').children).forEach((r,i)=>r.className=k===i?'active':'')
}
render()
</script></html>
"""
