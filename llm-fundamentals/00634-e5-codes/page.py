"""Write the F634 offline explorer from the saved score summary."""
import json
from pathlib import Path
import sys


N = 2654
METHODS = ("Raw", "ID", "Byte", "Nibble", "IDByte", "IDNibble", "PQ", "IDPQ", "Broken")


def measures(directory):
    rows = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["methods"]
    result = {}
    for name in METHODS:
        m = rows[name]
        if (m["payload"] % N or m["kept"] + m["lost"] != 8154
                or m["kept"] + m["gained"] != m["hits4"]
                or not 0 <= m["hits4"] <= m["hits8"] <= m["hits16"] <= 8439
                or not m["kept"] <= m["rerank_kept"] <= min(m["rerank"], 8154)
                or m["rerank"] > m["hits16"] or m["passed"] != (m["kept"] >= 7339)):
            raise ValueError(f"Unexpected F634 counts for {name}")
        result[name] = {k: m[k] for k in ("kept", "lost", "gained", "hits4", "hits8", "hits16",
                                          "rerank", "rerank_kept", "dictionary", "passed",
                                          "overlap", "ties", "retention")}
        result[name]["width"] = m["payload"] // N
        if "delta" in m:
            result[name]["delta"] = m["delta"]
    return result


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F634 · Smaller keys, same evidence?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f5f0;color:#17303b;font:16px/1.47 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1020px,94%);margin:auto;padding:2.1rem 0 3rem}
header{border-left:5px solid #0a7061;padding-left:1.15rem}
header small{letter-spacing:.1em;text-transform:uppercase;color:#006354;font-weight:760;font-size:.79rem}
h1,h2,h3{margin:.4em 0;letter-spacing:-.03em;line-height:1.15}
h1{font-size:clamp(2rem,5vw,3rem)}
h2{margin-top:1.2em;font-size:clamp(1.34rem,3vw,1.68rem)}
h3{font-size:1.08rem;letter-spacing:-.012em}
p{max-width:96ch;margin:.6rem 0}
#headline{font-weight:620;font-size:1.08rem}
.note,footer,small{color:#485f68;font-size:.91rem}
.controls,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:.6rem;margin:1rem 0}
label,.legend{font-weight:660;font-size:.9rem}
button,input{font:inherit;color:inherit;border:1px solid #abc0c1;background:white;
 border-radius:.5rem;padding:.47rem .62rem}
button{cursor:pointer;font-weight:650;font-size:.91rem}
button:hover{border-color:#24585a}
:focus-visible{outline:3px solid #b55221;outline-offset:3px}
#rows{width:9.5rem;max-width:100%;font-size:.98rem}
#rerank{height:1.15rem;width:1.15rem;accent-color:#006052;margin:0}
.check{display:flex;align-items:center;gap:.5rem}
.legend{font-size:.85rem;gap:.4rem 1.2rem;color:#455b65}
.legend i{display:inline-block;width:1rem;height:.75rem;border-radius:.2rem;margin-right:.32rem}
.legend .ref{border-right:2px dashed #895026;width:.38rem}
#scene{background:#deeae5;max-width:none;border-radius:.56rem;padding:.72rem 1rem}
.panel,article{background:white;border-radius:.78rem;border:1px solid #d7e0dd}
.panel{overflow:hidden}
.grid{display:grid;align-items:center;grid-template-columns:7rem 1fr 1fr;gap:1.3rem;
 padding:.52rem .91rem;border-bottom:1px solid #e1e6e4;font-size:.91rem}
.grid:last-child{border:none}
.grid:not(:first-child){cursor:pointer}
.grid:first-child{background:#e2ece9;color:#25434d;font-weight:700}
.grid.active{background:#ecf6f0}
.active button{background:#10534f;color:white;border-color:#10534f}
.track,.segments{display:flex;position:relative;height:.75rem;background:#e5eaeb;border-radius:.29rem;margin-top:.28rem}
.track i:first-child,.segments span:first-child{border-radius:.29rem 0 0 .29rem}
.track i:last-of-type,.segments span:last-child{border-radius:0 .29rem .29rem 0}
.track b{position:absolute;top:-3px;bottom:-3px;border-right:2px dashed #895026}
.payload{background:#2c688a}
.book{background:#bf8033}
.raw{background:repeating-linear-gradient(-45deg,#647384,#647384 3px,#8e99a3 3px,#8e99a3 6px)}
.kept{background:#007365}
.below{background:#8d5750}
.rescued{background:#4978be}
.missing{background:#c2cdd0}
.metric{display:flex;justify-content:space-between;gap:.25rem;flex-wrap:wrap}
.metric span{color:#4d6269}
#detail{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.9rem}
article{padding:.92rem 1.1rem;overflow-wrap:anywhere}
article p{font-size:.94rem}
.segments{height:1.4rem;margin:.9rem 0}
#hits dt:before{content:"";display:inline-block;width:.72rem;height:.72rem;margin-right:.4rem;border-radius:.19rem}
#hits dt:nth-of-type(1):before{background:#007365}
#hits dt:nth-of-type(2):before{background:#4978be}
#hits dt:nth-of-type(3):before{background:#c2cdd0}
dl{display:grid;grid-template-columns:1fr auto;gap:.39rem;font-size:.94rem}
dd{margin:0;font-weight:720}
footer{border-top:1px solid #cbd8d6;padding-top:.9rem;margin-top:1.55rem}
@media(max-width:720px){
 #detail{grid-template-columns:1fr}
 .grid{gap:.72rem;grid-template-columns:5.7rem 1fr 1fr;padding:.46rem .54rem;font-size:.85rem}
 .grid button{font-size:.84rem;min-height:2.5rem;padding:.5rem .12rem}
 main{padding-top:1.25rem}
}
@media(max-width:465px){
 .grid{grid-template-columns:4.75rem 1fr 1fr;gap:.45rem;font-size:.79rem;padding:.42rem .35rem}
 .grid button{font-size:.75rem}
 .metric{display:grid;gap:.02rem}
 header{padding-left:.74rem}
 .controls{gap:.46rem}
 article{padding:.8rem}
}
</style>
<main>
<header>
<small>F634 · Passage compression</small>
<h1>Smaller keys, same evidence?</h1>
<p id="headline"></p>
<p class="note">The original E5 vectors put the correct passage in the top four for 8,154 of 8,439 questions.
A code passes if it preserves at least 7,339 of those same hits. New wins count separately.</p>
</header>

<h2>How much space does each method need?</h2>
<div class="controls">
<label for="rows">Stored passages</label>
<input id="rows" type="number" min="1" step="1" max="1000000000" value="2654">
<button data-n="2654">Measured · 2,654</button>
<button data-n="10000">10,000</button>
<button data-n="1000000">1 million</button>
</div>
<label class="check"><input type="checkbox" id="rerank">Rerank the best 16 with original vectors</label>
<p id="scene" aria-live="polite"></p>
<p class="note">Changing the row count projects storage only. The measured scores always use the same
three 1,024-window archives, with 2,654 distinct passage rows. Each dictionary is stored once.</p>
<div class="legend">
<span><i class="payload"></i>Passage codes</span><span><i class="book"></i>Dictionary</span>
<span id="rawkey" hidden><i class="raw"></i>Originals for reranking</span>
<span><i class="ref"></i>Raw size or 90% retention</span>
</div>
<div id="chart" class="panel" role="group" aria-label="Select a storage method to inspect"></div>
<p class="note">Select a row to see its costs and losses below. Storage bars share one scale. Retention bars run from 0 to 100%.
Broken is a damaged IDByte control with the residuals shifted by one passage.</p>

<h2 id="detailTitle"></h2>
<p id="description"></p>
<p id="control" class="note" hidden></p>
<div id="detail">
<article>
<h3>Storage at the selected size</h3>
<dl id="bill"></dl>
<p id="threshold"></p>
</article>
<article>
<h3>Where did the original hits go?</h3>
<div class="segments" id="split" aria-hidden="true"></div>
<dl id="hits"></dl>
<p id="interval"></p>
</article>
</div>
<h2>What reranking can recover</h2>
<p id="candidates"></p>
<p id="reranked"></p>
<p class="note">Exact rescoring reads up to 16 original vectors and requires the full original table, even if stored elsewhere.
A target outside the shortlist cannot return. A shortlisted target is guaranteed to survive rescoring only when it
was already a full-scan top-four hit. The primary decision uses the code alone.</p>
<footer>Frozen E5 · Exhaustive scans · Storage covers passage keys and dictionaries. Text, queries, model weights,
addresses, navigation and temporary decoding memory cost extra.</footer>
</main>
<script>
const data=PAYLOAD
const desc={
 Raw:'Each passage keeps all 768 original coordinates in float32. This is the reference scan.',
 ID:'Each passage stores a two-byte index into 4,096 learned centers. Passages assigned to the same center get identical scores.',
 Byte:'Each coordinate uses a signed byte. One float32 scale per passage adds four bytes.',
 Nibble:'The passage packs two four-bit coordinates per byte and stores one float32 scale.',
 IDByte:'A center ID plus a byte-encoded correction reconstructs the passage. Compare with Byte to see what the center adds.',
 IDNibble:'A center ID plus a four-bit correction reconstructs the passage. Compare with Nibble.',
 PQ:'Product quantization splits each passage into 32 parts. Each stores a byte selecting one of 256 learned vectors for that part.',
 IDPQ:'A center ID and 32 product codes describe the passage. The codes approximate the difference from its center.',
 Broken:'This control keeps each center ID but takes the byte correction from the previous address in a rotation. Its storage matches IDByte.'
}
const $=id=>document.getElementById(id)
const names=Object.keys(data)
const fmt=x=>x.toLocaleString('en-US')
const pct=(x,d)=>100*x/d+'%'
const rate=(x,d)=>(100*x/d).toFixed(d===8154||d===1?2:1)+'%'
const join=(a,f)=>a.map(f).join('')
const listing=rows=>join(rows,([k,v])=>'<dt>'+k+'</dt><dd>'+fmt(v)+'</dd>')
const bytes=x=>{
 const units=['B','KiB','MiB','GiB','TiB']
 const i=Math.min(4,Math.floor(Math.log2(x)/10))
 return (x/1024**i).toLocaleString('en-US',{maximumFractionDigits:2})+' '+units[i]
}
let n=2654,method='ID',rerank=false
const extra=m=>rerank&&m!=='Raw'?n*data.Raw.width:0
const size=m=>n*data[m].width+data[m].dictionary+extra(m)
const id=data.ID
$('headline').textContent='One center ID kept '+fmt(id.kept)+' of 8,154 original hits ('+rate(id.kept,8154)+
 '). It '+(id.passed?'met':'missed')+' the 90% target. The ID takes '+id.width+' bytes per passage and needs a '+bytes(id.dictionary)+' dictionary.'
function draw(){
 const raw=size('Raw'),max=Math.max(...names.map(size))
 $('rawkey').hidden=!rerank
 const eligible=names.filter(m=>m!=='Broken'&&(rerank?data[m].rerank_kept>=7339:data[m].passed))
 const cheap=eligible.reduce((a,b)=>size(a)<=size(b)?a:b)
 $('scene').textContent='At '+fmt(n)+(n===1?' row, ':' rows, ')+cheap+' needs the least storage among intact methods retaining at least 90% of the original hits'+
   (rerank?' after reranking':' without reranking')+'. It uses '+bytes(size(cheap))+
   (cheap==='Raw'?'.':' compared with '+bytes(raw)+' for Raw.')
 $('chart').innerHTML='<div class="grid"><span>Method</span><span>Storage · share of Raw</span><span>'+
  (rerank?'After reranking':'Direct hits kept')+' · %</span></div>'+join(names,m=>{
   const v=data[m],k=rerank?v.rerank_kept:v.kept
   const parts=[['payload',n*v.width],['book',v.dictionary],['raw',extra(m)]]
   return '<div class="grid"><button data-method="'+m+'">'+m+'</button>'+
    '<div><div class="metric"><strong>'+bytes(size(m))+'</strong><span>'+rate(size(m),raw)+'</span></div>'+
    '<div class="track">'+join(parts.filter(x=>x[1]),([key,value])=>'<i class="'+key+'" style="width:'+pct(value,max)+'"></i>')+
    '<b style="left:'+pct(raw,max)+'"></b></div></div>'+
    '<div><div class="metric"><strong>'+fmt(k)+'</strong><span>'+rate(k,8154)+'</span></div>'+
    '<div class="track"><i class="'+(k>=7339?'kept':'below')+'" style="width:'+pct(k,8154)+'"></i><b style="left:90%"></b></div></div></div>'
 })
 inspect()
}
function inspect(){
 const m=method,v=data[m],saved=data.Raw.width-v.width
 for(const b of $('chart').querySelectorAll('button')){
  b.setAttribute('aria-pressed',b.dataset.method===m)
  b.parentNode.classList.toggle('active',b.dataset.method===m)
 }
 $('detailTitle').textContent=m+' · '+fmt(v.width)+' bytes per passage'
 $('description').textContent=desc[m]
 const paired={IDByte:'Byte',IDNibble:'Nibble',IDPQ:'PQ'}[m]
 $('control').hidden=!(paired&&v.delta)
 if(paired&&v.delta){
   const points=x=>(100*x).toFixed(3)
   $('control').textContent='Direct retention difference from '+paired+' was '+points(v.delta.point)+
     ' percentage points. The paired 95% interval ran from '+v.delta.ci95.map(points).join(' to ')+
     '. It '+(v.delta.ci95[0]>0?'met':'missed')+' the requirement for a positive lower bound.'
 }
 $('bill').innerHTML=listing([['Bytes for '+fmt(n)+' rows',n*v.width],['Dictionary bytes',v.dictionary],
  ['Extra original bytes',extra(m)],['Total bytes',size(m)],['Raw reference bytes',size('Raw')]])
 $('threshold').textContent=m==='Raw'?'The reference scan already has every original vector.':
   rerank?'With a full original table, the codes and dictionaries are extra storage.':
   v.dictionary?'The code and dictionary together use fewer bytes than Raw starting at '+fmt(Math.floor(v.dictionary/saved)+1)+' rows.':
    'This method uses fewer bytes than Raw at every archive size.'
 const rescued=v.rerank_kept-v.kept,excluded=8154-v.rerank_kept
 $('split').innerHTML=join([['kept',v.kept],['rescued',rescued],['missing',excluded]],
  ([k,x])=>'<span class="'+k+'" style="width:'+pct(x,8154)+'"></span>')
 $('hits').innerHTML=listing([['Kept directly',v.kept],['Rescued by reranking',rescued],['Outside the best 16',excluded]])
 $('interval').textContent='Direct retention was '+rate(v.kept,8154)+'. The 95% interval across '+
   v.retention.articles+' articles was '+v.retention.ci95.map(x=>rate(x,1)).join(' to ')+'.'
 $('candidates').textContent='Across all 8,439 questions, '+m+' found '+fmt(v.hits4)+' targets in the top four, '+
   fmt(v.hits8)+' in the top eight and '+fmt(v.hits16)+' in the top 16. At four it lost '+fmt(v.lost)+' original hits and gained '+
   fmt(v.gained)+'. Of the 33,756 top-four results, '+fmt(v.overlap)+' also appeared in the corresponding Raw top four, regardless of order. '+
   'Ranks four and five tied on '+fmt(v.ties)+(v.ties===1?' question.':' questions.')
 $('reranked').textContent='Reranking gave '+fmt(v.rerank)+' total top-four hits, including '+fmt(v.rerank_kept)+
   ' of the original 8,154. Of the '+fmt(v.lost)+' original losses, it rescued '+fmt(rescued)+'.'
}
$('rows').oninput=()=>{
 if(!$('rows').value||!$('rows').validity.valid)return
 n=$('rows').valueAsNumber
 draw()
}
$('rows').onchange=()=>{$('rows').value=n}
for(const b of document.querySelectorAll('[data-n]'))b.onclick=()=>{n=Number(b.dataset.n);$('rows').value=n;draw()}
$('rerank').onchange=()=>{rerank=$('rerank').checked;draw()}
$('chart').onclick=e=>{
 const b=e.target.closest('.grid')?.querySelector('button')
 if(b){method=b.dataset.method;inspect()}
}
draw()
</script></html>"""


def main(directory):
    payload = json.dumps(measures(directory), separators=(",", ":"), allow_nan=False)
    page = HTML.replace("PAYLOAD", payload.replace("<", r"\u003c"))
    (directory / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    main(Path(sys.argv[1]))
