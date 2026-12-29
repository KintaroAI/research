"""F155. Compare singleton access and transfer on identical training batches."""
import json
from pathlib import Path
import sys


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When repeated digits turn into one · F155</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#193645;background:#f5f3ed;font:16px/1.5 system-ui,sans-serif}
main{max-width:970px;margin:auto;padding:1.5rem 1rem 3rem}
header{border-top:4px solid #203542;padding-top:.65rem}
small,.note{color:#49606c;font-size:.9rem}
h1,h2{font:normal clamp(2rem,5vw,3.35rem)/1.15 Georgia,serif;margin:.65rem 0}
h2{font-size:1.65rem;margin-top:0}p{max-width:85ch;margin:.6rem 0}
section{padding:1.2rem;background:#fff;margin-top:1rem;border-radius:.75rem}
#result{background:#dbe9e3;padding:.75rem 1rem;border-radius:.5rem;margin:1rem 0}
.row{display:flex;gap:.55rem 1rem;flex-wrap:wrap;align-items:center}
label{font-weight:600;font-size:.9rem}
select,button{background:#fff;border:1px solid #899699;color:#0d3438;padding:.38rem;font:inherit;border-radius:.3rem}
button{cursor:pointer}button[aria-pressed=true],button:hover{background:#17373d;color:#fff}
table{font-size:.93rem;border-collapse:collapse;table-layout:fixed;width:100%;font-variant-numeric:tabular-nums}
td,th{text-align:center;padding:.35rem 0;border:2px solid #fff}
th:first-child{width:15%;text-align:left}
td{background:#edf2f1}
#summary th:first-child{width:13%}
#summary .break th,#summary .break td{border-top:6px solid #fff}
#summary button{width:94%}
#digits th:first-child{width:12%}
#legend{width:100%;max-width:685px;display:block}
@media(max-width:620px){main{padding:.6rem}section{padding:.65rem}
table{font-size:.71rem}td,th{padding:.24rem 0;border-width:1px}
#summary button{font-size:.69rem;padding:.3rem 0}
p,.note{font-size:.88rem}#summary th:first-child{width:13%}}
</style>
<main><header>
<small>F155 &nbsp; / &nbsp; HELD RECALL &nbsp; / &nbsp; 29 DECEMBER 2026</small>
<h1>When repeated digits turn into one</h1>
<p>Every reader saw the same batches in one of three orders. Could it find a single digit before it practiced with one? Did order still matter after 1,440 identical updates?</p>
<svg id="legend" viewBox="0 0 600 117" role="img" aria-label="Thin starts long. Swap starts short. Mix alternates. All end with one digit."></svg>
<p class="note">The stripes illustrate Mix alternating the two lengths every update. It finishes on the same 16-copy batch as Thin.</p>
</header><div id="result"></div>
<section><h2>Recall across 2,048 bytes</h2>
<div class="row">
<label>Test distance <select id="block"><option value="-1">All distances</option><option value="0">Block 1</option><option value="1">Block 5</option><option value="2">Block 9</option></select></label>
<span class="note" id="eligible"></span></div>
<p class="note">Every test below contains a single digit. Each step covers 480 updates. The first two steps have repeated digits during practice. Select a row to see what changed for each digit.</p>
<table id="summary"></table>
<p class="note">Darker cells have more hits. A pass requires at least 461/512 at every distance. Step 960 is the first point with identical exposure across orders.</p>
</section>
<section><h2 id="title"></h2>
<table id="digits"></table>
<p class="note">Hits out of 192 for each digit, pooled across the three distances. At 960 and 2,400 also test the trained weights with the older summaries erased.</p>
<div id="extra"></div></section>
<section><h2>Repeated cues and erasure</h2>
<p>Each check uses the same held fillers. The first four columns show tests with repeated digits. The final two show single-digit recall after erasure.</p>
<table id="probe"></table>
<p class="note">The 480-update checkpoint has unequal opportunities. Thin has practiced only on 128 copies and Swap only on 16. Mix has seen half as many batches of each.</p>
</section>
<p class="note">Eight paired answers share a filler and position. All starts share a test set. The four pooled regions are the only path from the first digit to the question. The comparison measures one digit in uppercase filler.</p></main>
<script>
const d=__DATA__, el=id=>document.getElementById(id), orders=['Thin','Swap','Mix']
const times=[0,480,960,1440,1920,2400], palette=['#366687','#bd6b35','#d5dce0']
const names=['128 copies','16 copies','1 copy'], seeds=Object.keys(d.scores)
let active=seeds[0]+'-Thin'
const key=(seed,order)=>seed+'-'+order
const tally=(s,b)=>b<0?s.total:s.blocks[b]
const pct=p=>(100*p).toFixed(1)+'%'
const cell=(p,txt=pct(p))=>'<td style="background:rgba(42,150,125,'+(.04+.47*p)+')">'+txt+'</td>'
const table=(cols,rows)=>'<tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+rows
const legend=orders.map((o,i)=>{
 let y=i*24+6, bars=''
 for(let j=0;j<40;j++){
   const color=j>=16?2:i===2?j%2:(j<8?i:1-i)
   bars+='<rect x="'+(64+13*j)+'" y="'+y+'" width="13.2" height="17" fill="'+palette[color]+'"/>'
 }
 return '<text x="0" y="'+(y+13)+'" fill="#193645">'+o+'</text>'+bars
}).join('')
el('legend').innerHTML='<g font-family="system-ui" font-size="14">'+legend+
 names.map((n,i)=>'<rect x="'+(65+i*140)+'" y="87" width="14" height="14" fill="'+palette[i]+'"/><text x="'+(86+i*140)+'" y="99">'+n+'</text>').join('')+'</g>'
function describe(t){
 const item=d.verdict[t]
 if(item.reliable===null)return 'The full matrix was incomplete.'
 const names=new Intl.ListFormat('en').format(item.reliable)
 const pass=names?names+' passed on all four starts.':'no order passed on all four starts.'
 return 'At '+Number(t).toLocaleString('en-US')+' updates, '+pass+' '+(item.advantage?
   item.advantage+' led both other orders by at least ten points per start.':'No order led both others by ten percentage points on every start.')
}
el('result').textContent=describe('960')+' '+describe('2400')
function draw(){
 const b=Number(el('block').value), n=b===-1?1536:512
 el('eligible').textContent=n.toLocaleString('en-US')+' answers per cell'
 let summary='', probe=''
 for(const s of seeds)for(const o of orders){
   const k=key(s,o), row=d.scores[s][o], c=row.curve
   const tr='<tr class="'+(o==='Thin'?'break':'')+'"><th>'+s+'</th>'
   const show=pt=>cell(tally(pt,b)/n)
   summary+=tr+'<th><button data-key="'+k+'" aria-pressed="'+(active===k)+'">'+o+'</button></th>'+c.map(show).join('')+'</tr>'
   probe+=tr+'<th>'+o+'</th>'+[c[1].repeated['128'],c[1].repeated['16'],c[2].repeated['128'],c[2].repeated['16'],c[2].erased,c[5].erased].map(show).join('')+'</tr>'
   if(active===k){
     el('title').textContent=o+' at start '+s
     el('digits').innerHTML=table(['Update',0,1,2,3,4,5,6,7],c.map(pt=>'<tr><th>'+pt.step+'</th>'+pt.per_digit.map(h=>cell(h/192,h)).join('')+'</tr>').join(''))
     el('extra').textContent='First sustained pass across all distances '+(row.sustained===null?'was never reached.':'was at update '+row.sustained+'.')
   }
 }
 el('summary').innerHTML=table(['Start','Order',...times],summary)
 el('probe').innerHTML=table(['Start','Order','480<br>128×','480<br>16×','960<br>128×','960<br>16×','960<br>Off','2400<br>Off'],probe)
 for(const button of el('summary').querySelectorAll('button'))button.onclick=()=>{active=button.dataset.key;draw()}
}
el('block').onchange=draw
draw()
</script></html>
"""


def render(folder):
    scores = json.loads((folder/'scores.json').read_text())
    verdict = json.loads((folder/'decision.json').read_text())
    if any(len(row['curve'])!=6 for start in scores.values() for row in start.values()):
        raise ValueError('missing scores')
    payload = json.dumps(dict(scores=scores,verdict=verdict),separators=(',',':'))
    output = folder/'comparison.html'
    output.write_text(HTML.replace('__DATA__',payload))
    print(output)


if __name__=='__main__':
    render(Path(sys.argv[1]))
